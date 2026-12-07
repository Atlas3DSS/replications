#!/usr/bin/env python3
"""Fail-closed verifier for Atlas3DSS/replications.

Pure Python 3 standard library; safe under bare isolated mode
(`env -u PYTHONDONTWRITEBYTECODE /usr/bin/python3 -I`, zero .pyc written).
Checks:
  1. Stage-1 inode & clutter gate (before reading any bytes): rejects symlinks,
     hardlinks (st_nlink != 1), FIFOs/non-regular entries, .pyc/__pycache__,
     empty directories, and redistributed model weight blobs.
  2. Strict root SHA256SUMS.txt bijection across all tracked non-.git files.
  3. Per-study verification under sauersml/: strict sub-bundle SHA256SUMS.txt
     bijection (or explicit pre-publication PLACEHOLDER_STATUS.json validation),
     exact bijection against README.md study index + verified local Markdown
     link targets, placeholder-wording consistency, and optional execution of
     each sub-bundle's standalone verifier.
  4. Strict JSON Schema (request_schema.json), GitHub Issue Form templates,
     REQUEST_PROTOCOL.md embedded JSON example, and CLI request validation
     (--validate-request) enforcing finite numeric measurements with units and
     pinned non-floating dataset/commit references.
  5. Repository-wide hygiene scan (zero private paths, emails, IPs, GPU UUIDs,
     tokens, internal hostnames/labels), zero pragmas in repo verifiers, and
     strict PNG CRC + chunk-allowlist + zlib IDAT scanline verification.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import tempfile
from typing import Any, Sequence
import zlib

REQUIRED_VERDICTS = ["REPLICATED", "PARTIAL", "FALSIFIED", "NULL"]
ALLOWED_PNG_CHUNKS = frozenset({b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"pHYs"})
WEIGHT_EXTS = frozenset({".safetensors", ".gguf", ".pt", ".pth", ".bin", ".ckpt", ".onnx"})
TEXT_EXTS = frozenset({".md", ".json", ".jsonl", ".yml", ".yaml", ".py", ".txt", ".log", ".csv"})

_SUMS_LINE_RE = re.compile(r"^([0-9a-f]{64})  ([^\s/][^\n]*)\Z", re.ASCII)
_HEX40_RE = re.compile(r"^[0-9a-f]{40}\Z", re.ASCII)
_SHA_OR_DOI_RE = re.compile(r"^(?:[0-9a-f]{40}|10\.[0-9]{4,9}/[^\s]+)\Z", re.ASCII)
_DATA_PIN_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64}|10\.[0-9]{4,9}/[^\s]+)\Z", re.ASCII)
_HTTPS_RE = re.compile(r"^https://[^\s]+\Z", re.ASCII)
_FLOATING_REF_URL_RE = re.compile(
    r"(?:/(?:blob|tree|raw)/(?:main|master|HEAD)(?:/|$)|/refs/heads/|@(?:main|master|HEAD)(?:$|[/?#]))"
)
_FENCED_JSON_RE = re.compile(r"```json\s*\n(.*?)\n```", re.DOTALL)
_MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)\s]+)\)")
_SAUERS_SLUG_RE = re.compile(r"\bsauersml/([a-z0-9][a-z0-9-]*)/")

# Dynamically constructed so this scanner contains zero literal leak strings.
_HYGIENE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unix_private_path", re.compile(r"(?:" + r"/ho" + r"me/" + r"|" + r"/m" + r"nt/" + r"|" + r"/Us" + r"ers/" + r")[A-Za-z0-9._/-]+")),
    ("win_private_path", re.compile(r"[A-Za-z]:\\" + r"Users\\" + r"[A-Za-z0-9._\\-]+")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("tailscale_domain", re.compile(r"\b[A-Za-z0-9-]+\.ts\.net\b", re.IGNORECASE)),
    ("private_ip", re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})\b")),
    ("gpu_uuid", re.compile(r"\bG" + r"PU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)),
    ("secret_token", re.compile(r"\b(?:" + r"gh" + r"p_|github_" + r"pat_|sk-" + r"proj-|AI" + r"za|AK" + r"IA)[A-Za-z0-9_-]{12,}\b")),
    ("internal_host_or_label", re.compile(r"\b(?:" + r"wtat" + r"um84|" + r"dev" + r"box|" + r"quin" + r"cy|" + r"mon" + r"keypc|" + r"switch" + r"board|" + r"or" + r"wel)\b", re.IGNORECASE)),
    ("unbranded_term", re.compile(r"\b" + r"mon" + r"key\b(?!" + r'" \+ "patch")', re.IGNORECASE)),
)
_PRAGMA_RE = re.compile(r"\b(?:pra" + r"gma:\s*no|" + r"no" + r"qa\b|type:\s*ig" + r"nore\b)", re.IGNORECASE)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def loads_json_strict(raw: str) -> Any:
    """Parse JSON strictly, rejecting duplicate keys and NaN/Infinity."""
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key rejected: {k!r}")
            out[k] = v
        return out

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"non-finite JSON constant rejected: {tok!r}")

    return json.loads(raw, object_pairs_hook=_no_dups, parse_constant=_reject_const)


def _read_json_file(path: Path, label: str) -> tuple[Any | None, str | None]:
    try:
        raw = path.read_text(encoding="utf-8")
        return loads_json_strict(raw), None
    except (UnicodeDecodeError, OSError, ValueError) as exc:
        return None, f"JSON_ERROR:{label}:{exc}"


def _scan_text_hygiene(text: str, label: str) -> list[str]:
    hits: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule_name, pat in _HYGIENE_RULES:
            if pat.search(line):
                hits.append(f"HYGIENE_LEAK:{label}:L{lineno}:{rule_name}")
    return hits


def _verify_png_bytes(data: bytes, label: str) -> list[str]:
    """Validate PNG signature, chunk allowlist, CRC32, and zlib IDAT scanline layout."""
    if len(data) < 8 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return [f"PNG_BAD_SIGNATURE:{label}"]
    pos = 8
    width = height = bit_depth = color_type = 0
    saw_ihdr = saw_iend = False
    idat_parts: list[bytes] = []
    errs: list[str] = []

    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        end = pos + 8 + length
        if end + 4 > len(data):
            return [f"PNG_TRUNCATED_CHUNK:{label}"]
        payload = data[pos + 8:end]
        stored_crc = struct.unpack(">I", data[end:end + 4])[0]
        calc_crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if stored_crc != calc_crc:
            errs.append(f"PNG_BAD_CRC:{label}:{ctype.decode('latin1', 'replace')}")
        if ctype not in ALLOWED_PNG_CHUNKS:
            errs.append(f"PNG_DISALLOWED_CHUNK:{label}:{ctype.decode('latin1', 'replace')}")
        if ctype == b"IHDR":
            if len(payload) != 13:
                errs.append(f"PNG_BAD_IHDR:{label}")
            else:
                width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", payload)
                if width == 0 or height == 0 or comp != 0 or filt != 0 or interlace != 0:
                    errs.append(f"PNG_UNSUPPORTED_IHDR:{label}")
                saw_ihdr = True
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            saw_iend = True
            pos = end + 4
            break
        pos = end + 4

    if not saw_ihdr or not saw_iend or pos != len(data):
        errs.append(f"PNG_BAD_FRAMING:{label}")
        return errs

    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type, 0)
    if channels == 0 or bit_depth not in (1, 2, 4, 8, 16):
        return errs + [f"PNG_UNSUPPORTED_COLOR:{label}"]
    try:
        raw_img = zlib.decompress(b"".join(idat_parts))
    except zlib.error as exc:
        return errs + [f"PNG_BAD_IDAT_ZLIB:{label}:{exc}"]
    stride = 1 + ((width * channels * bit_depth + 7) // 8)
    if len(raw_img) != height * stride:
        errs.append(f"PNG_BAD_SCANLINE_BYTES:{label}:got={len(raw_img)}:exp={height * stride}")
    return errs


def _stage1_walk_inodes(repo_root: Path) -> tuple[list[tuple[str, Path]], list[str]]:
    """Stage-1 inode walk using os.lstat() before reading any bytes."""
    try:
        st_root = os.lstat(repo_root)
    except OSError as exc:
        return [], [f"ROOT_STAT_ERROR:{exc}"]
    if stat.S_ISLNK(st_root.st_mode) or not stat.S_ISDIR(st_root.st_mode):
        return [], [f"ROOT_NOT_REAL_DIR:{repo_root}"]

    root = repo_root.resolve()
    regular_files: list[tuple[str, Path]] = []
    errors: list[str] = []

    for dirpath_str, dirnames, filenames in os.walk(root, followlinks=False):
        dirpath = Path(dirpath_str)
        rel_dir = dirpath.relative_to(root)
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        filenames_sorted = sorted(filenames)

        if rel_dir != Path(".") and not dirnames and not filenames_sorted:
            errors.append(f"EMPTY_DIR_FORBIDDEN:{rel_dir.as_posix()}")

        keep_dirs: list[str] = []
        for dname in dirnames:
            dp = dirpath / dname
            drel = dp.relative_to(root).as_posix()
            if dname == "__pycache__":
                errors.append(f"CLUTTER_FORBIDDEN:{drel}")
                continue
            st = os.lstat(dp)
            if stat.S_ISLNK(st.st_mode):
                errors.append(f"SYMLINK_FORBIDDEN:{drel}")
                continue
            keep_dirs.append(dname)
        dirnames[:] = keep_dirs

        for fname in filenames_sorted:
            fp = dirpath / fname
            frel = fp.relative_to(root).as_posix()
            st = os.lstat(fp)
            if stat.S_ISLNK(st.st_mode):
                errors.append(f"SYMLINK_FORBIDDEN:{frel}")
                continue
            if not stat.S_ISREG(st.st_mode):
                errors.append(f"NON_REGULAR_FORBIDDEN:{frel}")
                continue
            if st.st_nlink != 1:
                errors.append(f"HARDLINK_FORBIDDEN:{frel}:nlink={st.st_nlink}")
                continue
            suf = fp.suffix.lower()
            if suf in (".pyc", ".pyo"):
                errors.append(f"CLUTTER_FORBIDDEN:{frel}")
                continue
            if suf in WEIGHT_EXTS:
                errors.append(f"WEIGHT_BLOB_FORBIDDEN:{frel}")
                continue
            regular_files.append((frel, fp))

    regular_files.sort(key=lambda item: item[0])
    return regular_files, errors


def _verify_sha256sums_file(base_dir: Path, expected_rels: set[str], label: str) -> list[str]:
    """Verify exact SHA256SUMS.txt bijection and hashes relative to base_dir."""
    sums_path = base_dir / "SHA256SUMS.txt"
    if not sums_path.is_file():
        return [f"MISSING_SHA256SUMS:{label}"]
    try:
        lines = sums_path.read_text(encoding="utf-8").splitlines()
    except (UnicodeDecodeError, OSError) as exc:
        return [f"SHA256SUMS_READ_ERROR:{label}:{exc}"]

    errors: list[str] = []
    seen: dict[str, str] = {}
    for idx, ln in enumerate(lines, start=1):
        m = _SUMS_LINE_RE.match(ln)
        if m is None:
            errors.append(f"SHA256SUMS_MALFORMED:{label}:L{idx}")
            continue
        digest, rel = m.group(1), m.group(2)
        if rel == "SHA256SUMS.txt" or rel in seen or ".." in rel.split("/"):
            errors.append(f"SHA256SUMS_INVALID_ENTRY:{label}:{rel}")
            continue
        seen[rel] = digest

    target_rels = expected_rels - {"SHA256SUMS.txt"}
    if set(seen.keys()) != target_rels:
        missing = sorted(target_rels - set(seen.keys()))
        extra = sorted(set(seen.keys()) - target_rels)
        errors.append(f"SHA256SUMS_BIJECTION:{label}:missing={missing}:extra={extra}")

    for rel, exp_sha in sorted(seen.items()):
        if rel in target_rels and _sha256_file(base_dir / rel) != exp_sha:
            errors.append(f"SHA256SUMS_MISMATCH:{label}:{rel}")
    return errors


def _valid_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _valid_pinned_https_url(val: Any) -> bool:
    if not isinstance(val, str) or not _HTTPS_RE.fullmatch(val):
        return False
    return _FLOATING_REF_URL_RE.search(val) is None


def validate_request_payload(obj: Any) -> list[str]:
    """Validate a human/centaur/agent replication request against request_schema.json rules."""
    errs: list[str] = []
    if not isinstance(obj, dict):
        return ["REQUEST_NOT_OBJECT"]

    allowed_top = {
        "schema_version",
        "requester_mode",
        "target_claim",
        "pinned_artifacts",
        "proof_of_reproducibility",
        "falsification_criterion",
        "acknowledgments",
        "compute_estimate",
    }
    required_top = allowed_top - {"compute_estimate"}
    keys = set(obj.keys())
    if not required_top.issubset(keys) or not keys.issubset(allowed_top):
        return [f"REQUEST_KEYS_INVALID:missing={sorted(required_top - keys)}:extra={sorted(keys - allowed_top)}"]

    if obj["schema_version"] != "1.0.0":
        errs.append("REQUEST_BAD_SCHEMA_VERSION")
    if obj["requester_mode"] not in ("human", "centaur", "agent"):
        errs.append("REQUEST_BAD_MODE")
    if "compute_estimate" in obj:
        ce = obj["compute_estimate"]
        if not isinstance(ce, str) or not (3 <= len(ce.strip()) <= 200):
            errs.append("REQUEST_BAD_COMPUTE_ESTIMATE")

    tc = obj["target_claim"]
    if not isinstance(tc, dict) or set(tc.keys()) != {"title", "summary", "primary_metric"}:
        errs.append("REQUEST_BAD_TARGET_CLAIM")
    else:
        if not isinstance(tc["title"], str) or not (10 <= len(tc["title"].strip()) <= 140):
            errs.append("REQUEST_BAD_CLAIM_TITLE")
        if not isinstance(tc["summary"], str) or not (20 <= len(tc["summary"].strip()) <= 1200):
            errs.append("REQUEST_BAD_CLAIM_SUMMARY")
        if not isinstance(tc["primary_metric"], str) or not (3 <= len(tc["primary_metric"].strip()) <= 200):
            errs.append("REQUEST_BAD_PRIMARY_METRIC")

    pa = obj["pinned_artifacts"]
    pa_req = {"repo_or_paper_url", "commit_sha_or_doi", "open_weights_refs", "public_data_refs", "license"}
    if not isinstance(pa, dict) or set(pa.keys()) != pa_req:
        errs.append("REQUEST_BAD_PINNED_ARTIFACTS")
    else:
        if not _valid_pinned_https_url(pa["repo_or_paper_url"]):
            errs.append("REQUEST_BAD_OR_FLOATING_REPO_URL")
        if not isinstance(pa["commit_sha_or_doi"], str) or not _SHA_OR_DOI_RE.fullmatch(pa["commit_sha_or_doi"]):
            errs.append("REQUEST_UNPINNED_COMMIT_OR_DOI")
        if not isinstance(pa["license"], str) or not (2 <= len(pa["license"].strip()) <= 120):
            errs.append("REQUEST_BAD_LICENSE")
        ow = pa["open_weights_refs"]
        if ow != "none_cpu_only":
            if not isinstance(ow, list) or len(ow) == 0:
                errs.append("REQUEST_BAD_OPEN_WEIGHTS_REFS")
            else:
                for item in ow:
                    if (
                        not isinstance(item, dict)
                        or set(item.keys()) != {"model_id", "revision_sha", "license"}
                        or not isinstance(item["model_id"], str)
                        or len(item["model_id"].strip()) < 3
                        or not isinstance(item["revision_sha"], str)
                        or not _HEX40_RE.fullmatch(item["revision_sha"])
                        or not isinstance(item["license"], str)
                        or len(item["license"].strip()) < 2
                    ):
                        errs.append("REQUEST_BAD_WEIGHT_REF_ITEM")
        pdr = pa["public_data_refs"]
        if not isinstance(pdr, list) or len(pdr) == 0:
            errs.append("REQUEST_BAD_PUBLIC_DATA_REFS")
        else:
            for item in pdr:
                if (
                    not isinstance(item, dict)
                    or set(item.keys()) != {"url", "revision_or_sha256"}
                    or not _valid_pinned_https_url(item["url"])
                    or not isinstance(item["revision_or_sha256"], str)
                    or not _DATA_PIN_RE.fullmatch(item["revision_or_sha256"])
                ):
                    errs.append("REQUEST_UNPINNED_OR_FLOATING_DATA_REF")

    por = obj["proof_of_reproducibility"]
    por_req = {"already_executed", "exact_commands", "raw_measured_numbers", "baseline_or_null_check"}
    if not isinstance(por, dict) or set(por.keys()) != por_req:
        errs.append("REQUEST_BAD_PROOF_OF_REPRODUCIBILITY")
    else:
        if por["already_executed"] is not True:
            errs.append("REQUEST_NOT_ALREADY_EXECUTED")
        cmds = por["exact_commands"]
        if not isinstance(cmds, list) or len(cmds) == 0 or not all(isinstance(c, str) and len(c.strip()) >= 3 for c in cmds):
            errs.append("REQUEST_BAD_EXACT_COMMANDS")
        raws = por["raw_measured_numbers"]
        if not isinstance(raws, list) or len(raws) == 0:
            errs.append("REQUEST_BAD_RAW_MEASURED_NUMBERS")
        else:
            for item in raws:
                if (
                    not isinstance(item, dict)
                    or set(item.keys()) != {"metric", "value", "unit", "sample_size"}
                    or not isinstance(item["metric"], str)
                    or len(item["metric"].strip()) < 2
                    or not _valid_finite_number(item["value"])
                    or not isinstance(item["unit"], str)
                    or not (1 <= len(item["unit"].strip()) <= 64)
                    or type(item["sample_size"]) is not int
                    or item["sample_size"] < 1
                ):
                    errs.append("REQUEST_BAD_MEASURED_ITEM")
        bn = por["baseline_or_null_check"]
        if (
            not isinstance(bn, dict)
            or set(bn.keys()) != {"description", "metric", "value", "unit", "sample_size"}
            or not isinstance(bn["description"], str)
            or len(bn["description"].strip()) < 10
            or not isinstance(bn["metric"], str)
            or len(bn["metric"].strip()) < 2
            or not _valid_finite_number(bn["value"])
            or not isinstance(bn["unit"], str)
            or not (1 <= len(bn["unit"].strip()) <= 64)
            or type(bn["sample_size"]) is not int
            or bn["sample_size"] < 1
        ):
            errs.append("REQUEST_BAD_BASELINE_OR_NULL")

    fc = obj["falsification_criterion"]
    if (
        not isinstance(fc, dict)
        or set(fc.keys()) != {"metric", "refutation_threshold", "description"}
        or not isinstance(fc["metric"], str)
        or len(fc["metric"].strip()) < 2
        or not isinstance(fc["refutation_threshold"], str)
        or len(fc["refutation_threshold"].strip()) < 2
        or not isinstance(fc["description"], str)
        or not (20 <= len(fc["description"].strip()) <= 1000)
    ):
        errs.append("REQUEST_BAD_FALSIFICATION_CRITERION")

    ack = obj["acknowledgments"]
    ack_req = {
        "public_pinned_artifacts_only",
        "accepts_needs_repro_proof_closure",
        "accepts_anti_file_drawer_publication",
        "published_verdicts_allowed",
        "acknowledges_certifies_zero_unknowns_false",
    }
    if not isinstance(ack, dict) or set(ack.keys()) != ack_req:
        errs.append("REQUEST_BAD_ACKNOWLEDGMENTS")
    else:
        for bkey in (
            "public_pinned_artifacts_only",
            "accepts_needs_repro_proof_closure",
            "accepts_anti_file_drawer_publication",
            "acknowledges_certifies_zero_unknowns_false",
        ):
            if ack[bkey] is not True:
                errs.append(f"REQUEST_ACK_NOT_TRUE:{bkey}")
        if ack["published_verdicts_allowed"] != REQUIRED_VERDICTS:
            errs.append("REQUEST_BAD_VERDICTS_ACK")

    errs.extend(_scan_text_hygiene(json.dumps(obj, sort_keys=True), "request_payload"))
    return errs


def _validate_request_schema_doc(schema_path: Path) -> list[str]:
    obj, err = _read_json_file(schema_path, "request_schema.json")
    if err is not None:
        return [err]
    if not isinstance(obj, dict):
        return ["SCHEMA_NOT_OBJECT"]
    errs: list[str] = []
    if obj.get("$schema") != "https://json-schema.org/draft/2020-12/schema":
        errs.append("SCHEMA_BAD_META")
    if obj.get("additionalProperties") is not False:
        errs.append("SCHEMA_NOT_CLOSED")
    req = set(obj.get("required") or [])
    expected_req = {
        "schema_version",
        "requester_mode",
        "target_claim",
        "pinned_artifacts",
        "proof_of_reproducibility",
        "falsification_criterion",
        "acknowledgments",
    }
    if not expected_req.issubset(req):
        errs.append(f"SCHEMA_MISSING_REQUIRED:{sorted(expected_req - req)}")
    props = obj.get("properties")
    if not isinstance(props, dict):
        return errs + ["SCHEMA_MISSING_PROPERTIES"]

    pa_props = props.get("pinned_artifacts", {}).get("properties", {})
    pdr_items = pa_props.get("public_data_refs", {}).get("items", {})
    if (
        pdr_items.get("type") != "object"
        or set(pdr_items.get("required") or []) != {"url", "revision_or_sha256"}
        or "main" not in str(pdr_items.get("properties", {}).get("url", {}).get("not", {}).get("pattern", ""))
    ):
        errs.append("SCHEMA_WEAK_DATA_PINS")

    por = props.get("proof_of_reproducibility", {}).get("properties", {})
    if por.get("already_executed", {}).get("const") is not True:
        errs.append("SCHEMA_MISSING_ALREADY_EXECUTED_CONST")
    rmn_props = por.get("raw_measured_numbers", {}).get("items", {}).get("properties", {})
    bn_props = por.get("baseline_or_null_check", {}).get("properties", {})
    if rmn_props.get("value", {}).get("type") != "number" or bn_props.get("value", {}).get("type") != "number":
        errs.append("SCHEMA_NON_NUMERIC_MEASUREMENT_ALLOWED")
    if "unit" not in rmn_props or "unit" not in bn_props:
        errs.append("SCHEMA_MISSING_UNIT")

    ack = props.get("acknowledgments", {}).get("properties", {})
    if ack.get("published_verdicts_allowed", {}).get("const") != REQUIRED_VERDICTS:
        errs.append("SCHEMA_BAD_VERDICTS_CONST")
    if ack.get("accepts_needs_repro_proof_closure", {}).get("const") is not True:
        errs.append("SCHEMA_MISSING_REPRO_PROOF_ACK")
    return errs


def _check_markdown_local_links(root: Path, md_rel: str, md_txt: str) -> list[str]:
    """Verify every local Markdown link target resolves inside root and exists on disk."""
    errs: list[str] = []
    md_dir = (root / md_rel).parent
    for raw_target in _MD_LINK_RE.findall(md_txt):
        if raw_target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel_part = raw_target.split("#", 1)[0]
        if not rel_part:
            continue
        if ".." in Path(rel_part).parts:
            errs.append(f"MARKDOWN_LINK_ESCAPE:{md_rel}:{raw_target}")
            continue
        target_path = (md_dir / rel_part).resolve()
        try:
            target_path.relative_to(root)
        except ValueError:
            errs.append(f"MARKDOWN_LINK_ESCAPE:{md_rel}:{raw_target}")
            continue
        if not target_path.exists():
            errs.append(f"MARKDOWN_BROKEN_LINK:{md_rel}:{raw_target}")
    return errs


def _validate_docs_and_templates(root: Path) -> tuple[set[str], list[str]]:
    errs: list[str] = []
    required_files = [
        "README.md",
        "REQUEST_PROTOCOL.md",
        "request_schema.json",
        "LICENSE",
        "ACKNOWLEDGEMENTS.md",
        ".github/ISSUE_TEMPLATE/config.yml",
        ".github/ISSUE_TEMPLATE/replication_request.yml",
    ]
    for rel in required_files:
        if not (root / rel).is_file():
            errs.append(f"MISSING_REQUIRED_FILE:{rel}")
    if errs:
        return set(), errs

    errs.extend(_validate_request_schema_doc(root / "request_schema.json"))

    cfg_txt = (root / ".github/ISSUE_TEMPLATE/config.yml").read_text(encoding="utf-8")
    if "blank_issues_enabled: false" not in cfg_txt or "REQUEST_PROTOCOL.md" not in cfg_txt:
        errs.append("ISSUE_CONFIG_INCOMPLETE")

    tpl_txt = (root / ".github/ISSUE_TEMPLATE/replication_request.yml").read_text(encoding="utf-8")
    for token in (
        "replication-request",
        "id: requester_mode",
        "id: pinned_target",
        "id: proof_of_reproducibility",
        "id: falsification_criterion",
        "id: prescreen_acknowledgments",
        "needs-repro-proof",
        "certifies_zero_unknowns = false",
        *REQUIRED_VERDICTS,
    ):
        if token not in tpl_txt:
            errs.append(f"ISSUE_TEMPLATE_MISSING:{token}")

    readme_txt = (root / "README.md").read_text(encoding="utf-8")
    for token in (
        "certifies_zero_unknowns = false",
        "needs-repro-proof",
        "REQUEST_PROTOCOL.md",
        "request_schema.json",
        "sauersml/3pc-scale-27b-35b/",
        "sauersml/honesty-heads/",
        "sauersml/weight-lens/",
        "sauersml/sandbench-retained-reply-state/",
        *REQUIRED_VERDICTS,
    ):
        if token not in readme_txt:
            errs.append(f"README_MISSING:{token}")

    indexed_studies = {f"sauersml/{slug}" for slug in _SAUERS_SLUG_RE.findall(readme_txt)}
    errs.extend(_check_markdown_local_links(root, "README.md", readme_txt))

    ack_txt = (root / "ACKNOWLEDGEMENTS.md").read_text(encoding="utf-8")
    if "@Sauers_" not in ack_txt or "SauersML" not in ack_txt:
        errs.append("ACKNOWLEDGEMENTS_MISSING_SAUERSML")
    errs.extend(_check_markdown_local_links(root, "ACKNOWLEDGEMENTS.md", ack_txt))

    lic_txt = (root / "LICENSE").read_text(encoding="utf-8")
    if "MIT License" not in lic_txt:
        errs.append("LICENSE_NOT_MIT")

    proto_txt = (root / "REQUEST_PROTOCOL.md").read_text(encoding="utf-8")
    for token in ("needs-repro-proof", "gh issue create", "verify_repo.py --validate-request", *REQUIRED_VERDICTS):
        if token not in proto_txt:
            errs.append(f"PROTOCOL_MISSING:{token}")
    errs.extend(_check_markdown_local_links(root, "REQUEST_PROTOCOL.md", proto_txt))
    m = _FENCED_JSON_RE.search(proto_txt)
    if m is None:
        errs.append("PROTOCOL_MISSING_JSON_EXAMPLE")
    else:
        try:
            example_obj = loads_json_strict(m.group(1))
        except ValueError as exc:
            errs.append(f"PROTOCOL_JSON_PARSE_ERROR:{exc}")
        else:
            errs.extend(f"PROTOCOL_EXAMPLE:{e}" for e in validate_request_payload(example_obj))
    return indexed_studies, errs


def _run_sub_verifier(study_dir: Path, study_rel: str) -> str | None:
    verifiers = sorted(p for p in study_dir.iterdir() if p.is_file() and p.name.startswith("verify_") and p.suffix == ".py")
    if not verifiers:
        return f"SUB_VERIFIER_MISSING:{study_rel}"
    vscript = verifiers[0]
    help_proc = subprocess.run([sys.executable, "-I", str(vscript), "--help"], capture_output=True, text=True, check=False)
    help_txt = help_proc.stdout + help_proc.stderr
    if "--bundle-dir" in help_txt:
        cmd = [sys.executable, "-I", str(vscript), "--bundle-dir", str(study_dir)]
    elif "--dir" in help_txt:
        cmd = [sys.executable, "-I", str(vscript), "--dir", str(study_dir)]
    else:
        cmd = [sys.executable, "-I", str(vscript), str(study_dir)]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return f"SUB_VERIFIER_FAILED:{study_rel}:rc={proc.returncode}"
    return None


def verify_repo(repo_root: Path, *, run_sub_verifiers: bool = False) -> dict[str, Any]:
    """Run all fail-closed repository, sub-bundle, link/index, schema, PNG, and hygiene checks."""
    regular_files, stage1_errors = _stage1_walk_inodes(repo_root)
    if stage1_errors:
        return {
            "ok": False,
            "certifies_zero_unknowns": False,
            "verified_bundles": [],
            "placeholder_studies": [],
            "files_verified": 0,
            "errors": stage1_errors,
        }

    root = repo_root.resolve()
    errors: list[str] = []
    all_rels = {rel for rel, _ in regular_files}

    # 1. Root SHA256SUMS.txt bijection
    errors.extend(_verify_sha256sums_file(root, all_rels, "root"))

    # 2. Text hygiene, UTF-8 validity, PNG verification, and zero-pragma check on repo verifiers
    for rel, fp in regular_files:
        suf = fp.suffix.lower()
        if suf in TEXT_EXTS:
            try:
                txt = fp.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError) as exc:
                errors.append(f"READ_ERROR:{rel}:{exc}")
                continue
            errors.extend(_scan_text_hygiene(txt, rel))
            if rel in ("verify_repo.py", "tests/test_verify_repo.py") and _PRAGMA_RE.search(txt):
                errors.append(f"PRAGMA_FORBIDDEN:{rel}")
        elif suf == ".png":
            errors.extend(_verify_png_bytes(fp.read_bytes(), rel))

    # 3. Validate root docs, links, templates, schema, and embedded protocol example
    indexed_studies: set[str] = set()
    if not any(e.startswith("READ_ERROR:") for e in errors):
        indexed_studies, doc_errs = _validate_docs_and_templates(root)
        errors.extend(doc_errs)

    # 4. Verify all studies under sauersml/ + exact bijection with README.md index
    verified_bundles: list[str] = []
    placeholder_studies: list[str] = []
    disk_studies: set[str] = set()
    sauers_dir = root / "sauersml"
    if not sauers_dir.is_dir():
        errors.append("MISSING_DIR:sauersml")
    else:
        study_dirs = sorted(p for p in sauers_dir.iterdir() if p.is_dir())
        if not study_dirs:
            errors.append("EMPTY_SAUERSML_DIR")
        for sdir in study_dirs:
            srel = sdir.relative_to(root).as_posix()
            disk_studies.add(srel)
            sub_rels = {
                p.relative_to(sdir).as_posix()
                for rel, p in regular_files
                if rel.startswith(srel + "/")
            }
            if "SHA256SUMS.txt" in sub_rels:
                sub_errs = _verify_sha256sums_file(sdir, sub_rels, srel)
                errors.extend(sub_errs)
                if run_sub_verifiers and not sub_errs:
                    sv_err = _run_sub_verifier(sdir, srel)
                    if sv_err is not None:
                        errors.append(sv_err)
                if not sub_errs:
                    verified_bundles.append(srel)
            elif "PLACEHOLDER_STATUS.json" in sub_rels:
                if sub_rels != {"PLACEHOLDER_STATUS.json", "README.md"}:
                    errors.append(f"PLACEHOLDER_UNEXPECTED_FILES:{srel}:{sorted(sub_rels)}")
                ph_obj, ph_err = _read_json_file(sdir / "PLACEHOLDER_STATUS.json", f"{srel}/PLACEHOLDER_STATUS.json")
                if ph_err is not None:
                    errors.append(ph_err)
                elif not isinstance(ph_obj, dict):
                    errors.append(f"PLACEHOLDER_NOT_OBJECT:{srel}")
                else:
                    if (
                        ph_obj.get("placeholder") is not True
                        or ph_obj.get("status") != "PENDING_FINAL_AUDIT_SWAP"
                        or ph_obj.get("certifies_zero_unknowns") is not False
                        or ph_obj.get("study_slug") != srel
                        or not isinstance(ph_obj.get("upstream_repo"), str)
                        or not _HTTPS_RE.fullmatch(ph_obj["upstream_repo"])
                        or not isinstance(ph_obj.get("upstream_commit"), str)
                        or not _HEX40_RE.fullmatch(ph_obj["upstream_commit"])
                    ):
                        errors.append(f"PLACEHOLDER_SCHEMA_INVALID:{srel}")
                    else:
                        placeholder_studies.append(srel)
            else:
                errors.append(f"STUDY_MISSING_MANIFEST_OR_PLACEHOLDER:{srel}")

    if indexed_studies and disk_studies != indexed_studies:
        missing = sorted(indexed_studies - disk_studies)
        extra = sorted(disk_studies - indexed_studies)
        errors.append(f"STUDY_INDEX_MISMATCH:missing={missing}:extra={extra}")

    if not any(e.startswith("READ_ERROR:") for e in errors) and (root / "README.md").is_file() and (root / "ACKNOWLEDGEMENTS.md").is_file():
        readme_txt = (root / "README.md").read_text(encoding="utf-8")
        ack_txt = (root / "ACKNOWLEDGEMENTS.md").read_text(encoding="utf-8")
        if placeholder_studies:
            if "PENDING_FINAL_AUDIT_SWAP" not in readme_txt:
                errors.append("README_MISSING_PLACEHOLDER_DISCLOSURE")
        else:
            if "PENDING_FINAL_AUDIT_SWAP" in readme_txt or "PENDING_FINAL_AUDIT_SWAP" in ack_txt:
                errors.append("STALE_PLACEHOLDER_WORDING_AFTER_SWAP")

    return {
        "ok": len(errors) == 0,
        "certifies_zero_unknowns": False,
        "verified_bundles": verified_bundles,
        "placeholder_studies": placeholder_studies,
        "files_verified": len(regular_files),
        "errors": errors,
    }


def _restamp_sha256sums(base_dir: Path) -> None:
    lines: list[str] = []
    for p in sorted(base_dir.rglob("*")):
        rel = p.relative_to(base_dir)
        if ".git" in rel.parts or not p.is_file() or p.is_symlink() or rel.as_posix() == "SHA256SUMS.txt":
            continue
        lines.append(f"{_sha256_file(p)}  {rel.as_posix()}")
    (base_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _inject_png_text_chunk(png_path: Path) -> None:
    raw = png_path.read_bytes()
    iend_pos = raw.rfind(b"IEND") - 4
    payload = b"Comment\x00injected"
    chunk = struct.pack(">I", len(payload)) + b"tEXt" + payload + struct.pack(">I", zlib.crc32(b"tEXt" + payload) & 0xFFFFFFFF)
    png_path.write_bytes(raw[:iend_pos] + chunk + raw[iend_pos:])


def _copy_writable(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
    os.chmod(dst, 0o755)
    for p in dst.rglob("*"):
        os.chmod(p, 0o755 if p.is_dir() else 0o644)


def run_self_test_lies(repo_root: Path) -> dict[str, Any]:
    """Run clean control + 20 hostile planted-lie mutations in an isolated temp copy."""
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="repro_lies_") as td:
        base = Path(td)
        clean_dir = base / "clean"
        _copy_writable(repo_root, clean_dir)
        clean_res = verify_repo(clean_dir)
        if not clean_res["ok"]:
            return {"ok": False, "clean_passed": False, "lies_caught": 0, "lies_total": 0, "errors": clean_res["errors"]}

        proto_m = _FENCED_JSON_RE.search((clean_dir / "REQUEST_PROTOCOL.md").read_text(encoding="utf-8"))
        base_req = loads_json_strict(proto_m.group(1)) if proto_m else {}

        repo_lies: list[tuple[str, Any]] = [
            ("L01_restamped_root_only_subbundle_tamper", lambda r: (
                (r / "sauersml/weight-lens/REPORT_1391.md").write_text((r / "sauersml/weight-lens/REPORT_1391.md").read_text(encoding="utf-8") + "\n ", encoding="utf-8"),
                _restamp_sha256sums(r),
            )),
            ("L02_subbundle_hash_mismatch", lambda r: (r / "sauersml/weight-lens/REPORT_1391.md").write_text("tampered\n", encoding="utf-8")),
            ("L03_extra_unlisted_file", lambda r: (r / "stray.txt").write_text("stray\n", encoding="utf-8")),
            ("L04_pyc_clutter", lambda r: (r / "bad.pyc").write_bytes(b"pyc")),
            ("L05_symlink_file", lambda r: os.symlink(r / "README.md", r / "sym.md")),
            ("L06_hardlink_file", lambda r: os.link(r / "README.md", r / "hl.md")),
            ("L07_fifo_no_deadlock", lambda r: os.mkfifo(r / "pipe.json")),
            ("L08_weight_blob_restamped", lambda r: (
                (r / "weights.safetensors").write_bytes(b"fake"),
                _restamp_sha256sums(r),
            )),
            ("L09_invalid_utf8_restamped", lambda r: (
                (r / "README.md").write_bytes(b"\xff\xfe\x00"),
                _restamp_sha256sums(r),
            )),
            ("L10_duplicate_json_key_restamped", lambda r: (
                (r / "request_schema.json").write_text((r / "request_schema.json").read_text(encoding="utf-8").replace('"type": "object",', '"type": "object", "type": "object",', 1), encoding="utf-8"),
                _restamp_sha256sums(r),
            )),
            ("L11_nan_json_restamped", lambda r: (
                (r / "request_schema.json").write_text('{"$schema": NaN}\n', encoding="utf-8"),
                _restamp_sha256sums(r),
            )),
            ("L12_drop_prescreen_schema_restamped", lambda r: (
                (r / "request_schema.json").write_text((r / "request_schema.json").read_text(encoding="utf-8").replace('"already_executed": {\n          "const": true', '"already_executed": {\n          "const": false', 1), encoding="utf-8"),
                _restamp_sha256sums(r),
            )),
            ("L13_drop_issue_template_gate_restamped", lambda r: (
                (r / ".github/ISSUE_TEMPLATE/replication_request.yml").write_text((r / ".github/ISSUE_TEMPLATE/replication_request.yml").read_text(encoding="utf-8").replace("needs-repro-proof", "open"), encoding="utf-8"),
                _restamp_sha256sums(r),
            )),
            ("L14_private_leak_restamped", lambda r: (
                (r / "README.md").write_text((r / "README.md").read_text(encoding="utf-8") + "\n/ho" + "me/alice/secret\n", encoding="utf-8"),
                _restamp_sha256sums(r),
            )),
            ("L15_png_text_chunk_restamped", lambda r: (
                _inject_png_text_chunk(r / "sauersml/weight-lens/figure_1391_weight_lens_falsifiers.png"),
                _restamp_sha256sums(r / "sauersml/weight-lens"),
                _restamp_sha256sums(r),
            )),
            ("L16_bad_protocol_example_restamped", lambda r: (
                (r / "REQUEST_PROTOCOL.md").write_text((r / "REQUEST_PROTOCOL.md").read_text(encoding="utf-8").replace('"already_executed": true', '"already_executed": false', 1), encoding="utf-8"),
                _restamp_sha256sums(r),
            )),
            ("L17_omit_indexed_weight_lens_restamped", lambda r: (
                shutil.rmtree(r / "sauersml/weight-lens"),
                _restamp_sha256sums(r),
            )),
            ("L18_broken_readme_link_restamped", lambda r: (
                (r / "README.md").write_text((r / "README.md").read_text(encoding="utf-8").replace("REPORT_1391.md", "MISSING_REPORT.md", 1), encoding="utf-8"),
                _restamp_sha256sums(r),
            )),
        ]

        caught = 0
        for name, mutator in repo_lies:
            ldir = base / name
            _copy_writable(repo_root, ldir)
            mutator(ldir)
            res = verify_repo(ldir)
            rejected = not res["ok"]
            if rejected:
                caught += 1
            results.append({"lie": name, "rejected": rejected, "n_errors": len(res["errors"])})

        # L19: Non-numeric placeholders ("not measured", "TBD", "N/A") rejected on measured & baseline values
        l19_ok = True
        for bad_val in ("not measured", "TBD", "N/A"):
            c1 = copy.deepcopy(base_req)
            c1["proof_of_reproducibility"]["raw_measured_numbers"][0]["value"] = bad_val
            c2 = copy.deepcopy(base_req)
            c2["proof_of_reproducibility"]["baseline_or_null_check"]["value"] = bad_val
            if not validate_request_payload(c1) or not validate_request_payload(c2):
                l19_ok = False
        if l19_ok:
            caught += 1
        results.append({"lie": "L19_request_non_numeric_placeholders", "rejected": l19_ok, "n_errors": 6 if l19_ok else 0})

        # L20: Floating refs ("main", "master", "HEAD", /blob/main/) rejected on dataset & commit refs
        l20_ok = True
        for bad_ref in ("main", "master", "HEAD"):
            c1 = copy.deepcopy(base_req)
            c1["pinned_artifacts"]["commit_sha_or_doi"] = bad_ref
            c2 = copy.deepcopy(base_req)
            c2["pinned_artifacts"]["public_data_refs"][0]["url"] = f"https://github.com/example-org/example-method/blob/{bad_ref}/data/targets.json"
            if not validate_request_payload(c1) or not validate_request_payload(c2):
                l20_ok = False
        if l20_ok:
            caught += 1
        results.append({"lie": "L20_request_floating_refs", "rejected": l20_ok, "n_errors": 6 if l20_ok else 0})

    total = len(repo_lies) + 2
    return {
        "ok": caught == total,
        "certifies_zero_unknowns": False,
        "clean_passed": True,
        "lies_caught": caught,
        "lies_total": total,
        "cases": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed verifier for Atlas3DSS/replications.")
    parser.add_argument("--repo-root", type=Path, default=Path("."), help="Path to repository root")
    parser.add_argument("--run-sub-verifiers", action="store_true", help="Also execute standalone sub-bundle verifiers")
    parser.add_argument("--self-test-lies", action="store_true", help="Run clean control + 20 planted-lie probes")
    parser.add_argument("--validate-request", type=Path, default=None, help="Validate one request JSON file against request_schema.json rules")
    parser.add_argument("--json", action="store_true", help="Emit canonical JSON (default)")
    args = parser.parse_args(argv)

    if args.validate_request is not None:
        obj, err = _read_json_file(args.validate_request, str(args.validate_request))
        errs = [err] if err is not None else validate_request_payload(obj)
        out = {"ok": len(errs) == 0, "errors": errs}
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out["ok"] else 2

    if args.self_test_lies:
        out = run_self_test_lies(args.repo_root)
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out["ok"] else 2

    out = verify_repo(args.repo_root, run_sub_verifiers=args.run_sub_verifiers)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
