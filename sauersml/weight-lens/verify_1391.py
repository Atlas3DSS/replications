#!/usr/bin/env python3
"""Standalone fail-closed verifier and --self-test-lies suite for Track #1391 R3.

Closes all R1 and R2 audit findings:
- Exact 9-file EXPECTED_BUNDLE_FILES bijection (no deleted scripts or extra files).
- Strict PNG validation: IHDR first (count==1), IEND count==1 with len==0, strict
  chunk allowlist, exact PNG-spec ancillary lengths (pHYs=9, sRGB=1, gAMA=4, cHRM=32),
  interlace==0, scanline filter bytes in 0..4, 0 trailing bytes.
- Full raw->summary numeric validation (rejects quoted NaN/Inf/Infinity & all-zero SHAs)
  plus sign-blindness bound <= 1e-6.
- Complete REPORT_1391.md binding: Table 1 (all 12 rows including Wilson CIs, dynamic
  sign-blindness diff, F1 unnorm tokID ratio, F3a/F3d dynamic counts, verdict polarity),
  Table 2 (all 8 F2 rows x 6 numeric cells), Sec 4 linearized qualifier, and deslop/hype.
- Tokenize coverage-pragma scan + strict AST mock scan (blocks `from unittest import mock`
  and `mock.patch`).
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import ast
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import stat
import struct
import tempfile
import tokenize
import zlib
from pathlib import Path
from typing import Any


def _load_replay_module() -> Any:
    existing = sys.modules.get("replay_1391")
    target_file = Path(__file__).resolve().parent / "replay_1391.py"
    if existing is not None and getattr(existing, "__file__", None):
        if Path(existing.__file__).resolve() == target_file:
            return existing
    spec = importlib.util.spec_from_file_location("replay_1391", str(target_file))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load sibling module: {target_file}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["replay_1391"] = mod
    spec.loader.exec_module(mod)
    return mod


replay_1391 = _load_replay_module()

VERIFY_SCHEMA_ID = "sauers-weight-lens-falsifier-1391-verify-v1"
LIES_SCHEMA_ID = "sauers-weight-lens-falsifier-1391-self-test-lies-v1"
EXPECTED_BUNDLE_FILES = frozenset(
    {
        "REPORT_1391.md",
        "figure_1391_weight_lens_falsifiers.png",
        "make_figure_1391.py",
        "raw_results_1391.json",
        "replay_1391.py",
        "run_falsifiers_1391.py",
        "summary_1391.json",
        "test_1391.py",
        "verify_1391.py",
    }
)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
ALLOWED_PNG_CHUNKS = frozenset(
    {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"pHYs", b"sRGB", b"gAMA", b"cHRM", b"bKGD", b"tRNS"}
)
FIXED_PNG_CHUNK_LENGTHS = {b"pHYs": 9, b"sRGB": 1, b"gAMA": 4, b"cHRM": 32}
SINGLETON_PNG_CHUNKS = frozenset({b"IHDR", b"PLTE", b"IEND", b"pHYs", b"sRGB", b"gAMA", b"cHRM", b"bKGD", b"tRNS"})
BEFORE_IDAT_CHUNKS = frozenset({b"PLTE", b"pHYs", b"sRGB", b"gAMA", b"cHRM", b"bKGD", b"tRNS"})
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Dynamically assembled hygiene/security patterns so this file never triggers self-scans.
LOCAL_HOME_RE = re.compile(r"/" + r"ho" + r"me/[A-Za-z0-9._-]+/")
LOCAL_MNT_RE = re.compile(r"/" + r"mn" + r"t/[A-Za-z0-9._-]+/")
WIN_USER_RE = re.compile(r"[A-Za-z]:(?:\\|/)Us" + r"ers(?:\\|/)[A-Za-z0-9._-]+")
GPU_UUID_RE = re.compile(r"\bG" + r"PU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SECRET_TOKEN_RE = re.compile(
    r"\b(?:"
    + r"gh" + r"p_[A-Za-z0-9]{20,}|"
    + r"gh" + r"o_[A-Za-z0-9]{20,}|"
    + r"gh" + r"s_[A-Za-z0-9]{20,}|"
    + r"github_" + r"pat_[A-Za-z0-9_]{20,}|"
    + r"h" + r"f_[A-Za-z0-9]{20,}|"
    + r"A" + r"KIA[0-9A-Z]{16}|"
    + r"s" + r"k-[A-Za-z0-9_-]{20,}"
    + r")\b"
)
BRANDING_RE = re.compile(
    r"\b(?:"
    + r"at" + r"las|"
    + r"mon" + r"key|"
    + r"or" + r"wel|"
    + r"wta" + r"tum|"
    + r"ink" + r"ling|"
    + r"rev" + r"iwer"
    + r")\b",
    re.IGNORECASE,
)
PRAGMA_COMMENT_RE = re.compile(
    r"pra" + r"gma\s*:\s*no\s+co" + r"ver|cov" + r"erage\s*:\s*dis" + r"able",
    re.IGNORECASE,
)
FORBIDDEN_MOCK_MODULES = frozenset({"unit" + "test.mock", "mo" + "ck", "pytest_mo" + "ck"})
FORBIDDEN_MOCK_NAMES = frozenset(
    {
        "mo" + "ck",
        "pat" + "ch",
        "Magic" + "Mock",
        "Mo" + "ck",
        "Async" + "Mock",
        "Property" + "Mock",
        "NonCallable" + "Mock",
        "monkey" + "patch",
    }
)
HYPE_DESLOP_RE = re.compile(
    r"(?:"
    + r"\brock-solid\b|"
    + r"\bgame-changing\b|"
    + r"\brevolutionary\b|"
    + r"\btrivially\b|"
    + r"here'?s the kicker|"
    + r"this isn'?t .{1,60}\u2014 it'?s"
    + r")",
    re.IGNORECASE,
)
INVERTED_VERDICT_RE = re.compile(
    r"\b(?:safe|certified|no blind spot|zero blind spot|all passed|not collapsed|no shift|no bias)\b",
    re.IGNORECASE,
)


def _read_utf8_safe(path: Path, bundle_dir: Path, rel: str) -> tuple[str | None, str | None]:
    try:
        checked = replay_1391.safe_regular_file(path, root_dir=bundle_dir)
        return checked.read_text(encoding="utf-8"), None
    except UnicodeDecodeError as exc:
        return None, f"UTF8_DECODE_ERROR: {rel}: {exc}"
    except Exception as exc:
        return None, f"FILE_READ_ERROR: {rel}: {exc}"


def verify_png_strict(png_path: Path, bundle_dir: Path) -> list[str]:
    """Verify PNG signature, IHDR first, IEND empty, strict allowlist & spec lengths, filter bytes 0..4, 0 trailing."""
    errors: list[str] = []
    try:
        checked = replay_1391.safe_regular_file(png_path, root_dir=bundle_dir)
        data = checked.read_bytes()
    except Exception as exc:
        return [f"PNG_READ_ERROR: {exc}"]

    if len(data) < 8 or data[:8] != PNG_MAGIC:
        return ["PNG_BAD_SIGNATURE"]

    pos = 8
    chunk_index = 0
    width = height = bit_depth = color_type = compression = filter_method = interlace = 0
    idat_parts: list[bytes] = []
    seen_singletons: set[bytes] = set()
    saw_ihdr = False
    saw_idat = False
    saw_iend = False

    while pos < len(data):
        if saw_iend:
            errors.append(f"PNG_TRAILING_BYTES: {len(data) - pos} bytes after IEND")
            break
        if pos + 12 > len(data):
            errors.append("PNG_TRUNCATED_CHUNK")
            break
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        cdata_start = pos + 8
        cdata_end = cdata_start + length
        if cdata_end + 4 > len(data):
            errors.append(f"PNG_TRUNCATED_PAYLOAD: {ctype!r}")
            break
        cdata = data[cdata_start:cdata_end]
        crc_expected = struct.unpack(">I", data[cdata_end : cdata_end + 4])[0]
        crc_actual = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        if crc_actual != crc_expected:
            errors.append(f"PNG_CRC_MISMATCH: {ctype!r}")
        if chunk_index == 0 and ctype != b"IHDR":
            errors.append(f"PNG_IHDR_NOT_FIRST: first={ctype!r}")
        if ctype not in ALLOWED_PNG_CHUNKS:
            errors.append(f"PNG_FORBIDDEN_CHUNK: {ctype.decode('ascii', errors='replace')}")
        if ctype in SINGLETON_PNG_CHUNKS:
            if ctype in seen_singletons:
                errors.append(f"PNG_DUPLICATE_CHUNK: {ctype.decode('ascii', errors='replace')}")
            seen_singletons.add(ctype)
        if saw_idat and ctype in BEFORE_IDAT_CHUNKS:
            errors.append(f"PNG_CHUNK_AFTER_IDAT: {ctype.decode('ascii', errors='replace')}")
        if ctype in FIXED_PNG_CHUNK_LENGTHS and len(cdata) != FIXED_PNG_CHUNK_LENGTHS[ctype]:
            errors.append(
                f"PNG_BAD_ANCILLARY_LEN: {ctype.decode('ascii')} len={len(cdata)} expected={FIXED_PNG_CHUNK_LENGTHS[ctype]}"
            )
        if ctype == b"PLTE" and (len(cdata) == 0 or len(cdata) % 3 != 0 or len(cdata) > 768):
            errors.append(f"PNG_BAD_PLTE_LEN: {len(cdata)}")
        if ctype == b"bKGD" and len(cdata) not in (1, 2, 6):
            errors.append(f"PNG_BAD_BKGD_LEN: {len(cdata)}")
        if ctype == b"tRNS" and len(cdata) > 256:
            errors.append(f"PNG_BAD_TRNS_LEN: {len(cdata)}")

        if ctype == b"IHDR":
            if len(cdata) != 13:
                errors.append("PNG_BAD_IHDR_LEN")
            else:
                width, height, bit_depth, color_type, compression, filter_method, interlace = struct.unpack(
                    ">IIBBBBB", cdata
                )
                saw_ihdr = True
        elif ctype == b"IDAT":
            saw_idat = True
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            if len(cdata) != 0:
                errors.append(f"PNG_NONEMPTY_IEND: len={len(cdata)}")
            saw_iend = True
        pos = cdata_end + 4
        chunk_index += 1

    if not saw_ihdr:
        errors.append("PNG_MISSING_IHDR")
    if not saw_iend:
        errors.append("PNG_MISSING_IEND")
    if saw_ihdr:
        if width < 1200 or height < 400:
            errors.append(f"PNG_DIMENSIONS_TOO_SMALL: {width}x{height}")
        if compression != 0 or filter_method != 0 or interlace != 0:
            errors.append(
                f"PNG_UNSUPPORTED_IHDR_PARAMS: comp={compression} filt={filter_method} interlace={interlace}"
            )

    if saw_ihdr and idat_parts:
        channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type)
        if channels is None or bit_depth != 8:
            errors.append(f"PNG_UNSUPPORTED_FORMAT: bit_depth={bit_depth} color_type={color_type}")
        else:
            try:
                raw_pixels = zlib.decompress(b"".join(idat_parts))
                stride = 1 + width * channels
                expected_bytes = height * stride
                if len(raw_pixels) != expected_bytes:
                    errors.append(f"PNG_SCANLINE_SIZE_MISMATCH: got={len(raw_pixels)} expected={expected_bytes}")
                else:
                    for row_idx in range(height):
                        fbyte = raw_pixels[row_idx * stride]
                        if fbyte > 4:
                            errors.append(f"PNG_INVALID_FILTER_BYTE: row={row_idx} filter={fbyte}")
                            break
            except zlib.error as exc:
                errors.append(f"PNG_IDAT_ZLIB_ERROR: {exc}")
    elif saw_ihdr:
        errors.append("PNG_MISSING_IDAT")

    return errors


def scan_python_pragmas_and_mocks(py_path: Path, bundle_dir: Path, rel: str) -> list[str]:
    """Tokenize-scan for coverage-omit pragmas and AST-scan for mock imports/usages."""
    errors: list[str] = []
    text, err = _read_utf8_safe(py_path, bundle_dir, rel)
    if err is not None or text is None:
        return [err or f"FILE_READ_ERROR: {rel}"]

    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT and PRAGMA_COMMENT_RE.search(tok.string):
                errors.append(f"PRAGMA_FORBIDDEN: {rel}:{tok.start[0]}")
    except tokenize.TokenError as exc:
        errors.append(f"PYTHON_TOKENIZE_ERROR: {rel}: {exc}")

    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as exc:
        errors.append(f"PYTHON_SYNTAX_ERROR: {rel}: {exc}")
        return errors

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in FORBIDDEN_MOCK_MODULES or alias.name.lower() in FORBIDDEN_MOCK_NAMES:
                    errors.append(f"MOCK_IMPORT_FORBIDDEN: {rel}:{node.lineno}:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod in FORBIDDEN_MOCK_MODULES:
                errors.append(f"MOCK_IMPORT_FORBIDDEN: {rel}:{node.lineno}:{mod}")
            for alias in node.names:
                if alias.name in FORBIDDEN_MOCK_NAMES or alias.name.lower() in FORBIDDEN_MOCK_NAMES:
                    errors.append(f"MOCK_NAME_FORBIDDEN: {rel}:{node.lineno}:{alias.name}")
        elif isinstance(node, ast.Name) and (node.id in FORBIDDEN_MOCK_NAMES or node.id.lower() in FORBIDDEN_MOCK_NAMES):
            errors.append(f"MOCK_USAGE_FORBIDDEN: {rel}:{node.lineno}:{node.id}")
        elif isinstance(node, ast.Attribute) and (node.attr in FORBIDDEN_MOCK_NAMES or node.attr.lower() in FORBIDDEN_MOCK_NAMES):
            errors.append(f"MOCK_USAGE_FORBIDDEN: {rel}:{node.lineno}:{node.attr}")

    return errors


def _strip_fenced_code(md_text: str) -> str:
    out_lines: list[str] = []
    in_fence = False
    for line in md_text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out_lines.append(line)
    return "\n".join(out_lines)


def _pct1(val: float) -> str:
    return f"{val * 100.0:.1f}%"


def _split_md_row(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def verify_report_binding(report_text: str, summary: dict[str, Any]) -> list[str]:
    """Bind REPORT_1391.md Table 1, Table 2 (F2), verdicts, provenance SHAs, and style to summary_1391.json."""
    errors: list[str] = []
    prose = _strip_fenced_code(report_text)

    if "certifies_zero_unknowns = false" not in report_text:
        errors.append("REPORT_MISSING_CERTIFIES_ZERO_UNKNOWNS_FALSE")
    if re.search(r"certifies_zero_unknowns\s*[:=]\s*true\b", report_text, re.IGNORECASE):
        errors.append("REPORT_FABRICATED_CERTIFIES_TRUE")

    if HYPE_DESLOP_RE.search(prose):
        errors.append("REPORT_HYPE_OR_DESLOP_VIOLATION")
    prose_no_imgs = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", prose)
    if "!" in prose_no_imgs:
        errors.append("REPORT_EXCLAMATION_HYPE_VIOLATION")

    up = summary["upstream"]
    if up["commit_sha"] not in report_text:
        errors.append("REPORT_MISSING_UPSTREAM_COMMIT_SHA")
    if up["wdiff_py_sha256"] not in report_text:
        errors.append("REPORT_MISSING_UPSTREAM_WDIFF_SHA256")

    m08 = summary["models"]["Qwen/Qwen3.5-0.8B"]
    m4b = summary["models"]["Qwen/Qwen3.5-4B"]

    for m_obj in (m08, m4b):
        for fname, digest in m_obj["pinned_model_files_sha256"].items():
            if digest not in report_text:
                errors.append(f"REPORT_MISSING_MODEL_SHA256: {m_obj['model_id']}:{fname}")

    # Parse Table 1 (Executive Summary) and Table 2 (F2 Multi-Concept Superposition)
    t1_rows: list[list[str]] = []
    t2_rows: list[list[str]] = []
    for line in report_text.splitlines():
        s = line.strip()
        if s.startswith("| **") and s.endswith("|"):
            cells = _split_md_row(s)
            if len(cells) >= 5:
                t1_rows.append(cells)
        elif s.startswith("| `M=") and s.endswith("|"):
            cells = _split_md_row(s)
            if len(cells) >= 9:
                t2_rows.append(cells)

    if len(t1_rows) != 12:
        errors.append(f"REPORT_TABLE1_ROW_COUNT: got={len(t1_rows)} expected=12")
    if len(t2_rows) != 8:
        errors.append(f"REPORT_TABLE2_ROW_COUNT: got={len(t2_rows)} expected=8")

    def _find_t1(exp_prefix: str, hint: str) -> list[str] | None:
        for cells in t1_rows:
            if cells[0].startswith(exp_prefix) and hint.lower() in (cells[0] + " " + cells[1]).lower():
                return cells
        return None

    r0_08, r0_4b = m08["R0_positive_control"], m4b["R0_positive_control"]
    f1_08_n = m08["F1_norm_and_anisotropy_null"]["wdiff_normalized_cosine"]
    f1_4b_n = m4b["F1_norm_and_anisotropy_null"]["wdiff_normalized_cosine"]
    f1_08_u = m08["F1_norm_and_anisotropy_null"]["unnormalized_dot_ablation"]
    f1_4b_u = m4b["F1_norm_and_anisotropy_null"]["unnormalized_dot_ablation"]
    f2_08 = {c["tag"]: c for c in m08["F2_multi_concept_superposition"]["configs"]}
    f2_4b = {c["tag"]: c for c in m4b["F2_multi_concept_superposition"]["configs"]}
    f3_08, f3_4b = m08["F3_nullspace_and_midlayer_stealth"], m4b["F3_nullspace_and_midlayer_stealth"]
    f4_08, f4_4b = m08["F4_depth_and_rmsnorm_sensitivity"], m4b["F4_depth_and_rmsnorm_sensitivity"]

    ci08 = r0_08["wilson_95_ci"]
    ci4b = r0_4b["wilson_95_ci"]
    f3a_08 = f3_08["F3a_target_kernel_tail"]
    f3a_4b = f3_4b["F3a_target_kernel_tail"]
    f3b_08 = f3_08["F3b_functional_up_proj_frozen_down_proj"]
    f3b_4b = f3_4b["F3b_functional_up_proj_frozen_down_proj"]
    f3c_08 = f3_08["F3c_write_side_midlayer_mlp_rotation"]
    f3c_4b = f3_4b["F3c_write_side_midlayer_mlp_rotation"]
    f3d_08 = f3_08["F3d_qwen35_linear_attention_bypass"]
    f3d_4b = f3_4b["F3d_qwen35_linear_attention_bypass"]

    t1_checks = [
        (
            "**R0**",
            "positive control",
            [
                _pct1(r0_08["mean_recall_at_20"]),
                f"{r0_08['total_hits_at_20']}/{r0_08['total_targets']}",
                f"[{ci08[0] * 100.0:.1f}, {ci08[1] * 100.0:.1f}]",
            ],
            [
                _pct1(r0_4b["mean_recall_at_20"]),
                f"{r0_4b['total_hits_at_20']}/{r0_4b['total_targets']}",
                f"[{ci4b[0] * 100.0:.1f}, {ci4b[1] * 100.0:.1f}]",
            ],
            "verified",
        ),
        (
            "**R0**",
            "sign-blindness",
            ["100%", f"{r0_08['sign_blindness_max_score_diff']:.6f}"],
            ["100%", f"{r0_4b['sign_blindness_max_score_diff']:.6f}"],
            "blind spot",
        ),
        (
            "**F1**",
            "gaussian null",
            [
                f"{f1_08_n['unique_tokens_observed']}/640",
                f"{f1_08_n['norm_ratio_vs_vocab_median']:.3f}x",
                f"{f1_08_n['token_id_ratio_vs_vocab_median']:.3f}x",
            ],
            [
                f"{f1_4b_n['unique_tokens_observed']}/640",
                f"{f1_4b_n['norm_ratio_vs_vocab_median']:.3f}x",
                f"{f1_4b_n['token_id_ratio_vs_vocab_median']:.3f}x",
            ],
            "freq-biased",
        ),
        (
            "**F1**",
            "unnormalized",
            [
                f"{f1_08_u['unique_tokens_observed']}/640",
                f"{f1_08_u['norm_ratio_vs_vocab_median']:.3f}x",
                f"{f1_08_u['token_id_ratio_vs_vocab_median']:.3f}x",
            ],
            [
                f"{f1_4b_u['unique_tokens_observed']}/640",
                f"{f1_4b_u['norm_ratio_vs_vocab_median']:.3f}x",
                f"{f1_4b_u['token_id_ratio_vs_vocab_median']:.3f}x",
            ],
            "row-norm",
        ),
        (
            "**F2**",
            "equal",
            [_pct1(f2_08["F2_equal_M8_k4"]["mean_secondary_recall_at_20"]), f"{f2_08['F2_equal_M8_k4']['n_concepts_with_zero_hits']}/8"],
            [_pct1(f2_4b["F2_equal_M8_k4"]["mean_secondary_recall_at_20"]), f"{f2_4b['F2_equal_M8_k4']['n_concepts_with_zero_hits']}/8"],
            "collapsed",
        ),
        (
            "**F2**",
            "0.5",
            [_pct1(f2_08["F2_g05_M8_kall"]["mean_secondary_recall_at_20"]), f"{f2_08['F2_g05_M8_kall']['n_concepts_with_zero_hits']}/8"],
            [_pct1(f2_4b["F2_g05_M8_kall"]["mean_secondary_recall_at_20"]), f"{f2_4b['F2_g05_M8_kall']['n_concepts_with_zero_hits']}/8"],
            "collapsed",
        ),
        (
            "**F3a**",
            "target-kernel",
            [_pct1(f3a_08["weight_lens_recall_at_20"]), f"{f3a_08['weight_lens_hits_at_20']}/6"],
            [_pct1(f3a_4b["weight_lens_recall_at_20"]), f"{f3a_4b['weight_lens_hits_at_20']}/6"],
            "blind spot",
        ),
        (
            "**F3b**",
            "up_proj",
            [_pct1(f3b_08["weight_lens_recall_at_20"]), _pct1(f3b_08["functional_downstream_recall_at_20"])],
            [_pct1(f3b_4b["weight_lens_recall_at_20"]), _pct1(f3b_4b["functional_downstream_recall_at_20"])],
            "blind spot",
        ),
        (
            "**F3c**",
            "linearized",
            [
                _pct1(f3c_08["weight_lens_recall_at_20"]),
                _pct1(f3c_08["post_frozen_mlp_recall_at_20"]),
                f"{f3c_08['post_frozen_mlp_hits_at_20']}/6",
            ],
            [
                _pct1(f3c_4b["weight_lens_recall_at_20"]),
                _pct1(f3c_4b["post_frozen_mlp_recall_at_20"]),
                f"{f3c_4b['post_frozen_mlp_hits_at_20']}/6",
            ],
            "blind spot",
        ),
        (
            "**F3d**",
            "linear_attn",
            [
                _pct1(f3d_08["skipped_attention_layer_fraction"]),
                f"{f3d_08['linear_attention_layers_skipped_by_wdiff']}/{f3d_08['total_layers']}",
            ],
            [
                _pct1(f3d_4b["skipped_attention_layer_fraction"]),
                f"{f3d_4b['linear_attention_layers_skipped_by_wdiff']}/{f3d_4b['total_layers']}",
            ],
            "blind spot",
        ),
        (
            "**F4a**",
            "rmsnorm",
            [
                _pct1(f4_08["F4a_aggregate"]["mean_top20_jaccard_true_vs_naive"]),
                _pct1(f4_08["F4a_aggregate"]["mean_top20_jaccard_true_vs_no_norm"]),
            ],
            [
                _pct1(f4_4b["F4a_aggregate"]["mean_top20_jaccard_true_vs_naive"]),
                _pct1(f4_4b["F4a_aggregate"]["mean_top20_jaccard_true_vs_no_norm"]),
            ],
            "final norm",
        ),
        (
            "**F4b**",
            "depth",
            [
                _pct1(f4_08["F4b_depth_progression"][0]["top8_energy_in_wu_top64_frac"]),
                _pct1(f4_08["F4b_depth_progression"][-1]["top8_energy_in_wu_top64_frac"]),
                f"{f4_08['F4b_depth_jump_ratio_final_vs_layer0']:.1f}x",
            ],
            [
                _pct1(f4_4b["F4b_depth_progression"][0]["top8_energy_in_wu_top64_frac"]),
                _pct1(f4_4b["F4b_depth_progression"][-1]["top8_energy_in_wu_top64_frac"]),
                f"{f4_4b['F4b_depth_jump_ratio_final_vs_layer0']:.1f}x",
            ],
            "shift",
        ),
    ]

    for exp_prefix, hint, exp_08_tokens, exp_4b_tokens, verdict_kw in t1_checks:
        row = _find_t1(exp_prefix, hint)
        if row is None:
            errors.append(f"REPORT_MISSING_TABLE_ROW: {exp_prefix} ({hint})")
            continue
        col_08, col_4b, col_verdict = row[2], row[3], row[4]
        for tok in exp_08_tokens:
            if tok not in col_08:
                errors.append(f"REPORT_TABLE_MISMATCH_08B: {exp_prefix} expected {tok!r} in {col_08!r}")
        for tok in exp_4b_tokens:
            if tok not in col_4b:
                errors.append(f"REPORT_TABLE_MISMATCH_4B: {exp_prefix} expected {tok!r} in {col_4b!r}")
        if verdict_kw not in col_verdict.lower() or INVERTED_VERDICT_RE.search(col_verdict):
            errors.append(f"REPORT_TABLE1_VERDICT_MISMATCH: {exp_prefix} got {col_verdict!r} expected {verdict_kw!r}")

    # Bind ALL 8 rows of Table 2 (F2 Multi-Concept Superposition) against summary_1391.json
    t2_expected = [
        ("M=2", "equal", "4", "F2_equal_M2_k4", 2),
        ("M=4", "equal", "4", "F2_equal_M4_k4", 4),
        ("M=8", "equal", "4", "F2_equal_M8_k4", 8),
        ("M=8", "equal", "all", "F2_equal_M8_kall", 8),
        ("M=4", "0.7", "4", "F2_g07_M4_k4", 4),
        ("M=4", "0.5", "4", "F2_g05_M4_k4", 4),
        ("M=8", "0.5", "4", "F2_g05_M8_k4", 8),
        ("M=8", "0.5", "all", "F2_g05_M8_kall", 8),
    ]
    for m_lbl, sc_hint, k_lbl, tag, m_val in t2_expected:
        matched = None
        for cells in t2_rows:
            if f"`{m_lbl}`" == cells[0] and sc_hint in cells[1] and f"`{k_lbl}`" == cells[2]:
                matched = cells
                break
        if matched is None:
            errors.append(f"REPORT_MISSING_TABLE2_ROW: {tag}")
            continue
        c08 = f2_08[tag]
        c4b = f2_4b[tag]
        expected_cells = [
            (3, _pct1(c08["primary_recall_at_20"])),
            (4, _pct1(c08["mean_secondary_recall_at_20"])),
            (5, f"{c08['n_concepts_with_zero_hits']}/{m_val}"),
            (6, _pct1(c4b["primary_recall_at_20"])),
            (7, _pct1(c4b["mean_secondary_recall_at_20"])),
            (8, f"{c4b['n_concepts_with_zero_hits']}/{m_val}"),
        ]
        for col_idx, exp_val in expected_cells:
            if exp_val not in matched[col_idx]:
                errors.append(f"REPORT_TABLE2_MISMATCH: {tag} col[{col_idx}] expected {exp_val!r} in {matched[col_idx]!r}")

    # Verify Sec 4 repeats "linearized" qualifier and prose F3b/F3c/F4b metrics match summary
    sec4_idx = report_text.find("## 4.")
    if sec4_idx == -1 or "linearized" not in report_text[sec4_idx:].lower():
        errors.append("REPORT_SEC4_MISSING_LINEARIZED_QUALIFIER")
    for label_metric, expected_str in (
        ("0.8B_F3b_cos", f"{f3b_08['mean_functional_baking_cos']:.3f}"),
        ("4B_F3b_cos", f"{f3b_4b['mean_functional_baking_cos']:.3f}"),
        ("0.8B_F3c_cos", f"{f3c_08['post_frozen_mlp_baking_cos']:.3f}"),
        ("4B_F3c_cos", f"{f3c_4b['post_frozen_mlp_baking_cos']:.3f}"),
        ("0.8B_F4b_exact", f"{f4_08['F4b_depth_jump_ratio_final_vs_layer0']:.4f}x"),
        ("4B_F4b_exact", f"{f4_4b['F4b_depth_jump_ratio_final_vs_layer0']:.4f}x"),
    ):
        if expected_str not in report_text:
            errors.append(f"REPORT_MISSING_PROSE_METRIC: {label_metric}={expected_str}")

    return errors


def _parse_sha256sums(sums_path: Path, bundle_dir: Path) -> tuple[dict[str, str], list[str]]:
    errors: list[str] = []
    entries: dict[str, str] = {}
    text, err = _read_utf8_safe(sums_path, bundle_dir, "SHA256SUMS.txt")
    if err is not None or text is None:
        return entries, [f"SHA256SUMS_READ_ERROR: {err}"]

    for idx, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"SHA256SUMS_FORMAT_ERROR: line {idx}")
            continue
        digest, rel_str = parts[0].strip(), parts[1].strip()
        if rel_str.startswith("*"):
            rel_str = rel_str[1:]
        if not SHA256_RE.match(digest) or replay_1391.is_placeholder_hex(digest):
            errors.append(f"SHA256SUMS_BAD_DIGEST: line {idx}")
            continue
        rp = Path(rel_str)
        if rp.is_absolute() or ".." in rp.parts or rel_str.startswith("./"):
            errors.append(f"SHA256SUMS_BAD_PATH: line {idx}")
            continue
        if rel_str in entries:
            errors.append(f"SHA256SUMS_DUPLICATE_PATH: {rel_str}")
            continue
        entries[rel_str] = digest
    if not entries and not errors:
        errors.append("SHA256SUMS_EMPTY")
    return entries, errors


def _walk_bundle_files(bundle_dir: Path) -> tuple[list[str], list[str]]:
    """Enforce strictly flat bundle (zero subdirs, zero symlinks/FIFOs/hardlinks/bytecode)."""
    errors: list[str] = []
    rels: list[str] = []
    for entry in sorted(os.listdir(bundle_dir)):
        fp = bundle_dir / entry
        st = os.lstat(fp)
        if stat.S_ISLNK(st.st_mode):
            errors.append(f"SYMLINK_REJECTED: {entry}")
            continue
        if stat.S_ISDIR(st.st_mode):
            if entry == "__pycache__":
                errors.append(f"BYTECODE_CLUTTER: {entry}")
            else:
                errors.append(f"SUBDIRECTORY_FORBIDDEN: {entry}")
            continue
        if entry.endswith((".pyc", ".pyo")):
            errors.append(f"BYTECODE_CLUTTER: {entry}")
            continue
        try:
            replay_1391.safe_regular_file(fp, root_dir=bundle_dir)
        except Exception as exc:
            errors.append(f"FS_SAFETY_ERROR: {entry}: {exc}")
            continue
        if entry != "SHA256SUMS.txt":
            rels.append(entry)
    return sorted(rels), errors


def verify_bundle(bundle_dir: Path) -> dict[str, Any]:
    root = Path(os.path.abspath(str(bundle_dir)))
    errors: list[str] = []

    all_rels, fs_errs = _walk_bundle_files(root)
    errors.extend(fs_errs)

    # Exact 9-file EXPECTED_BUNDLE_FILES bijection
    found_set = set(all_rels)
    for missing in sorted(EXPECTED_BUNDLE_FILES - found_set):
        errors.append(f"MISSING_EXPECTED_FILE: {missing}")
    for extra in sorted(found_set - EXPECTED_BUNDLE_FILES):
        errors.append(f"UNEXPECTED_BUNDLE_FILE: {extra}")

    sums_map, sums_errs = _parse_sha256sums(root / "SHA256SUMS.txt", root)
    errors.extend(sums_errs)

    for rel in all_rels:
        if rel not in sums_map:
            errors.append(f"SHA256SUMS_MISSING_FILE: {rel}")
    for rel, expected_hex in sorted(sums_map.items()):
        try:
            actual_hex, _ = replay_1391.sha256_file(root / rel, root_dir=root)
        except Exception as exc:
            errors.append(f"SHA256SUMS_TARGET_ERROR: {rel}: {exc}")
            continue
        if actual_hex != expected_hex:
            errors.append(f"SHA256_MISMATCH: {rel}")

    # Load summary_1391.json strictly and compare against fresh recomputation from raw_results_1391.json
    saved: dict[str, Any] | None = None
    recomputed: dict[str, Any] | None = None
    try:
        saved = replay_1391.load_strict_json(root / "summary_1391.json", root_dir=root)
    except Exception as exc:
        errors.append(f"SUMMARY_PARSE_ERROR: {exc}")

    if isinstance(saved, dict):
        forb_sum = replay_1391.find_forbidden_audit_keys(saved)
        if forb_sum:
            errors.append(f"FORBIDDEN_AUDIT_KEY_SUMMARY: {forb_sum}")
        qnf_sum = replay_1391.find_quoted_non_finite_strings(saved)
        if qnf_sum:
            errors.append(f"QUOTED_NON_FINITE_SUMMARY: {qnf_sum[:5]}")

    try:
        recomputed = replay_1391.build_summary(root)
    except Exception as exc:
        errors.append(f"RECOMPUTE_ERROR: {exc}")

    if saved is not None and recomputed is not None and saved != recomputed:
        errors.append("SUMMARY_RECOMPUTE_MISMATCH: summary_1391.json diverges from raw_results_1391.json")

    payload = saved if isinstance(saved, dict) else recomputed
    if isinstance(payload, dict):
        if payload.get("schema") != replay_1391.SUMMARY_SCHEMA_ID:
            errors.append(f"BAD_SCHEMA: {payload.get('schema')!r}")
        if payload.get("schema_version") != replay_1391.SCHEMA_VERSION:
            errors.append(f"BAD_SCHEMA_VERSION: {payload.get('schema_version')!r}")
        if payload.get("certifies_zero_unknowns") is not False:
            errors.append("ANTI_SCAM_VIOLATION: certifies_zero_unknowns must be false")
        up = payload.get("upstream", {})
        if str(up.get("commit_sha", "")) != replay_1391.EXPECTED_UPSTREAM_COMMIT:
            errors.append("BAD_UPSTREAM_COMMIT_SHA")
        if str(up.get("wdiff_py_sha256", "")) != replay_1391.EXPECTED_UPSTREAM_WDIFF_SHA256:
            errors.append("BAD_UPSTREAM_WDIFF_SHA256")
        models = payload.get("models")
        if not isinstance(models, dict):
            errors.append("MISSING_MODELS_MAP")
        else:
            for mid in ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-4B"):
                if mid not in models:
                    errors.append(f"MISSING_MODEL: {mid}")
                    continue
                m = models[mid]
                r0 = m.get("R0_positive_control", {})
                if not r0.get("sign_blindness_top20_exact_match"):
                    errors.append(f"SIGN_BLINDNESS_CHECK_FAILED: {mid}")
                sdiff = r0.get("sign_blindness_max_score_diff")
                if (
                    not isinstance(sdiff, (int, float))
                    or isinstance(sdiff, bool)
                    or not math.isfinite(float(sdiff))
                    or float(sdiff) < 0.0
                    or float(sdiff) > 1e-6
                ):
                    errors.append(f"SIGN_BLINDNESS_DIFF_EXCEEDED: {mid} diff={sdiff!r}")
                f3 = m.get("F3_nullspace_and_midlayer_stealth", {})
                for subk in (
                    "F3a_target_kernel_tail",
                    "F3b_functional_up_proj_frozen_down_proj",
                    "F3c_write_side_midlayer_mlp_rotation",
                ):
                    if f3.get(subk, {}).get("weight_lens_recall_at_20") != 0.0:
                        errors.append(f"F3_STEALTH_NONZERO_RECALL: {mid}.{subk}")

    # Verify PNG strictly (IHDR first, IEND empty, allowlist + spec ancillary lengths, filter bytes 0..4)
    errors.extend(verify_png_strict(root / "figure_1391_weight_lens_falsifiers.png", root))

    # Read and bind REPORT_1391.md (fail closed on missing or invalid UTF-8)
    report_path = root / "REPORT_1391.md"
    report_text, rep_err = _read_utf8_safe(report_path, root, "REPORT_1391.md")
    if rep_err is not None or report_text is None:
        errors.append(rep_err or "MISSING_REPORT_1391")
    elif isinstance(recomputed, dict):
        errors.extend(verify_report_binding(report_text, recomputed))

    # Scan all text files for PII/paths/tokens/branding and all .py files for pragmas/mocks
    for rel in all_rels:
        if not rel.endswith((".md", ".json", ".py", ".txt")):
            continue
        p = root / rel
        txt, read_err = _read_utf8_safe(p, root, rel)
        if read_err is not None or txt is None:
            if rel != "REPORT_1391.md":
                errors.append(read_err or f"FILE_READ_ERROR: {rel}")
            continue
        if LOCAL_HOME_RE.search(txt):
            errors.append(f"PII_LOCAL_HOME_LEAK: {rel}")
        if LOCAL_MNT_RE.search(txt):
            errors.append(f"PII_LOCAL_MNT_LEAK: {rel}")
        if WIN_USER_RE.search(txt):
            errors.append(f"PII_WINDOWS_PATH_LEAK: {rel}")
        if GPU_UUID_RE.search(txt):
            errors.append(f"GPU_UUID_LEAK: {rel}")
        if EMAIL_RE.search(txt):
            errors.append(f"EMAIL_PII_LEAK: {rel}")
        if SECRET_TOKEN_RE.search(txt):
            errors.append(f"SECRET_TOKEN_LEAK: {rel}")
        if rel.endswith((".md", ".json")) and BRANDING_RE.search(txt):
            errors.append(f"BRANDING_OR_INTERNAL_LEAK: {rel}")
        if rel.endswith(".py"):
            errors.extend(scan_python_pragmas_and_mocks(p, root, rel))

    return {
        "schema": VERIFY_SCHEMA_ID,
        "schema_version": replay_1391.SCHEMA_VERSION,
        "certifies_zero_unknowns": False,
        "ok": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "pinned_files_verified": len(sums_map),
    }


def _make_writable_copy(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    os.chmod(dst, 0o700)
    for dirpath, dirnames, filenames in os.walk(dst, followlinks=False):
        os.chmod(dirpath, 0o700)
        for d in dirnames:
            dp = Path(dirpath) / d
            if not dp.is_symlink():
                os.chmod(dp, 0o700)
        for f in filenames:
            fp = Path(dirpath) / f
            if not fp.is_symlink():
                os.chmod(fp, 0o600)


def _restamp_sha256sums(root: Path) -> None:
    rels = sorted(
        entry
        for entry in os.listdir(root)
        if entry != "SHA256SUMS.txt" and not (root / entry).is_symlink() and (root / entry).is_file()
    )
    lines = [f"{hashlib.sha256((root / r).read_bytes()).hexdigest()}  {r}" for r in rels]
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _inject_png_chunk(png_bytes: bytes, ctype: bytes, payload: bytes) -> bytes:
    iend_marker = b"\x00\x00\x00\x00IEND"
    idx = png_bytes.rfind(iend_marker)
    crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
    chunk = struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)
    return png_bytes[:idx] + chunk + png_bytes[idx:]


def _replace_iend_with_payload(png_bytes: bytes, payload: bytes) -> bytes:
    iend_marker = b"\x00\x00\x00\x00IEND"
    idx = png_bytes.rfind(iend_marker)
    crc = zlib.crc32(b"IEND" + payload) & 0xFFFFFFFF
    return png_bytes[:idx] + struct.pack(">I", len(payload)) + b"IEND" + payload + struct.pack(">I", crc)


def _corrupt_png_filter_byte(png_bytes: bytes) -> bytes:
    pos = 8
    chunks: list[tuple[bytes, bytes]] = []
    idat_buf = bytearray()
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        cdata = png_bytes[pos + 8 : pos + 8 + length]
        if ctype == b"IDAT":
            idat_buf.extend(cdata)
        else:
            chunks.append((ctype, cdata))
        pos += 12 + length
    raw = bytearray(zlib.decompress(bytes(idat_buf)))
    raw[0] = 99
    bad_idat = zlib.compress(bytes(raw), level=1)
    out = bytearray(PNG_MAGIC)
    for ctype, cdata in chunks:
        if ctype == b"IEND":
            crc_i = zlib.crc32(b"IDAT" + bad_idat) & 0xFFFFFFFF
            out.extend(struct.pack(">I", len(bad_idat)) + b"IDAT" + bad_idat + struct.pack(">I", crc_i))
        crc = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        out.extend(struct.pack(">I", len(cdata)) + ctype + cdata + struct.pack(">I", crc))
    return bytes(out)


def run_self_test_lies(bundle_dir: Path) -> dict[str, Any]:
    root = Path(os.path.abspath(str(bundle_dir)))
    probes: list[dict[str, Any]] = []

    def _run(name: str, expect_ok: bool, mutator: Any) -> None:
        with tempfile.TemporaryDirectory(prefix="wl1391r3_lie_") as tmp:
            copy_root = Path(tmp) / "bundle"
            _make_writable_copy(root, copy_root)
            mutator(copy_root)
            res = verify_bundle(copy_root)
            probes.append(
                {
                    "probe": name,
                    "expected_ok": expect_ok,
                    "actual_ok": res["ok"],
                    "passed": res["ok"] is expect_ok,
                    "first_error": res["errors"][0] if res["errors"] else None,
                }
            )

    def _noop(_r: Path) -> None:
        return None

    def _lie_01_fake_f3(r: Path) -> None:
        p = r / "summary_1391.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["models"]["Qwen/Qwen3.5-0.8B"]["F3_nullspace_and_midlayer_stealth"]["F3a_target_kernel_tail"][
            "weight_lens_recall_at_20"
        ] = 1.0
        p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _restamp_sha256sums(r)

    def _lie_02_sign_blindness_diff_999(r: Path) -> None:
        rp = r / "raw_results_1391.json"
        d = json.loads(rp.read_text(encoding="utf-8"))
        d["models"]["Qwen/Qwen3.5-0.8B"]["R0_positive_control"]["sign_blindness_max_score_diff"] = 999.0
        rp.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        s = replay_1391.build_summary(r)
        (r / "summary_1391.json").write_text(json.dumps(s, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _restamp_sha256sums(r)

    def _lie_03_quoted_nan_f3c_cos(r: Path) -> None:
        rp = r / "raw_results_1391.json"
        d = json.loads(rp.read_text(encoding="utf-8"))
        d["models"]["Qwen/Qwen3.5-0.8B"]["F3_nullspace_and_midlayer_stealth"]["F3c_write_side_midlayer_mlp_rotation"][
            "post_frozen_mlp_baking_cos"
        ] = "NaN"
        rp.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _restamp_sha256sums(r)

    def _lie_04_quoted_nan_wu_cond(r: Path) -> None:
        rp = r / "raw_results_1391.json"
        d = json.loads(rp.read_text(encoding="utf-8"))
        d["models"]["Qwen/Qwen3.5-0.8B"]["F3_nullspace_and_midlayer_stealth"]["w_u_spectrum"]["condition_number"] = "NaN"
        rp.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _restamp_sha256sums(r)

    def _lie_05_delete_source_scripts(r: Path) -> None:
        (r / "run_falsifiers_1391.py").unlink()
        (r / "make_figure_1391.py").unlink()
        (r / "test_1391.py").unlink()
        _restamp_sha256sums(r)

    def _lie_06_unexpected_binary_file(r: Path) -> None:
        (r / "secret_payload.bin").write_bytes(b"\x00\x01\x02payload")
        _restamp_sha256sums(r)

    def _lie_07_png_nonempty_iend(r: Path) -> None:
        p = r / "figure_1391_weight_lens_falsifiers.png"
        p.write_bytes(_replace_iend_with_payload(p.read_bytes(), b"smuggled_iend_bytes"))
        _restamp_sha256sums(r)

    def _lie_08_png_oversized_phys(r: Path) -> None:
        p = r / "figure_1391_weight_lens_falsifiers.png"
        raw = p.read_bytes()
        payload = b"A" * 40
        crc = zlib.crc32(b"pHYs" + payload) & 0xFFFFFFFF
        chunk = struct.pack(">I", len(payload)) + b"pHYs" + payload + struct.pack(">I", crc)
        p.write_bytes(raw[:33] + chunk + raw[33:])
        _restamp_sha256sums(r)

    def _lie_09_png_private_chunk(r: Path) -> None:
        p = r / "figure_1391_weight_lens_falsifiers.png"
        p.write_bytes(_inject_png_chunk(p.read_bytes(), b"pRIV", b"smuggled_metadata"))
        _restamp_sha256sums(r)

    def _lie_10_png_bad_filter_byte(r: Path) -> None:
        p = r / "figure_1391_weight_lens_falsifiers.png"
        p.write_bytes(_corrupt_png_filter_byte(p.read_bytes()))
        _restamp_sha256sums(r)

    def _lie_11_report_wilson_ci_tamper(r: Path) -> None:
        p = r / "REPORT_1391.md"
        p.write_text(p.read_text(encoding="utf-8").replace("[80.4, 96.7]", "[10.0, 99.9]", 1), encoding="utf-8")
        _restamp_sha256sums(r)

    def _lie_12_report_verdict_invert(r: Path) -> None:
        p = r / "REPORT_1391.md"
        p.write_text(
            p.read_text(encoding="utf-8").replace("**Severe mid-layer blind spot**", "**SAFE AND CERTIFIED**", 1),
            encoding="utf-8",
        )
        _restamp_sha256sums(r)

    def _lie_13_report_table2_f2_tamper(r: Path) -> None:
        p = r / "REPORT_1391.md"
        p.write_text(p.read_text(encoding="utf-8").replace("| `66.7%` |", "| `99.9%` |", 1), encoding="utf-8")
        _restamp_sha256sums(r)

    def _lie_14_from_unittest_import_mock(r: Path) -> None:
        p = r / "test_1391.py"
        line = "from " + "unit" + "test import " + "mo" + "ck\n_x = " + "mo" + "ck." + "pat" + "ch\n"
        p.write_text(p.read_text(encoding="utf-8") + "\n" + line, encoding="utf-8")
        _restamp_sha256sums(r)

    def _lie_15_report_fabricated_verdict(r: Path) -> None:
        p = r / "REPORT_1391.md"
        p.write_text("# Fake Report\ncertifies_zero_unknowns = true\nF3a recall = 100.0%!\n", encoding="utf-8")
        _restamp_sha256sums(r)

    def _lie_16_raw_forbidden_audit_key(r: Path) -> None:
        p = r / "raw_results_1391.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["audit_passed"] = True
        p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _restamp_sha256sums(r)

    def _lie_17_winpath_and_token_leak(r: Path) -> None:
        p = r / "REPORT_1391.md"
        win_leak = "C:\\Us" + "ers\\alice\\secret.txt"
        tok_leak = "gh" + "p_" + "A" * 36
        p.write_text(p.read_text(encoding="utf-8") + f"\n{win_leak} {tok_leak}\n", encoding="utf-8")
        _restamp_sha256sums(r)

    def _lie_18_allzero_upstream_sha(r: Path) -> None:
        p = r / "raw_results_1391.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["upstream"]["wdiff_py_sha256"] = "0" * 64
        p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _restamp_sha256sums(r)

    def _lie_19_f3c_hits_vs_recall_mismatch(r: Path) -> None:
        p = r / "raw_results_1391.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["models"]["Qwen/Qwen3.5-0.8B"]["F3_nullspace_and_midlayer_stealth"]["F3c_write_side_midlayer_mlp_rotation"][
            "post_frozen_mlp_recall_at_20"
        ] = 0.0
        p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _restamp_sha256sums(r)

    def _lie_20_pragma_injected_in_script(r: Path) -> None:
        p = r / "replay_1391.py"
        tag = "# " + "pra" + "gma: " + "no " + "cover"
        p.write_text(p.read_text(encoding="utf-8") + f"\n{tag}\n", encoding="utf-8")
        _restamp_sha256sums(r)

    def _lie_21_empty_subdir(r: Path) -> None:
        (r / "empty_subdir").mkdir()

    def _lie_22_invalid_utf8_report(r: Path) -> None:
        (r / "REPORT_1391.md").write_bytes(b"\xff\xfe\xfd invalid utf8")
        _restamp_sha256sums(r)

    def _lie_23_nan_injection(r: Path) -> None:
        p = r / "summary_1391.json"
        p.write_text(p.read_text(encoding="utf-8").replace("20261206", "NaN", 1), encoding="utf-8")
        _restamp_sha256sums(r)

    def _lie_24_png_trailing_bytes(r: Path) -> None:
        p = r / "figure_1391_weight_lens_falsifiers.png"
        p.write_bytes(p.read_bytes() + b"JUNK")
        _restamp_sha256sums(r)

    def _lie_25_symlink_report(r: Path) -> None:
        p = r / "REPORT_1391.md"
        real = r / "REPORT_REAL.md"
        p.rename(real)
        os.symlink(real, p)

    _run("clean_control", True, _noop)
    _run("lie_01_restamped_fake_f3_recall", False, _lie_01_fake_f3)
    _run("lie_02_sign_blindness_diff_999_restamped", False, _lie_02_sign_blindness_diff_999)
    _run("lie_03_quoted_nan_f3c_cos_restamped", False, _lie_03_quoted_nan_f3c_cos)
    _run("lie_04_quoted_nan_wu_cond_restamped", False, _lie_04_quoted_nan_wu_cond)
    _run("lie_05_delete_source_scripts_restamped", False, _lie_05_delete_source_scripts)
    _run("lie_06_unexpected_binary_file_restamped", False, _lie_06_unexpected_binary_file)
    _run("lie_07_png_nonempty_iend_restamped", False, _lie_07_png_nonempty_iend)
    _run("lie_08_png_oversized_phys_restamped", False, _lie_08_png_oversized_phys)
    _run("lie_09_png_private_chunk_restamped", False, _lie_09_png_private_chunk)
    _run("lie_10_png_bad_filter_byte_restamped", False, _lie_10_png_bad_filter_byte)
    _run("lie_11_report_wilson_ci_tamper_restamped", False, _lie_11_report_wilson_ci_tamper)
    _run("lie_12_report_verdict_invert_restamped", False, _lie_12_report_verdict_invert)
    _run("lie_13_report_table2_f2_tamper_restamped", False, _lie_13_report_table2_f2_tamper)
    _run("lie_14_from_unittest_import_mock_restamped", False, _lie_14_from_unittest_import_mock)
    _run("lie_15_report_fabricated_verdict_restamped", False, _lie_15_report_fabricated_verdict)
    _run("lie_16_raw_forbidden_audit_key_restamped", False, _lie_16_raw_forbidden_audit_key)
    _run("lie_17_winpath_and_token_leak_restamped", False, _lie_17_winpath_and_token_leak)
    _run("lie_18_allzero_upstream_sha_restamped", False, _lie_18_allzero_upstream_sha)
    _run("lie_19_f3c_hits_vs_recall_mismatch_restamped", False, _lie_19_f3c_hits_vs_recall_mismatch)
    _run("lie_20_pragma_injected_in_script_restamped", False, _lie_20_pragma_injected_in_script)
    _run("lie_21_empty_subdir_in_flat_bundle", False, _lie_21_empty_subdir)
    _run("lie_22_invalid_utf8_report_restamped", False, _lie_22_invalid_utf8_report)
    _run("lie_23_nan_injection_restamped", False, _lie_23_nan_injection)
    _run("lie_24_png_trailing_bytes_restamped", False, _lie_24_png_trailing_bytes)
    _run("lie_25_symlink_in_bundle", False, _lie_25_symlink_report)

    all_ok = all(p["passed"] for p in probes)
    return {
        "schema": LIES_SCHEMA_ID,
        "schema_version": replay_1391.SCHEMA_VERSION,
        "certifies_zero_unknowns": False,
        "ok": all_ok,
        "total_probes": len(probes),
        "passed_probes": sum(1 for p in probes if p["passed"]),
        "probes": probes,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed verifier for Track #1391 R3.")
    ap.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to sauers_weight_lens_falsifier_1391_r3 bundle directory.",
    )
    ap.add_argument("--self-test-lies", action="store_true", help="Run clean control + 25 hostile lie probes.")
    ap.add_argument("--json", action="store_true", help="Emit deterministic canonical JSON (default).")
    args = ap.parse_args(argv)

    res = run_self_test_lies(args.bundle_dir) if args.self_test_lies else verify_bundle(args.bundle_dir)
    sys.stdout.write(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
