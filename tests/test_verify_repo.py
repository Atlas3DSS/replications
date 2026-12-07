#!/usr/bin/env python3
"""Zero-mock, zero-pragma stdlib unit tests for Atlas3DSS/replications verify_repo.py.

Safe under bare isolated mode (`env -u PYTHONDONTWRITEBYTECODE /usr/bin/python3 -I`)
and when executed directly from a `chmod 0555/0444` read-only repository copy.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from typing import Any
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_STUDIES = {
    "sauersml/3pc-scale-27b-35b",
    "sauersml/honesty-heads",
    "sauersml/weight-lens",
    "sauersml/sandbench-retained-reply-state",
}


def _load_verifier() -> Any:
    script = REPO_ROOT / "verify_repo.py"
    spec = importlib.util.spec_from_file_location("verify_repo", str(script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {script}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_repo"] = mod
    spec.loader.exec_module(mod)
    return mod


vr = _load_verifier()


def _valid_request() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "requester_mode": "agent",
        "target_claim": {
            "title": "Replicate synthetic benchmark claim on ExampleRepo",
            "summary": "ExampleRepo claims 95% accuracy on 50 held-out cases with open weights.",
            "primary_metric": "Held-out exact match accuracy (N=50)",
        },
        "pinned_artifacts": {
            "repo_or_paper_url": "https://github.com/example-org/example-repo",
            "commit_sha_or_doi": "0123456789abcdef0123456789abcdef01234567",
            "open_weights_refs": [
                {
                    "model_id": "Qwen/Qwen3.5-0.8B",
                    "revision_sha": "abcdef0123456789abcdef0123456789abcdef01",
                    "license": "Apache-2.0",
                }
            ],
            "public_data_refs": [
                {
                    "url": "https://github.com/example-org/example-repo/blob/0123456789abcdef0123456789abcdef01234567/data.jsonl",
                    "revision_or_sha256": "0123456789abcdef0123456789abcdef01234567",
                }
            ],
            "license": "MIT",
        },
        "proof_of_reproducibility": {
            "already_executed": True,
            "exact_commands": ["python3 eval.py --seed 1"],
            "raw_measured_numbers": [{"metric": "acc", "value": 0.94, "unit": "proportion", "sample_size": 50}],
            "baseline_or_null_check": {
                "description": "Random baseline over the exact same 50 prompts",
                "metric": "acc",
                "value": 0.50,
                "unit": "proportion",
                "sample_size": 50,
            },
        },
        "falsification_criterion": {
            "metric": "acc_delta_vs_null",
            "refutation_threshold": "delta < 0.05 or p >= 0.05",
            "description": "Refuted if treatment exceeds matched null by less than 5 percentage points on held-out prompts.",
        },
        "compute_estimate": "Pure CPU (~2 min)",
        "acknowledgments": {
            "public_pinned_artifacts_only": True,
            "accepts_needs_repro_proof_closure": True,
            "accepts_anti_file_drawer_publication": True,
            "published_verdicts_allowed": ["REPLICATED", "PARTIAL", "FALSIFIED", "NULL"],
            "acknowledges_certifies_zero_unknowns_false": True,
        },
    }


def _make_minimal_png() -> bytes:
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\x01\x02\x03")

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)

    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


class TestVerifyRepo(unittest.TestCase):
    def test_shipped_repo_and_cli_and_lies(self) -> None:
        res = vr.verify_repo(REPO_ROOT)
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(set(res["verified_bundles"]), EXPECTED_STUDIES)
        self.assertEqual(res["placeholder_studies"], [])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = vr.main(["--repo-root", str(REPO_ROOT), "--json"])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(buf.getvalue())["ok"])

        buf_lies = io.StringIO()
        with contextlib.redirect_stdout(buf_lies):
            rc_lies = vr.main(["--repo-root", str(REPO_ROOT), "--self-test-lies"])
        self.assertEqual(rc_lies, 0)
        lies_out = json.loads(buf_lies.getvalue())
        self.assertTrue(lies_out["ok"])
        self.assertEqual(lies_out["lies_caught"], 20)

    def test_placeholder_and_post_swap_consistency(self) -> None:
        with tempfile.TemporaryDirectory(prefix="repro_swap4_") as td:
            d = Path(td) / "repo4"
            vr._copy_writable(REPO_ROOT, d)

            # 1. Stale PENDING_FINAL_AUDIT_SWAP wording in a 4-bundle repo must fail closed.
            readme_p = d / "README.md"
            orig_readme = readme_p.read_text(encoding="utf-8")
            readme_p.write_text(orig_readme + "\nPENDING_FINAL_AUDIT_SWAP\n", encoding="utf-8")
            vr._restamp_sha256sums(d)
            stale_res = vr.verify_repo(d)
            self.assertFalse(stale_res["ok"])
            self.assertTrue(
                any("STALE_PLACEHOLDER_WORDING_AFTER_SWAP" in e for e in stale_res["errors"]),
                stale_res["errors"],
            )

            # 2. Valid 3+1 placeholder layout passes when README discloses PENDING_FINAL_AUDIT_SWAP,
            #    and fails closed when README omits the placeholder disclosure.
            readme_p.write_text(
                orig_readme.replace(
                    "sauersml/honesty-heads/REPORT_1390_R6.md",
                    "sauersml/honesty-heads/README.md",
                )
                + "\nPENDING_FINAL_AUDIT_SWAP\n",
                encoding="utf-8",
            )
            hh = d / "sauersml/honesty-heads"
            for child in list(hh.iterdir()):
                child.unlink()
            (hh / "README.md").write_text("# Placeholder\n", encoding="utf-8")
            (hh / "PLACEHOLDER_STATUS.json").write_text(
                json.dumps({
                    "placeholder": True,
                    "status": "PENDING_FINAL_AUDIT_SWAP",
                    "certifies_zero_unknowns": False,
                    "study_slug": "sauersml/honesty-heads",
                    "upstream_repo": "https://github.com/SauersML/honesty-heads",
                    "upstream_commit": "6c658755c400b95806bef2bca3f1cabfbddab342",
                }),
                encoding="utf-8",
            )
            vr._restamp_sha256sums(d)
            ph_ok = vr.verify_repo(d)
            self.assertTrue(ph_ok["ok"], ph_ok["errors"])
            self.assertEqual(ph_ok["placeholder_studies"], ["sauersml/honesty-heads"])

            # Removing disclosure while placeholder exists fails closed.
            readme_p.write_text(
                readme_p.read_text(encoding="utf-8").replace("PENDING_FINAL_AUDIT_SWAP", "DONE"),
                encoding="utf-8",
            )
            vr._restamp_sha256sums(d)
            self.assertTrue(
                any("README_MISSING_PLACEHOLDER_DISCLOSURE" in e for e in vr.verify_repo(d)["errors"])
            )

    def test_request_payload_validation_and_cli(self) -> None:
        good = _valid_request()
        self.assertEqual(vr.validate_request_payload(good), [])

        good_cpu = copy.deepcopy(good)
        good_cpu["pinned_artifacts"]["open_weights_refs"] = "none_cpu_only"
        good_cpu["pinned_artifacts"]["commit_sha_or_doi"] = "10.1234/example.2026"
        good_cpu["pinned_artifacts"]["public_data_refs"][0]["revision_or_sha256"] = "a" * 64
        good_cpu.pop("compute_estimate")
        self.assertEqual(vr.validate_request_payload(good_cpu), [])

        self.assertTrue(vr.validate_request_payload(["not-a-dict"]))
        bad_extra = copy.deepcopy(good)
        bad_extra["extra_field"] = 1
        self.assertTrue(vr.validate_request_payload(bad_extra))

        mutations: list[Any] = [
            lambda d: d.__setitem__("schema_version", "2.0.0"),
            lambda d: d.__setitem__("requester_mode", "bot"),
            lambda d: d.__setitem__("compute_estimate", "x"),
            lambda d: d.__setitem__("target_claim", {}),
            lambda d: d["target_claim"].__setitem__("title", "short"),
            lambda d: d["target_claim"].__setitem__("summary", "too short"),
            lambda d: d["target_claim"].__setitem__("primary_metric", "x"),
            lambda d: d.__setitem__("pinned_artifacts", {}),
            lambda d: d["pinned_artifacts"].__setitem__("repo_or_paper_url", "http://insecure.example"),
            lambda d: d["pinned_artifacts"].__setitem__("repo_or_paper_url", "https://github.com/org/repo/tree/main"),
            lambda d: d["pinned_artifacts"].__setitem__("commit_sha_or_doi", "main"),
            lambda d: d["pinned_artifacts"].__setitem__("license", "x"),
            lambda d: d["pinned_artifacts"].__setitem__("open_weights_refs", []),
            lambda d: d["pinned_artifacts"]["open_weights_refs"][0].__setitem__("revision_sha", "main"),
            lambda d: d["pinned_artifacts"].__setitem__("public_data_refs", []),
            lambda d: d["pinned_artifacts"]["public_data_refs"][0].__setitem__("url", "https://github.com/org/repo/blob/main/data.jsonl"),
            lambda d: d["pinned_artifacts"]["public_data_refs"][0].__setitem__("revision_or_sha256", "main"),
            lambda d: d.__setitem__("proof_of_reproducibility", {}),
            lambda d: d["proof_of_reproducibility"].__setitem__("already_executed", False),
            lambda d: d["proof_of_reproducibility"].__setitem__("exact_commands", []),
            lambda d: d["proof_of_reproducibility"].__setitem__("raw_measured_numbers", []),
            lambda d: d["proof_of_reproducibility"]["raw_measured_numbers"][0].__setitem__("value", "not measured"),
            lambda d: d["proof_of_reproducibility"]["raw_measured_numbers"][0].__setitem__("value", True),
            lambda d: d["proof_of_reproducibility"]["baseline_or_null_check"].__setitem__("value", "TBD"),
            lambda d: d["proof_of_reproducibility"]["baseline_or_null_check"].__setitem__("sample_size", 0),
            lambda d: d["falsification_criterion"].__setitem__("description", "too short"),
            lambda d: d.__setitem__("acknowledgments", {}),
            lambda d: d["acknowledgments"].__setitem__("accepts_needs_repro_proof_closure", False),
            lambda d: d["acknowledgments"].__setitem__("published_verdicts_allowed", ["REPLICATED"]),
            lambda d: d["target_claim"].__setitem__("summary", "See " + "alice@" + "example.com for private notes."),
        ]
        for idx, fn in enumerate(mutations):
            cand = copy.deepcopy(good)
            fn(cand)
            self.assertTrue(vr.validate_request_payload(cand), f"mutation {idx} should fail")

        with tempfile.TemporaryDirectory(prefix="repro_req_") as td:
            req_p = Path(td) / "req.json"
            req_p.write_text(json.dumps(good), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(vr.main(["--validate-request", str(req_p)]), 0)
            req_p.write_text('{"a":1,"a":2}', encoding="utf-8")
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                self.assertEqual(vr.main(["--validate-request", str(req_p)]), 2)

    def test_png_and_structural_edge_cases(self) -> None:
        good_png = _make_minimal_png()
        self.assertEqual(vr._verify_png_bytes(good_png, "good.png"), [])
        self.assertTrue(vr._verify_png_bytes(b"not-a-png", "bad_sig.png"))
        self.assertTrue(vr._verify_png_bytes(good_png[:-10], "trunc.png"))
        # Declared chunk length longer than remaining bytes triggers PNG_TRUNCATED_CHUNK
        overlong = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 999) + b"IHDR12345678"
        self.assertTrue(any("PNG_TRUNCATED_CHUNK" in e for e in vr._verify_png_bytes(overlong, "overlong.png")))
        # Corrupt CRC
        bad_crc = bytearray(good_png)
        bad_crc[32] ^= 0xFF
        self.assertTrue(vr._verify_png_bytes(bytes(bad_crc), "bad_crc.png"))
        # Bad IHDR length & unsupported interlace & color
        bad_ihdr = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 4) + b"IHDR1234" + struct.pack(">I", zlib.crc32(b"IHDR1234") & 0xFFFFFFFF)
        self.assertTrue(vr._verify_png_bytes(bad_ihdr, "bad_ihdr.png"))
        bad_inter = struct.pack(">IIBBBBB", 1, 1, 8, 9, 0, 0, 1)
        ch_bi = struct.pack(">I", 13) + b"IHDR" + bad_inter + struct.pack(">I", zlib.crc32(b"IHDR" + bad_inter) & 0xFFFFFFFF)
        ch_end = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", zlib.crc32(b"IEND") & 0xFFFFFFFF)
        self.assertTrue(vr._verify_png_bytes(b"\x89PNG\r\n\x1a\n" + ch_bi + ch_end, "bad_color.png"))
        # Corrupt zlib IDAT & wrong scanline length
        bad_z = struct.pack(">I", 4) + b"IDATxxxx" + struct.pack(">I", zlib.crc32(b"IDATxxxx") & 0xFFFFFFFF)
        ihdr_ok = good_png[8:33]
        self.assertTrue(vr._verify_png_bytes(b"\x89PNG\r\n\x1a\n" + ihdr_ok + bad_z + ch_end, "bad_zlib.png"))
        short_idat = zlib.compress(b"\x00\x01")
        ch_si = struct.pack(">I", len(short_idat)) + b"IDAT" + short_idat + struct.pack(">I", zlib.crc32(b"IDAT" + short_idat) & 0xFFFFFFFF)
        self.assertTrue(vr._verify_png_bytes(b"\x89PNG\r\n\x1a\n" + ihdr_ok + ch_si + ch_end, "bad_stride.png"))

        with tempfile.TemporaryDirectory(prefix="repro_struct_") as td:
            base = Path(td)
            self.assertFalse(vr.verify_repo(base / "nonexistent")["ok"])
            f_not_dir = base / "file.txt"
            f_not_dir.write_text("x", encoding="utf-8")
            self.assertFalse(vr.verify_repo(f_not_dir)["ok"])

            # Empty dir, __pycache__, symlink dir, missing SHA256SUMS, bad sums syntax
            d = base / "r1"
            d.mkdir()
            (d / "empty_sub").mkdir()
            (d / "__pycache__").mkdir()
            os.symlink(d / "empty_sub", d / "sym_dir")
            res1 = vr.verify_repo(d)
            self.assertFalse(res1["ok"])
            self.assertTrue(any("EMPTY_DIR_FORBIDDEN" in e for e in res1["errors"]))
            self.assertTrue(any("CLUTTER_FORBIDDEN" in e for e in res1["errors"]))
            self.assertTrue(any("SYMLINK_FORBIDDEN" in e for e in res1["errors"]))

            # Missing files, malformed SHA256SUMS, bad UTF-8 SHA256SUMS
            d2 = base / "r2"
            d2.mkdir()
            (d2 / "a.txt").write_text("hi\n", encoding="utf-8")
            self.assertFalse(vr.verify_repo(d2)["ok"])
            (d2 / "SHA256SUMS.txt").write_bytes(b"\xff\xfe\n")
            self.assertTrue(any("SHA256SUMS_READ_ERROR" in e for e in vr.verify_repo(d2)["errors"]))
            (d2 / "SHA256SUMS.txt").write_text("badline\n" + ("0" * 64) + "  SHA256SUMS.txt\n", encoding="utf-8")
            errs_s = vr.verify_repo(d2)["errors"]
            self.assertTrue(any("SHA256SUMS_MALFORMED" in e for e in errs_s))
            self.assertTrue(any("SHA256SUMS_INVALID_ENTRY" in e for e in errs_s))

            # Link escape and missing placeholder disclosure + schema checks
            d3 = base / "r3"
            vr._copy_writable(REPO_ROOT, d3)
            (d3 / "verify_repo.py").write_text((d3 / "verify_repo.py").read_text(encoding="utf-8") + "\n# pra" + "gma: no cover\n", encoding="utf-8")
            (d3 / ".github/ISSUE_TEMPLATE/config.yml").write_text("blank_issues_enabled: true\n", encoding="utf-8")
            (d3 / ".github/ISSUE_TEMPLATE/replication_request.yml").write_text("name: Empty\n", encoding="utf-8")
            (d3 / "README.md").write_text("# Empty [esc](../outside.md) [abs](/etc/hosts) [a](#top) [b](README.md#top)\n", encoding="utf-8")
            (d3 / "ACKNOWLEDGEMENTS.md").write_text("# Empty\n", encoding="utf-8")
            (d3 / "LICENSE").write_text("Other\n", encoding="utf-8")
            (d3 / "REQUEST_PROTOCOL.md").write_text("# No block\n", encoding="utf-8")
            (d3 / "request_schema.json").write_text(
                json.dumps({
                    "$schema": "wrong",
                    "additionalProperties": True,
                    "required": [],
                    "properties": {
                        "pinned_artifacts": {"properties": {"public_data_refs": {"items": {"type": "string"}}}},
                        "proof_of_reproducibility": {"properties": {
                            "already_executed": {"const": False},
                            "raw_measured_numbers": {"items": {"properties": {"value": {"type": ["number", "string"]}}}},
                            "baseline_or_null_check": {"properties": {"value": {"type": ["number", "string"]}}},
                        }},
                        "acknowledgments": {"properties": {
                            "published_verdicts_allowed": {"const": ["REPLICATED"]},
                            "accepts_needs_repro_proof_closure": {"const": False},
                        }},
                    },
                }),
                encoding="utf-8",
            )
            for child in list((d3 / "sauersml/honesty-heads").iterdir()):
                child.unlink()
            (d3 / "sauersml/honesty-heads/README.md").write_text("# ph\n", encoding="utf-8")
            (d3 / "sauersml/honesty-heads/extra.txt").write_text("x\n", encoding="utf-8")
            (d3 / "sauersml/honesty-heads/PLACEHOLDER_STATUS.json").write_text('{"placeholder":false}\n', encoding="utf-8")
            (d3 / "sauersml/mystery").mkdir()
            (d3 / "sauersml/mystery/x.txt").write_text("x\n", encoding="utf-8")
            vr._restamp_sha256sums(d3)
            errs3 = vr.verify_repo(d3)["errors"]
            for prefix in (
                "PRAGMA_FORBIDDEN",
                "ISSUE_CONFIG_INCOMPLETE",
                "ISSUE_TEMPLATE_MISSING",
                "README_MISSING",
                "MARKDOWN_LINK_ESCAPE",
                "ACKNOWLEDGEMENTS_MISSING_SAUERSML",
                "LICENSE_NOT_MIT",
                "PROTOCOL_MISSING_JSON_EXAMPLE",
                "SCHEMA_BAD_META",
                "SCHEMA_NOT_CLOSED",
                "SCHEMA_WEAK_DATA_PINS",
                "SCHEMA_NON_NUMERIC_MEASUREMENT_ALLOWED",
                "SCHEMA_MISSING_UNIT",
                "SCHEMA_BAD_VERDICTS_CONST",
                "SCHEMA_MISSING_REPRO_PROOF_ACK",
                "PLACEHOLDER_UNEXPECTED_FILES",
                "PLACEHOLDER_SCHEMA_INVALID",
                "STUDY_MISSING_MANIFEST_OR_PLACEHOLDER",
            ):
                self.assertTrue(any(prefix in e for e in errs3), f"expected {prefix} in {errs3}")

            # Non-dict schema, missing properties, non-dict placeholder, bad JSON placeholder, broken protocol JSON, missing placeholder disclosure
            (d3 / "request_schema.json").write_text('{"$schema":"https://json-schema.org/draft/2020-12/schema","additionalProperties":false,"required":[]}\n', encoding="utf-8")
            (d3 / "sauersml/honesty-heads/PLACEHOLDER_STATUS.json").write_text("[]\n", encoding="utf-8")
            (d3 / "REQUEST_PROTOCOL.md").write_text("```json\n{bad}\n```\n", encoding="utf-8")
            vr._restamp_sha256sums(d3)
            errs3b = vr.verify_repo(d3)["errors"]
            self.assertTrue(any("SCHEMA_MISSING_PROPERTIES" in e for e in errs3b))
            self.assertTrue(any("PLACEHOLDER_NOT_OBJECT" in e for e in errs3b))
            self.assertTrue(any("PROTOCOL_JSON_PARSE_ERROR" in e for e in errs3b))

            (d3 / "request_schema.json").write_text("[]\n", encoding="utf-8")
            (d3 / "sauersml/honesty-heads/PLACEHOLDER_STATUS.json").write_text("{bad\n", encoding="utf-8")
            vr._restamp_sha256sums(d3)
            errs3c = vr.verify_repo(d3)["errors"]
            self.assertTrue(any("SCHEMA_NOT_OBJECT" in e for e in errs3c))
            self.assertTrue(any("JSON_ERROR:sauersml/honesty-heads/PLACEHOLDER_STATUS.json" in e for e in errs3c))

            # Run self-test-lies on a broken repo root -> returns ok=False
            self.assertFalse(vr.run_self_test_lies(d2)["ok"])
            # Empty sauersml dir
            d4 = base / "r4"
            vr._copy_writable(REPO_ROOT, d4)
            for child in (d4 / "sauersml").iterdir():
                shutil.rmtree(child)
            (d4 / "sauersml/.keep").write_text("x\n", encoding="utf-8")
            vr._restamp_sha256sums(d4)
            self.assertTrue(any("EMPTY_SAUERSML_DIR" in e for e in vr.verify_repo(d4)["errors"]))

    def test_sub_verifiers_flag(self) -> None:
        with tempfile.TemporaryDirectory(prefix="repro_sv_") as td:
            d = Path(td) / "r"
            vr._copy_writable(REPO_ROOT, d)
            s1 = d / "sauersml/weight-lens"
            (s1 / "verify_1391.py").write_text("import sys\nif '--help' in sys.argv: print('--bundle-dir')\n", encoding="utf-8")
            vr._restamp_sha256sums(s1)
            s2 = d / "sauersml/3pc-scale-27b-35b"
            (s2 / "verify_1389_sauers_r3.py").write_text("import sys\nif '--help' in sys.argv: print('--dir')\n", encoding="utf-8")
            vr._restamp_sha256sums(s2)
            s3 = d / "sauersml/sandbench-retained-reply-state"
            (s3 / "verify_1392.py").write_text("import sys\nif '--help' in sys.argv: print('positional')\n", encoding="utf-8")
            vr._restamp_sha256sums(s3)
            s4 = d / "sauersml/honesty-heads"
            (s4 / "verify_honesty_heads_falsifier_1390_r6.py").write_text("import sys\nif '--help' in sys.argv: print('--dir')\n", encoding="utf-8")
            vr._restamp_sha256sums(s4)
            vr._restamp_sha256sums(d)
            res = vr.verify_repo(d, run_sub_verifiers=True)
            self.assertTrue(res["ok"], res["errors"])
            self.assertEqual(len(res["verified_bundles"]), 4)

            (s3 / "verify_1392.py").write_text("import sys\nsys.exit(0 if '--help' in sys.argv else 2)\n", encoding="utf-8")
            vr._restamp_sha256sums(s3)
            vr._restamp_sha256sums(d)
            self.assertTrue(any("SUB_VERIFIER_FAILED" in e for e in vr.verify_repo(d, run_sub_verifiers=True)["errors"]))

            (s3 / "verify_1392.py").unlink()
            vr._restamp_sha256sums(s3)
            vr._restamp_sha256sums(d)
            self.assertTrue(any("SUB_VERIFIER_MISSING" in e for e in vr.verify_repo(d, run_sub_verifiers=True)["errors"]))


if __name__ == "__main__":
    unittest.main()
