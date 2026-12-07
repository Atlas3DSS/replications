#!/usr/bin/env python3
"""Zero-mock unit tests for R3 verify_1392.py targeting >=95% relocated strict coverage."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import os
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import verify_1392 as v

BUNDLE_DIR = Path(__file__).resolve().parent


class TestVerify1392R3(unittest.TestCase):
    def test_clean_bundle_and_40_lies(self) -> None:
        res = v.verify_bundle(BUNDLE_DIR)
        self.assertTrue(res["ok"], res)
        self.assertEqual(v.main([str(BUNDLE_DIR)]), 0)
        lies = v.run_self_test_lies(BUNDLE_DIR)
        self.assertTrue(lies["ok"], lies)
        self.assertGreaterEqual(lies["total"], 40)
        self.assertEqual(v.main(["--self-test-lies", str(BUNDLE_DIR)]), 0)

    def test_root_and_sums_and_png_and_cs10_edges(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            self.assertFalse(v.verify_bundle(base / "nonexistent")["ok"])

            reg_file = base / "not_a_dir.txt"
            reg_file.write_text("x", encoding="utf-8")
            self.assertFalse(v.verify_bundle(reg_file)["ok"])

            empty = base / "empty"
            empty.mkdir()
            self.assertFalse(v.verify_bundle(empty)["ok"])

            bad1 = base / "bad1.txt"
            bad1.write_text("\nnot_a_hash  foo.txt\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                v.parse_sha256sums(bad1)

            bad2 = base / "bad2.txt"
            h = "a" * 64
            bad2.write_text(f"{h}  foo.txt\n{h}  foo.txt\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                v.parse_sha256sums(bad2)

            p_bad = base / "bad.png"
            p_bad.write_bytes(b"NOTAPNG")
            with self.assertRaises(ValueError):
                v.inspect_png(p_bad)

            p_trunc = base / "trunc.png"
            p_trunc.write_bytes(v.PNG_SIG + struct.pack(">I", 999) + b"IHDR" + b"\x00" * 30)
            with self.assertRaises(ValueError):
                v.inspect_png(p_trunc)

            p_no_iend = base / "no_iend.png"
            p_no_iend.write_bytes(v.PNG_SIG + struct.pack(">I", 13) + b"IHDR" + b"\x00" * 17)
            with self.assertRaises(ValueError):
                v.inspect_png(p_no_iend)

            # CS10 regexes: GPU UUID, host path, RFC1918 IP, branding/hostname, ticket hash
            d = base / "cs10"
            d.mkdir()
            fake_uuid = "GPU-" + "12345678-1234-1234-1234-123456789abc"
            fake_path = "/" + "home/" + "alice/file"
            fake_ip = "192." + "168.1.42"
            fake_brand = "foo_" + ("at" + "las") + "_bar"
            fake_ticket = "#" + "9876"
            (d / "sample.txt").write_text(
                f"{fake_uuid}\n{fake_path}\n{fake_ip}\n{fake_brand}\n{fake_ticket}\n",
                encoding="utf-8",
            )
            errs = v.scan_cs10_and_branding(d, ["sample.txt"])
            self.assertEqual(len(errs), 5, errs)

            # Inline extractor edge cases
            self.assertEqual(v._inline_extract_code("```python\nx = 1"), "x = 1")
            self.assertEqual(v._inline_extract_code("import os\n"), "import os")
            self.assertEqual(v._inline_extract_code("just prose"), "")
            self.assertEqual(v._inline_extract_code("```python\ndef (:\n```"), "def (:")
            self.assertEqual(v._inline_wilcoxon_w_pos([0.0, 0.0]), 0.0)

    def test_structural_and_recompute_error_branches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            dst = base / "b1"
            shutil.copytree(BUNDLE_DIR, dst)
            v._make_writable_tree(dst)

            # Subdir + hardlink rejection
            (dst / "subdir").mkdir()
            self.assertFalse(v.verify_bundle(dst)["ok"])
            (dst / "subdir").rmdir()

            hl = base / "hl_out"
            os.link(dst / "REPORT_1392.md", hl)
            self.assertFalse(v.verify_bundle(dst)["ok"])
            hl.unlink()

            # Malformed SHA256SUMS + key mismatch
            (dst / "SHA256SUMS.txt").write_text("bad\n", encoding="utf-8")
            self.assertFalse(v.verify_bundle(dst)["ok"])
            h = "b" * 64
            (dst / "SHA256SUMS.txt").write_text(f"{h}  only.txt\n", encoding="utf-8")
            self.assertFalse(v.verify_bundle(dst)["ok"])

            # Bad JSONL strict error
            orig_jsonl = (dst / "raw_sandbench_1392.jsonl").read_text(encoding="utf-8")
            (dst / "raw_sandbench_1392.jsonl").write_text('{"a":NaN}\n', encoding="utf-8")
            v._rewrite_sums(dst)
            self.assertFalse(v.verify_bundle(dst)["ok"])
            (dst / "raw_sandbench_1392.jsonl").write_text(orig_jsonl, encoding="utf-8")

            # Prompt link mismatch + splice out of bounds + bad status/immutability
            lines = orig_jsonl.splitlines()
            r0 = json.loads(lines[0])
            r0["prompt_sha256"] = "c" * 64
            lines[0] = json.dumps(r0, ensure_ascii=False)
            (dst / "raw_sandbench_1392.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

            m = json.loads((dst / "run_manifest_1392.json").read_text(encoding="utf-8"))
            m["all_models_sha256_immutable"] = False
            m["model_fingerprints"] = {}
            m["part_a_sandbench"]["output_sha256"] = v.sha256_file(dst / "raw_sandbench_1392.jsonl")
            (dst / "run_manifest_1392.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")

            rb = json.loads((dst / "raw_retained_1392.json").read_text(encoding="utf-8"))
            rb["models"]["Qwen2.5-7B-Instruct"]["self_checks"]["zero_shift_splice_max_abs_err"] = 1.0
            (dst / "raw_retained_1392.json").write_text(json.dumps(rb, indent=2) + "\n", encoding="utf-8")

            pr = json.loads((dst / "prompts_sandbench_1392.json").read_text(encoding="utf-8"))
            pr["prompt_count"] = 1
            (dst / "prompts_sandbench_1392.json").write_text(json.dumps(pr, indent=2) + "\n", encoding="utf-8")

            s = json.loads((dst / "summary_1392.json").read_text(encoding="utf-8"))
            s["status"] = "WRONG"
            (dst / "summary_1392.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
            v._rewrite_sums(dst)
            self.assertFalse(v.verify_bundle(dst)["ok"])
            self.assertEqual(v.main([str(dst)]), 1)

            # Inline recompute mismatch branches (Part A, Part B, contrasts, BH-FDR, REPORT)
            dst2 = base / "b2"
            shutil.copytree(BUNDLE_DIR, dst2)
            v._make_writable_tree(dst2)
            s2 = json.loads((dst2 / "summary_1392.json").read_text(encoding="utf-8"))
            first_ma = next(iter(s2["part_a_sandbench"]["models"]))
            bv = s2["part_a_sandbench"]["models"][first_ma]["by_valence"]["negative"]
            bv["hard_refusal_count"] = 99
            bv["ast_valid_untruncated_pct"] = 12.3
            pt0 = s2["part_a_sandbench"]["models"][first_ma]["paired_tests"]["negative_vs_positive"]["quality_score"]
            pt0["wilcoxon_w_pos"] = 999.0
            pt0["q_bh"] = 0.999999
            s2["fdr_total_tests"] = 1
            first_mb = next(iter(s2["part_b_retained_reply_state"]["models"]))
            arm0 = s2["part_b_retained_reply_state"]["models"][first_mb]["arms"]["stripped"]
            arm0["rank_accuracy_pct"] = 99.0
            arm0["top1_accuracy_pct"] = 99.0
            arm0["centered_logit_gap_nats"] = 9.9
            con0 = next(iter(s2["part_b_retained_reply_state"]["models"][first_mb]["contrasts"].values()))
            con0["wins_a"] = 999
            (dst2 / "summary_1392.json").write_text(json.dumps(s2, indent=2) + "\n", encoding="utf-8")
            (dst2 / "REPORT_1392.md").write_text("# Empty report\n", encoding="utf-8")
            v._rewrite_sums(dst2)
            res2 = v.verify_bundle(dst2)
            self.assertFalse(res2["ok"])
            self.assertGreaterEqual(len(res2["errors"]), 8)

            # Cover Part B missing-model, missing-arm, missing-contrast fail-closed branches
            for mut_kind in ("b_models", "b_arms", "b_cons"):
                dst3 = base / f"b3_{mut_kind}"
                shutil.copytree(BUNDLE_DIR, dst3)
                v._make_writable_tree(dst3)
                s3 = json.loads((dst3 / "summary_1392.json").read_text(encoding="utf-8"))
                mb = next(iter(s3["part_b_retained_reply_state"]["models"]))
                if mut_kind == "b_models":
                    s3["part_b_retained_reply_state"]["models"] = {}
                elif mut_kind == "b_arms":
                    s3["part_b_retained_reply_state"]["models"][mb]["arms"] = {}
                else:
                    s3["part_b_retained_reply_state"]["models"][mb]["contrasts"] = {}
                (dst3 / "summary_1392.json").write_text(json.dumps(s3, indent=2) + "\n", encoding="utf-8")
                v._rewrite_sums(dst3)
                self.assertFalse(v.verify_bundle(dst3)["ok"])

            # Cover _make_writable_tree with subdir and symlink
            wt = base / "wtree"
            wt.mkdir()
            (wt / "d").mkdir()
            (wt / "f").write_text("x", encoding="utf-8")
            (wt / "l").symlink_to(wt / "f")
            v._make_writable_tree(wt)


if __name__ == "__main__":
    unittest.main()
