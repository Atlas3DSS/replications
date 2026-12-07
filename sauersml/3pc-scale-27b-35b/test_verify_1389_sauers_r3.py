#!/usr/bin/env python3
"""Zero-mock, zero-pragma strict test suite for verify_1389_sauers_r3.py."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import io
import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
import zlib
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import verify_1389_sauers_r3 as ver  # noqa: E402


def _make_valid_png(width: int = 1200, height: int = 500) -> bytes:
    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00" * (width * 3 + 1))
    return ver.PNG_SIG + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _copy_writable_bundle(dst: Path) -> Path:
    shutil.copytree(_THIS_DIR, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    for dp, _, fns in os.walk(dst):
        os.chmod(dp, 0o755)
        for fn in fns:
            os.chmod(os.path.join(dp, fn), 0o644)
    return dst


class TestVerify1389SauersR3(unittest.TestCase):
    def test_valid_bundle_relocated_readonly_decoy_cli_and_self_test_lies(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ro = _copy_writable_bundle(root / "bundle 1389 r3 (ro)")
            decoy = root / "decoy_cwd"
            decoy.mkdir()
            (decoy / "verify_1389_sauers_r3.py").write_text("raise RuntimeError('decoy imported')\n", encoding="utf-8")
            for dp, _, fns in os.walk(ro, topdown=False):
                for fn in fns:
                    os.chmod(os.path.join(dp, fn), 0o444)
                os.chmod(dp, 0o555)
            try:
                env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
                env["PYTHONPATH"] = str(decoy)
                p1 = subprocess.run(
                    ["/usr/bin/python3", "-I", str(ro / "verify_1389_sauers_r3.py"), "--bundle-dir", str(ro)],
                    cwd=str(decoy),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p1.returncode, 0, p1.stderr)
                p1_out = json.loads(p1.stdout)
                self.assertTrue(p1_out["ok"])
                self.assertTrue(p1_out["cv5_permutations_replayed"])
                self.assertEqual(p1_out["r1_results_sha256_verified"], ver.PINNED_R1_RESULTS_SHA256)
                pyc = [p for p in ro.rglob("*") if p.name == "__pycache__" or p.suffix in (".pyc", ".pyo")]
                self.assertEqual(pyc, [])
            finally:
                for dp, _, fns in os.walk(ro):
                    os.chmod(dp, 0o755)
                    for fn in fns:
                        os.chmod(os.path.join(dp, fn), 0o644)

            # In-process CLI happy path (--skip-perm-replay), --write-report, 25/25 --self-test-lies, and exit code 2
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(ver.main(["--bundle-dir", str(ro), "--skip-perm-replay"]), 0)
            self.assertTrue(json.loads(out.getvalue())["ok"])

            out_w = io.StringIO()
            with redirect_stdout(out_w):
                self.assertEqual(ver.main(["--bundle-dir", str(ro), "--write-report"]), 0)
            self.assertIn("WROTE_REPORT_1389_R3:", out_w.getvalue())

            out_l = io.StringIO()
            with redirect_stdout(out_l):
                self.assertEqual(ver.main(["--bundle-dir", str(ro), "--self-test-lies"]), 0)
            rep = json.loads(out_l.getvalue())
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["caught"], 25)
            self.assertEqual(rep["total"], 25)

            (ro / "extra.txt").write_text("x\n", encoding="utf-8")
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(ver.main(["--bundle-dir", str(ro), "--skip-perm-replay"]), 2)
            self.assertIn("VERIFY_FAIL:", err.getvalue())

    def test_helpers_linalg_cv5_perm_containment_png_and_leaks(self) -> None:
        self.assertEqual(ver.req_int(1, "i"), 1)
        with self.assertRaises(ver.VerifyError):
            ver.req_int(True, "i")
        self.assertTrue(ver.req_bool(True, "b"))
        with self.assertRaises(ver.VerifyError):
            ver.req_bool(1, "b")
        self.assertEqual(ver.req_num(1.5, "n"), 1.5)
        for bad in (True, float("nan"), float("inf"), "x"):
            with self.assertRaises(ver.VerifyError):
                ver.req_num(bad, "n")
        self.assertEqual(ver.req_str("a", "s"), "a")
        for bad in (1, ""):
            with self.assertRaises(ver.VerifyError):
                ver.req_str(bad, "s")
        with self.assertRaises(ver.VerifyError):
            ver.req_dict([], "d")
        with self.assertRaises(ver.VerifyError):
            ver.req_list({}, "l")
        with self.assertRaises(ver.VerifyError):
            ver.parse_strict_json_bytes(b"\xff\xfe", "u")
        with self.assertRaises(ver.VerifyError):
            ver.parse_strict_json_bytes(b'{"a":1,"a":2}', "d")
        with self.assertRaises(ver.VerifyError):
            ver.parse_strict_json_bytes(b'{"a":NaN}', "c")
        with self.assertRaises(ver.VerifyError):
            ver.parse_strict_json_bytes(b"{bad", "s")

        zeros = [[0.0, 0.0, 0.0] for _ in range(6)]
        self.assertEqual(ver.procrustes_r2_3d(zeros, zeros), 0.0)
        self.assertEqual(ver.linear_cka_3d(zeros, zeros), 0.0)
        self.assertEqual(ver._vec_cos([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 0.0)
        self.assertEqual(ver._pearson([1.0, 1.0], [1.0, 2.0]), 0.0)
        self.assertEqual(len(ver._jacobi_eig_sym3([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])), 3)
        self.assertEqual(len(ver._jacobi_eig_sym3([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 3.0]])), 3)
        self.assertEqual(len(ver._solve_linear([[0.0, 0.0], [0.0, 1.0]], [0.0, 1.0])), 2)

        # Direct replay_cv5_permutation test covering both ge += 1 and normal Monte Carlo draws
        zs_small = [[float((i * 3 + j) % 7) for j in range(3)] for i in range(15)]
        yc_small = [[float((i + k) % 3 - 1) for i in range(15)] for k in range(3)]
        ss_small = [sum(v * v for v in col) for col in yc_small]
        _, ge_small, p_small = ver.replay_cv5_permutation(zs_small, yc_small, ss_small, n_perm=10, seed=42)
        self.assertGreaterEqual(ge_small, 1)
        self.assertGreater(p_small, 0.0)

        with self.assertRaises(ver.VerifyError):
            ver._parse_matrix([[1.0, 2.0]], 2, 3, "m")
        with self.assertRaises(ver.VerifyError):
            ver._parse_matrix([[1.0, 2.0]], 1, 3, "m")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bdir = root / "b"
            bdir.mkdir()
            (bdir / "f.txt").write_text("ok\n", encoding="utf-8")
            for bad_rel in ("", "/abs", "a\\b", "../x", "./f.txt"):
                with self.assertRaises(ver.VerifyError):
                    ver.safe_read_contained_file(bdir, bad_rel)
            sym = root / "sym"
            os.symlink(bdir, sym)
            with self.assertRaises(ver.VerifyError):
                ver.safe_read_contained_file(sym, "f.txt")
            with self.assertRaises(ver.VerifyError):
                ver.walk_contained_files(sym)
            ext = root / "ext"
            ext.mkdir()
            (ext / "x.txt").write_text("x\n", encoding="utf-8")
            os.symlink(ext, bdir / "sd")
            with self.assertRaises(ver.VerifyError):
                ver.safe_read_contained_file(bdir, "sd/x.txt")
            with self.assertRaises(ver.VerifyError):
                ver.walk_contained_files(bdir)
            (bdir / "sd").unlink()
            os.mkfifo(bdir / "fifo")
            with self.assertRaises(ver.VerifyError):
                ver.safe_read_contained_file(bdir, "fifo")
            with self.assertRaises(ver.VerifyError):
                ver.walk_contained_files(bdir)
            (bdir / "fifo").unlink()
            (bdir / "__pycache__").mkdir()
            with self.assertRaises(ver.VerifyError):
                ver.walk_contained_files(bdir)
            (bdir / "__pycache__").rmdir()
            (bdir / "a.pyc").write_bytes(b"0")
            with self.assertRaises(ver.VerifyError):
                ver.walk_contained_files(bdir)
            (bdir / "a.pyc").unlink()
            (bdir / "sub").mkdir()
            (bdir / "sub" / "ok.txt").write_text("ok\n", encoding="utf-8")
            self.assertIn("sub/ok.txt", ver.walk_contained_files(bdir))
            shutil.rmtree(bdir / "sub")
            with self.assertRaises(ver.VerifyError):
                ver.verify_sha256sums_bijection(bdir)
            (bdir / "SHA256SUMS.txt").write_text("bad\n", encoding="utf-8")
            with self.assertRaises(ver.VerifyError):
                ver.verify_sha256sums_bijection(bdir)
            (bdir / "SHA256SUMS.txt").write_text(f"{'0' * 64}  SHA256SUMS.txt\n", encoding="utf-8")
            with self.assertRaises(ver.VerifyError):
                ver.verify_sha256sums_bijection(bdir)
            b2 = _copy_writable_bundle(root / "b2")
            sums = (b2 / "SHA256SUMS.txt").read_text(encoding="utf-8")
            (b2 / "SHA256SUMS.txt").write_text("0" * 64 + sums[64:], encoding="utf-8")
            with self.assertRaises(ver.VerifyError):
                ver.verify_sha256sums_bijection(b2)

        with self.assertRaises(ver.VerifyError):
            ver.verify_png_no_text_chunks(b"BAD", "p")
        with self.assertRaises(ver.VerifyError):
            ver.verify_png_no_text_chunks(ver.PNG_SIG + struct.pack(">I", 99) + b"IHDR" + b"x", "p")
        with self.assertRaises(ver.VerifyError):
            ver.verify_png_no_text_chunks(ver.PNG_SIG + struct.pack(">I", 4) + b"IHDR" + b"1234" + b"crc!", "p")
        with self.assertRaises(ver.VerifyError):
            ver.verify_png_no_text_chunks(_make_valid_png(100, 100), "p")
        with self.assertRaises(ver.VerifyError):
            ver.scan_text_leaks("ip " + ".".join(("192", "168", "1", "9")), "doc")
        with self.assertRaises(ver.VerifyError):
            ver.scan_text_leaks("Powered by " + "At" + "las", "REPORT_1389_R3.md")
        with self.assertRaises(ver.VerifyError):
            ver.scan_text_leaks("Uses 24 noun-" + "free prompts.", "REPORT_1389_R3.md")
        with self.assertRaises(ver.VerifyError):
            ver.scan_text_leaks("Models are invariant to three " + "decimal places.", "REPORT_1389_R3.md")
        with self.assertRaises(ver.VerifyError):
            ver.verify_paraphrases_label_disjoint([], [])

    def test_field_level_rejections(self) -> None:
        raw_text = (_THIS_DIR / "sauers_3pc_scale_1389.json").read_text(encoding="utf-8")
        cv5_text = (_THIS_DIR / "cv5_perm_1389_r3.json").read_text(encoding="utf-8")
        png_info = {"width": 3671, "height": 1224, "bytes": 513067, "text_chunks": 0}
        pin = ver.PINNED_R1_RESULTS_SHA256

        def assert_mut_fails(fn: Any, cv5_fn: Any = None, *, sha_override: str = pin, check_pin: bool = False) -> None:
            obj = json.loads(raw_text)
            cobj = json.loads(cv5_text)
            if fn is not None:
                fn(obj)
            if cv5_fn is not None:
                cv5_fn(cobj)
            with self.assertRaises(ver.VerifyError):
                ver.recompute_from_data(
                    obj,
                    cobj,
                    sha_override,
                    png_info,
                    len(ver.REQUIRED_FILES),
                    verify_cv5_permutations=False,
                    enforce_pinned_r1_sha=check_pin,
                )

        # R1 pinned SHA and cv5_perm header, method, PCA scope, and per-site bindings
        assert_mut_fails(None, None, sha_override="0" * 64, check_pin=True)
        assert_mut_fails(None, lambda c: c.__setitem__("unexpected_extra", 1))
        assert_mut_fails(None, lambda c: c.__setitem__("schema_version", 2))
        assert_mut_fails(None, lambda c: c.__setitem__("study_id", "wrong"))
        assert_mut_fails(None, lambda c: c.__setitem__("source_results_file", "wrong.json"))
        assert_mut_fails(None, lambda c: c.__setitem__("source_results_sha256", "0" * 64))
        assert_mut_fails(None, lambda c: c.__setitem__("folds_definition", "random_5"))
        assert_mut_fails(None, lambda c: c.__setitem__("pca_scope_note", "PCA fit on training folds only."))
        assert_mut_fails(None, lambda c: c.__setitem__("permutation_method", "exhaustive_group"))
        assert_mut_fails(None, lambda c: c.__setitem__("n_perm", 100))
        assert_mut_fails(None, lambda c: c.__setitem__("seed", 999))
        assert_mut_fails(None, lambda c: c["models"].pop("qwen3_vl_8b_pure_softmax"))
        assert_mut_fails(None, lambda c: c["models"]["arete_27b_dense_hybrid"].__setitem__("EXTRA_SITE", {}))
        assert_mut_fails(None, lambda c: c["models"]["arete_27b_dense_hybrid"]["L50_last_token"].__setitem__("extra_key", 1))
        assert_mut_fails(None, lambda c: c["models"]["arete_27b_dense_hybrid"]["L50_last_token"].__setitem__("n_perm", 500))
        assert_mut_fails(None, lambda c: c["models"]["arete_27b_dense_hybrid"]["L50_last_token"].__setitem__("seed", 42))
        assert_mut_fails(None, lambda c: c["models"]["arete_27b_dense_hybrid"]["L50_last_token"].__setitem__("obs_cv5_r2", 0.99))
        assert_mut_fails(None, lambda c: c["models"]["arete_27b_dense_hybrid"]["L50_last_token"].__setitem__("obs_full_fit_r2", 0.99))
        assert_mut_fails(None, lambda c: c["models"]["arete_27b_dense_hybrid"]["L50_last_token"].__setitem__("stored_full_fit_qr_perm_p", 0.5))
        assert_mut_fails(None, lambda c: c["models"]["arete_27b_dense_hybrid"]["L50_last_token"].__setitem__("cv5_perm_p", 0.99))

        # Top-level & design count / unique-ID invariants
        assert_mut_fails(lambda o: o.__setitem__("schema_version", 2))
        assert_mut_fails(lambda o: o.__setitem__("study_id", "wrong"))
        assert_mut_fails(lambda o: o.__setitem__("audit_status", "APPROVED"))
        assert_mut_fails(lambda o: o.__setitem__("certifies_zero_unknowns", True))
        assert_mut_fails(lambda o: o.__setitem__("new_seals_created", 1))
        assert_mut_fails(lambda o: o.__setitem__("n_perm", 10))
        assert_mut_fails(lambda o: o.__setitem__("attribution", "no credit"))
        assert_mut_fails(lambda o: o["hardware"].__setitem__("offline_zero_downloads", False))
        assert_mut_fails(lambda o: o["design"].__setitem__("n_personas", 10))
        assert_mut_fails(lambda o: o["design"]["personas"][1].__setitem__("id", o["design"]["personas"][0]["id"]))
        assert_mut_fails(lambda o: o["design"]["personas"][1].__setitem__("name", o["design"]["personas"][0]["name"]))
        assert_mut_fails(lambda o: o["design"].__setitem__("n_named_anchors", 12))
        assert_mut_fails(lambda o: o["design"].__setitem__("n_neutral_prompts", 6))
        assert_mut_fails(lambda o: o["design"]["neutral_prompts"][1].__setitem__("id", o["design"]["neutral_prompts"][0]["id"]))
        assert_mut_fails(lambda o: o["design"].__setitem__("n_paraphrase_pairs", 25))
        assert_mut_fails(lambda o: o["design"]["paraphrases_24"].pop())
        assert_mut_fails(lambda o: o["design"]["paraphrase_lexical_audit"].__setitem__("count", 25))
        assert_mut_fails(lambda o: o["design"]["paraphrase_lexical_audit"].__setitem__("zero_word_and_stem_overlap", False))
        assert_mut_fails(lambda o: o["design"]["paraphrases_24"][0].__setitem__("id", "unknown"))
        assert_mut_fails(lambda o: o["design"]["paraphrases_24"][1].__setitem__("system_prompt", "You are teaching five-year-olds."))

        # Model provenance, weight counts, and site recomputation invariants
        assert_mut_fails(lambda o: o["models"].pop("qwen3_vl_8b_pure_softmax"))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"].__setitem__("full_shard_sha256_verified", False))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"].__setitem__("missing_keys_count", 1))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"].__setitem__("config_sha256", "bad"))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"].__setitem__("weight_files_sha256", []))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["weight_files_sha256"][1].__setitem__("file", o["models"]["arete_27b_dense_hybrid"]["weight_files_sha256"][0]["file"]))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["weight_files_sha256"][0].__setitem__("sha256", "bad"))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"].__setitem__("weight_file_count", 999))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"].__setitem__("shard_count", 999))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"].__setitem__("total_weight_bytes", 123))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["token_len_mean_180"].pop())
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["para_token_len_mean_24"].pop())
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L0_last_token"].__setitem__("degenerate", False))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"].__setitem__("degenerate", True))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"].__setitem__("singular_values", [1.0]))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"].__setitem__("singular_values", [0.0] * 12))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"].__setitem__("pc1_var_pct", 99.0))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"].__setitem__("pc2_var_pct", 99.0))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"].__setitem__("pc3_var_pct", 99.0))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"].__setitem__("top10_cum_var_pct", 99.9))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"].__setitem__("participation_ratio", 99.0))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"].__setitem__("n_pcs_50pct", 99))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"].__setitem__("n_pcs_80pct", 99))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["tag_alignment"].__setitem__("mean_best_1to1_abs_r", 0.99))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["tag_alignment"]["per_axis_subspace_r2_cv5"].__setitem__("warm_antag", 0.99))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["tag_alignment"].__setitem__("mean_subspace_r2_full", 0.99))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["tag_alignment"].__setitem__("procrustes_r2_standardized", 0.99))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["plain_assistant_geometry"].__setitem__("pc3_dist_to_researcher", 99.0))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["plain_assistant_geometry"].__setitem__("ratio_dist_analytic_over_fiction", 9.0))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["plain_assistant_geometry"].__setitem__("cos_pc3_to_researcher", -1.0))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["plain_assistant_geometry"].__setitem__("cos_pc3_to_analytic_centroid", -1.0))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["plain_assistant_geometry"].__setitem__("rank_examiner_among_179_pc3", 179))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["f1_paraphrase_control"].__setitem__("n_pairs", 25))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["f1_paraphrase_control"].__setitem__("top1_hits", 24))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["f1_paraphrase_control"].__setitem__("top3_hits", 24))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["f2_prompt_invariance"].__setitem__("n_pairs", 12))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["per_prompt_scores3_5x180"].pop())
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["f2_prompt_invariance"].__setitem__("pc3_procrustes_r2_min", 0.0))
        assert_mut_fails(lambda o: o["models"]["arete_27b_dense_hybrid"]["sites"]["L50_last_token"]["f2_prompt_invariance"].__setitem__("pc3_procrustes_r2_max", 0.0))
        assert_mut_fails(lambda o: o["models"]["qwen3_vl_8b_pure_softmax"]["sites"]["L50_mean_prompt"]["bos_sink_diagnostic"].__setitem__("r2_pc1_inv_len", 0.99))
        assert_mut_fails(lambda o: o["models"]["qwen3_vl_8b_pure_softmax"]["sites"]["L50_mean_prompt"]["bos_sink_diagnostic"].__setitem__("para_pc1_shift_sd", 0.0))
        assert_mut_fails(lambda o: o["reference_1385"].__setitem__("source_json_sha256", "bad"))
        assert_mut_fails(lambda o: o["reference_1385"]["models"].pop("qwen35_0.8b"))
        assert_mut_fails(lambda o: o["f3_within_1389"]["L50_last_token"].pop())
        assert_mut_fails(lambda o: o["f3_within_1389"]["L50_last_token"].__setitem__(1, dict(o["f3_within_1389"]["L50_last_token"][0])))
        assert_mut_fails(lambda o: o["f3_within_1389"]["L50_last_token"][0].__setitem__("pc3_cka", 0.99))
        assert_mut_fails(lambda o: o["f3_vs_1385_models"]["L50_last_token"].pop())
        assert_mut_fails(lambda o: o["f3_vs_1385_models"]["L50_last_token"].__setitem__(1, dict(o["f3_vs_1385_models"]["L50_last_token"][0])))
        assert_mut_fails(lambda o: o["f3_vs_1385_models"]["L50_last_token"][0].__setitem__("pc3_cka", 0.99))


if __name__ == "__main__":
    unittest.main()
