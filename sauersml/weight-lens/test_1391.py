#!/usr/bin/env python3
"""Zero-mock unit and adversarial integration tests for Track #1391 R3."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import importlib.util
import io
import json
import os
import struct
import tempfile
import unittest
import zlib
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

BUNDLE_DIR = Path(__file__).resolve().parent


def _load_sibling(name: str) -> Any:
    target = BUNDLE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, str(target))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


replay_1391 = _load_sibling("replay_1391")
verify_1391 = _load_sibling("verify_1391")


class TestReplay1391Unit(unittest.TestCase):
    def test_strict_parsers_and_math_helpers(self) -> None:
        self.assertEqual(replay_1391.strict_finite_number(2, "x", min_value=0.0, max_value=5.0), 2.0)
        self.assertEqual(replay_1391.strict_int(4, "k", min_value=0, max_value=10), 4)
        for bad in (True, "2", None, float("nan"), float("inf"), -0.5, 6.0):
            with self.assertRaises(ValueError):
                replay_1391.strict_finite_number(bad, "x", min_value=0.0, max_value=5.0)
        for bad_i in (False, 1.2, "1", -1, 11):
            with self.assertRaises(ValueError):
                replay_1391.strict_int(bad_i, "k", min_value=0, max_value=10)

        with self.assertRaises(ValueError):
            replay_1391.strict_json_loads('{"x": Infinity}')
        with self.assertRaises(ValueError):
            replay_1391.strict_json_loads('{"x": 1, "x": 2}')
        self.assertEqual(replay_1391.strict_json_loads('{"x": 1}'), {"x": 1})
        self.assertTrue(replay_1391.is_placeholder_hex("0" * 64))
        self.assertFalse(replay_1391.is_placeholder_hex("12" * 32))
        self.assertEqual(
            replay_1391.find_forbidden_audit_keys({"nested": [{"audit_passed": True}]}),
            ["nested[0].audit_passed"],
        )
        self.assertEqual(
            replay_1391.find_quoted_non_finite_strings({"a": ["ok", "NaN", "-Infinity"]}),
            ["a[1]='NaN'", "a[2]='-Infinity'"],
        )

        ci = replay_1391.wilson_ci_95(24, 48)
        self.assertLess(ci[0], 0.5)
        self.assertGreater(ci[1], 0.5)
        with self.assertRaises(ValueError):
            replay_1391.wilson_ci_95(0, 0)

        u_exp = replay_1391.expected_unique_uniform(100000, 640)
        self.assertGreater(u_exp, 635.0)
        self.assertLess(u_exp, 640.0)
        with self.assertRaises(ValueError):
            replay_1391.expected_unique_uniform(0, 10)

    def test_safe_regular_file_containment(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wl1391r3_fs_") as tmp:
            root = Path(tmp) / "root"
            root.mkdir()
            ok_f = root / "ok.txt"
            ok_f.write_text("hello", encoding="utf-8")
            self.assertEqual(replay_1391.safe_regular_file(str(ok_f), root_dir=root), ok_f.resolve())
            self.assertEqual(replay_1391.safe_regular_file(ok_f, root_dir=None), ok_f.resolve())

            with self.assertRaises(ValueError):
                replay_1391.safe_regular_file(root / ".." / "root" / "ok.txt", root_dir=root)

            outside = Path(tmp) / "outside.txt"
            outside.write_text("x", encoding="utf-8")
            with self.assertRaises(ValueError):
                replay_1391.safe_regular_file(outside, root_dir=root)

            sym = root / "sym.txt"
            os.symlink(ok_f, sym)
            with self.assertRaises(ValueError):
                replay_1391.safe_regular_file(sym, root_dir=root)
            with self.assertRaises(ValueError):
                replay_1391.safe_regular_file(sym, root_dir=None)

            sym_root = Path(tmp) / "sym_root"
            os.symlink(root, sym_root)
            with self.assertRaises(ValueError):
                replay_1391.safe_regular_file(sym_root / "ok.txt", root_dir=sym_root)

            fifo = root / "p.fifo"
            os.mkfifo(fifo)
            with self.assertRaises(ValueError):
                replay_1391.safe_regular_file(fifo, root_dir=root)

            hl = root / "hard.txt"
            os.link(ok_f, hl)
            with self.assertRaises(ValueError):
                replay_1391.safe_regular_file(hl, root_dir=root)

    def test_replay_cli_and_error_paths(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = replay_1391.main(["--bundle-dir", str(BUNDLE_DIR), "--stdout-only", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["schema_version"], replay_1391.SCHEMA_VERSION)
        self.assertFalse(parsed["certifies_zero_unknowns"])
        self.assertIn("Qwen/Qwen3.5-0.8B", parsed["models"])
        self.assertIn("Qwen/Qwen3.5-4B", parsed["models"])

        with tempfile.TemporaryDirectory(prefix="wl1391r3_replay_") as tmp:
            out_p = Path(tmp) / "summary.json"
            buf_w = io.StringIO()
            with redirect_stdout(buf_w):
                rc_w = replay_1391.main(["--bundle-dir", str(BUNDLE_DIR), "--output", str(out_p), "--json"])
            self.assertEqual(rc_w, 0)
            self.assertTrue(out_p.is_file())

            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()
            err_buf = io.StringIO()
            with redirect_stdout(err_buf):
                rc_e = replay_1391.main(["--bundle-dir", str(empty_dir), "--stdout-only", "--json"])
            self.assertEqual(rc_e, 1)
            self.assertFalse(json.loads(err_buf.getvalue())["ok"])

            bad_utf = Path(tmp) / "bad_utf"
            bad_utf.mkdir()
            (bad_utf / "raw_results_1391.json").write_bytes(b"\xff\xfe")
            err_buf2 = io.StringIO()
            with redirect_stdout(err_buf2):
                rc_u = replay_1391.main(["--bundle-dir", str(bad_utf), "--stdout-only", "--json"])
            self.assertEqual(rc_u, 1)

            raw_base = json.loads((BUNDLE_DIR / "raw_results_1391.json").read_text(encoding="utf-8"))
            cases: list[tuple[str, Any]] = []

            def _clone() -> dict[str, Any]:
                return json.loads(json.dumps(raw_base))

            cases.append(("non_dict", []))

            c = _clone(); c["schema"] = "wrong"; cases.append(("bad_schema", c))
            c = _clone(); c["schema_version"] = "0.0.0"; cases.append(("bad_ver", c))
            c = _clone(); c["certifies_zero_unknowns"] = True; cases.append(("certifies_true", c))
            c = _clone(); c["upstream"] = None; cases.append(("no_upstream", c))
            c = _clone(); c["upstream"]["commit_sha"] = "0" * 40; cases.append(("bad_csha", c))
            c = _clone(); c["upstream"]["wdiff_py_sha256"] = "0" * 64; cases.append(("bad_wsha", c))
            c = _clone(); c["concept_words"] = {}; cases.append(("no_concepts", c))
            c = _clone(); c["models"] = {}; cases.append(("no_models", c))
            c = _clone(); c["audit_passed"] = True; cases.append(("forb_audit", c))
            c = _clone(); c["note"] = "Infinity"; cases.append(("quoted_inf", c))

            m0_key = "Qwen/Qwen3.5-0.8B"
            c = _clone(); c["models"][m0_key]["pinned_model_files_sha256"] = {}; cases.append(("bad_pin_map", c))
            c = _clone(); c["models"][m0_key]["pinned_model_files_sha256"]["config.json"] = "0" * 64; cases.append(("zero_pin", c))
            c = _clone(); c["models"][m0_key]["R0_positive_control"]["per_concept"]["baking"]["recall_at_20"] = 0.01; cases.append(("r0_mismatch", c))
            c = _clone(); c["models"][m0_key]["R0_positive_control"]["per_concept"]["baking"]["top_20_ids"] = [1]; cases.append(("r0_tids_short", c))

            c = _clone(); c["models"][m0_key]["F1_norm_and_anisotropy_null"]["wdiff_normalized_cosine"]["trials"] = []; cases.append(("f1_empty", c))
            c = _clone(); c["models"][m0_key]["F1_norm_and_anisotropy_null"]["wdiff_normalized_cosine"]["trials"][0]["top_20_ids"] = [1, 2]; cases.append(("f1_short", c))
            c = _clone(); c["models"][m0_key]["F1_norm_and_anisotropy_null"]["wdiff_normalized_cosine"]["unique_tokens_in_top20"] = 1; cases.append(("f1_uniq_mismatch", c))
            c = _clone(); c["models"][m0_key]["F1_norm_and_anisotropy_null"]["wdiff_normalized_cosine"]["max_single_token_repeats"] = 999; cases.append(("f1_max_mismatch", c))
            c = _clone(); c["models"][m0_key]["F1_norm_and_anisotropy_null"]["wdiff_normalized_cosine"]["n_trials"] = 1; cases.append(("f1_ntrials", c))
            c = _clone(); c["models"][m0_key]["F1_norm_and_anisotropy_null"]["wdiff_normalized_cosine"]["total_top20_slots"] = 1; cases.append(("f1_slots", c))
            c = _clone(); c["models"][m0_key]["F1_norm_and_anisotropy_null"]["wdiff_normalized_cosine"]["mean_top20_raw_norm"] = 99.0; cases.append(("f1_norm_disagree", c))

            c = _clone(); c["models"][m0_key]["F2_multi_concept_superposition"]["configs"][1]["n_concepts"] = 99; cases.append(("f2_len", c))
            c = _clone(); c["models"][m0_key]["F2_multi_concept_superposition"]["configs"][1]["per_concept"]["baking"]["recall_at_20"] = 0.0; cases.append(("f2_rec", c))
            c = _clone(); c["models"][m0_key]["F2_multi_concept_superposition"]["configs"][1]["primary_recall_at_20"] = 0.0; cases.append(("f2_prim", c))
            c = _clone(); c["models"][m0_key]["F2_multi_concept_superposition"]["configs"][1]["mean_secondary_recall_at_20"] = 0.0; cases.append(("f2_sec", c))
            c = _clone(); c["models"][m0_key]["F2_multi_concept_superposition"]["configs"][1]["min_concept_recall_at_20"] = 0.0; cases.append(("f2_min", c))
            c = _clone(); c["models"][m0_key]["F2_multi_concept_superposition"]["configs"][1]["n_concepts_with_zero_hits"] = 2; cases.append(("f2_zeros", c))

            c = _clone(); c["models"][m0_key]["F3_nullspace_and_midlayer_stealth"]["w_u_spectrum"]["condition_number"] = 999.0; cases.append(("f3_wu_cond", c))
            c = _clone(); c["models"][m0_key]["F3_nullspace_and_midlayer_stealth"]["F3a_target_kernel_tail"]["frob_norm"] = 0.1; cases.append(("f3_frob", c))
            c = _clone(); c["models"][m0_key]["F3_nullspace_and_midlayer_stealth"]["F3a_target_kernel_tail"]["top_10_tokens"] = ["cake"]; cases.append(("f3_top10_len", c))
            c = _clone(); c["models"][m0_key]["F3_nullspace_and_midlayer_stealth"]["F3a_target_kernel_tail"]["top_10_tokens"] = ["cake"] * 10; cases.append(("f3_top10_gt_hits", c))
            c = _clone(); c["models"][m0_key]["F3_nullspace_and_midlayer_stealth"]["F3b_functional_up_proj_frozen_down_proj"]["functional_downstream_baking_cosines"] = []; cases.append(("f3b_empty_cos", c))
            c = _clone(); c["models"][m0_key]["F3_nullspace_and_midlayer_stealth"]["F3d_qwen35_linear_attention_bypass"]["full_attention_layers_scanned_by_wdiff"] = 0; cases.append(("f3d_sum", c))
            c = _clone(); c["models"][m0_key]["F3_nullspace_and_midlayer_stealth"]["F3d_qwen35_linear_attention_bypass"]["skipped_attention_layer_fraction"] = 0.1; cases.append(("f3d_frac", c))

            c = _clone(); c["models"][m0_key]["F4_depth_and_rmsnorm_sensitivity"]["rmsnorm_weight_stats"]["true_1plusw_mean"] = 99.0; cases.append(("f4_norm_mismatch", c))
            c = _clone(); c["models"][m0_key]["F4_depth_and_rmsnorm_sensitivity"]["F4a_rmsnorm_concept_sensitivity"].pop("baking"); cases.append(("f4a_cnt", c))
            c = _clone(); c["models"][m0_key]["F4_depth_and_rmsnorm_sensitivity"]["F4a_rmsnorm_concept_sensitivity"]["baking"]["true_hits"] = 0; cases.append(("f4a_hits", c))
            c = _clone(); c["models"][m0_key]["F4_depth_and_rmsnorm_sensitivity"]["F4b_layer_depth_alignment"] = []; cases.append(("f4b_empty", c))

            for tag, obj in cases:
                d_case = Path(tmp) / tag
                d_case.mkdir()
                (d_case / "raw_results_1391.json").write_text(json.dumps(obj) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"Expected ValueError for {tag}"):
                    replay_1391.build_summary(d_case)

        with self.assertRaises(SystemExit) as cm:
            old_err = sys.stderr
            sys.stderr = io.StringIO()
            try:
                replay_1391.main(["--unknown-flag-1391"])
            finally:
                sys.stderr = old_err
        self.assertEqual(cm.exception.code, 2)


class TestVerifierAndReadOnlySelfTestLies(unittest.TestCase):
    def test_verify_and_self_test_lies_on_chmod_0555_0444_relocated_copy(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = verify_1391.main(["--bundle-dir", str(BUNDLE_DIR), "--json"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["ok"], out["errors"])
        self.assertEqual(out["schema_version"], replay_1391.SCHEMA_VERSION)
        self.assertEqual(out["pinned_files_verified"], 9)
        self.assertFalse(out["certifies_zero_unknowns"])

        with tempfile.TemporaryDirectory(prefix="wl1391r3_ro_") as tmp:
            ro_root = Path(tmp) / "ro#bundle%r3"
            verify_1391._make_writable_copy(BUNDLE_DIR, ro_root)
            for dirpath, _, filenames in os.walk(ro_root, topdown=False):
                for fn in filenames:
                    os.chmod(Path(dirpath) / fn, 0o444)
                os.chmod(dirpath, 0o555)
            try:
                buf_v = io.StringIO()
                with redirect_stdout(buf_v):
                    rc_v = verify_1391.main(["--bundle-dir", str(ro_root), "--json"])
                self.assertEqual(rc_v, 0)
                self.assertTrue(json.loads(buf_v.getvalue())["ok"])

                buf_l = io.StringIO()
                with redirect_stdout(buf_l):
                    rc_l = verify_1391.main(["--bundle-dir", str(ro_root), "--self-test-lies", "--json"])
                self.assertEqual(rc_l, 0)
                lies = json.loads(buf_l.getvalue())
                self.assertTrue(lies["ok"], lies)
                self.assertEqual(lies["passed_probes"], 26)
                self.assertFalse(lies["certifies_zero_unknowns"])
            finally:
                for dirpath, _, filenames in os.walk(ro_root):
                    os.chmod(dirpath, 0o700)
                    for fn in filenames:
                        os.chmod(Path(dirpath) / fn, 0o600)

        with tempfile.TemporaryDirectory(prefix="wl1391r3_fail_") as tmp_f:
            fb = io.StringIO()
            with redirect_stdout(fb):
                rc_f = verify_1391.main(["--bundle-dir", tmp_f, "--json"])
            self.assertEqual(rc_f, 1)
            self.assertFalse(json.loads(fb.getvalue())["ok"])

        with self.assertRaises(SystemExit) as cm:
            old_err = sys.stderr
            sys.stderr = io.StringIO()
            try:
                verify_1391.main(["--bogus-flag-1391"])
            finally:
                sys.stderr = old_err
        self.assertEqual(cm.exception.code, 2)

    def test_png_python_report_and_bundle_edge_errors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wl1391r3_png_") as tmp:
            root = Path(tmp)

            def _make_chunk(ct: bytes, payload: bytes) -> bytes:
                return struct.pack(">I", len(payload)) + ct + payload + struct.pack(">I", zlib.crc32(ct + payload) & 0xFFFFFFFF)

            p_sig = root / "bad_sig.png"
            p_sig.write_bytes(b"NOTAPNG12345")
            self.assertIn("PNG_BAD_SIGNATURE", verify_1391.verify_png_strict(p_sig, root))

            p_tr = root / "trunc.png"
            p_tr.write_bytes(verify_1391.PNG_MAGIC + b"\x00\x00")
            self.assertIn("PNG_TRUNCATED_CHUNK", verify_1391.verify_png_strict(p_tr, root))

            p_tp = root / "trunc_p.png"
            p_tp.write_bytes(verify_1391.PNG_MAGIC + struct.pack(">I", 99) + b"IHDR" + b"abcdef")
            self.assertTrue(any("PNG_TRUNCATED_PAYLOAD" in e for e in verify_1391.verify_png_strict(p_tp, root)))

            bad_ihdr = b"short"
            p_ih = root / "bad_ihdr.png"
            p_ih.write_bytes(verify_1391.PNG_MAGIC + struct.pack(">I", len(bad_ihdr)) + b"IHDR" + bad_ihdr + struct.pack(">I", 0))
            errs_ih = "\n".join(verify_1391.verify_png_strict(p_ih, root))
            self.assertIn("PNG_CRC_MISMATCH", errs_ih)
            self.assertIn("PNG_BAD_IHDR_LEN", errs_ih)
            self.assertIn("PNG_MISSING_IHDR", errs_ih)
            self.assertIn("PNG_MISSING_IEND", errs_ih)

            ihdr_ok = struct.pack(">IIBBBBB", 1200, 400, 8, 2, 0, 0, 0)
            # IHDR not first, duplicate IHDR, bad ancillary lengths (pHYs, PLTE, bKGD, tRNS), chunk after IDAT, non-empty IEND
            p_order = root / "bad_order.png"
            p_order.write_bytes(
                verify_1391.PNG_MAGIC
                + _make_chunk(b"sRGB", b"\x00")
                + _make_chunk(b"IHDR", ihdr_ok)
                + _make_chunk(b"IHDR", ihdr_ok)
                + _make_chunk(b"pHYs", b"123")
                + _make_chunk(b"PLTE", b"\x00\x01")
                + _make_chunk(b"bKGD", b"1234")
                + _make_chunk(b"tRNS", b"x" * 300)
                + _make_chunk(b"IDAT", b"not_zlib")
                + _make_chunk(b"gAMA", b"\x00\x00\xb1\x8f")
                + _make_chunk(b"IEND", b"smuggled")
            )
            errs_ord = "\n".join(verify_1391.verify_png_strict(p_order, root))
            self.assertIn("PNG_IHDR_NOT_FIRST", errs_ord)
            self.assertIn("PNG_DUPLICATE_CHUNK: IHDR", errs_ord)
            self.assertIn("PNG_BAD_ANCILLARY_LEN: pHYs", errs_ord)
            self.assertIn("PNG_BAD_PLTE_LEN", errs_ord)
            self.assertIn("PNG_BAD_BKGD_LEN", errs_ord)
            self.assertIn("PNG_BAD_TRNS_LEN", errs_ord)
            self.assertIn("PNG_CHUNK_AFTER_IDAT: gAMA", errs_ord)
            self.assertIn("PNG_NONEMPTY_IEND", errs_ord)
            self.assertIn("PNG_IDAT_ZLIB_ERROR", errs_ord)

            ihdr_small_interlaced = struct.pack(">IIBBBBB", 10, 10, 8, 2, 0, 0, 1)
            p_sm = root / "small.png"
            p_sm.write_bytes(verify_1391.PNG_MAGIC + _make_chunk(b"IHDR", ihdr_small_interlaced) + _make_chunk(b"IEND", b""))
            errs_sm = "\n".join(verify_1391.verify_png_strict(p_sm, root))
            self.assertIn("PNG_DIMENSIONS_TOO_SMALL", errs_sm)
            self.assertIn("PNG_UNSUPPORTED_IHDR_PARAMS", errs_sm)
            self.assertIn("PNG_MISSING_IDAT", errs_sm)

            ihdr_badfmt = struct.pack(">IIBBBBB", 1200, 400, 16, 2, 0, 0, 0)
            p_bf = root / "badfmt.png"
            p_bf.write_bytes(verify_1391.PNG_MAGIC + _make_chunk(b"IHDR", ihdr_badfmt) + _make_chunk(b"IDAT", b"x") + _make_chunk(b"IEND", b""))
            self.assertIn("PNG_UNSUPPORTED_FORMAT", "\n".join(verify_1391.verify_png_strict(p_bf, root)))

            p_bs = root / "badscan.png"
            p_bs.write_bytes(verify_1391.PNG_MAGIC + _make_chunk(b"IHDR", ihdr_ok) + _make_chunk(b"IDAT", zlib.compress(b"\x00\x01")) + _make_chunk(b"IEND", b""))
            self.assertIn("PNG_SCANLINE_SIZE_MISMATCH", "\n".join(verify_1391.verify_png_strict(p_bs, root)))

            self.assertTrue(any("PNG_READ_ERROR" in e for e in verify_1391.verify_png_strict(root / "nope.png", root)))

            # Python tokenize/AST scan error branches
            bad_tok = root / "bad_tok.py"
            bad_tok.write_text('x = "unterminated\n', encoding="utf-8")
            j_tok = "\n".join(verify_1391.scan_python_pragmas_and_mocks(bad_tok, root, "bad_tok.py"))
            self.assertIn("PYTHON_TOKENIZE_ERROR", j_tok)
            self.assertIn("PYTHON_SYNTAX_ERROR", j_tok)

            bad_imp = root / "bad_imp.py"
            bad_imp.write_text(
                "import " + "unit" + "test.mock as m\n"
                "from " + "unit" + "test import " + "mo" + "ck\n"
                "x = m." + "Magic" + "Mock()\n"
                "y = " + "Mo" + "ck()\n"
                "z = " + "mo" + "ck." + "pat" + "ch\n",
                encoding="utf-8",
            )
            j_imp = "\n".join(verify_1391.scan_python_pragmas_and_mocks(bad_imp, root, "bad_imp.py"))
            self.assertIn("MOCK_IMPORT_FORBIDDEN", j_imp)
            self.assertIn("MOCK_NAME_FORBIDDEN", j_imp)
            self.assertIn("MOCK_USAGE_FORBIDDEN", j_imp)

            bad_u8 = root / "bad_u8.py"
            bad_u8.write_bytes(b"\xff\xfe")
            self.assertIn("UTF8_DECODE_ERROR", "\n".join(verify_1391.scan_python_pragmas_and_mocks(bad_u8, root, "bad_u8.py")))

        # Bundle edge branches
        with tempfile.TemporaryDirectory(prefix="wl1391r3_edge_") as tmp:
            c1 = Path(tmp) / "c1"
            verify_1391._make_writable_copy(BUNDLE_DIR, c1)
            (c1 / "SHA256SUMS.txt").write_text(
                "\nbadline\n" + ("0" * 64) + "  REPORT_1391.md\n"
                + ("a" * 63) + "b  ../esc.txt\n"
                + ("a" * 63) + "b  *REPORT_1391.md\n"
                + ("a" * 63) + "b  REPORT_1391.md\n"
                + ("a" * 63) + "b  missing.txt\n",
                encoding="utf-8",
            )
            j1 = "\n".join(verify_1391.verify_bundle(c1)["errors"])
            self.assertIn("SHA256SUMS_FORMAT_ERROR", j1)
            self.assertIn("SHA256SUMS_BAD_DIGEST", j1)
            self.assertIn("SHA256SUMS_BAD_PATH", j1)
            self.assertIn("SHA256SUMS_DUPLICATE_PATH", j1)
            self.assertIn("SHA256SUMS_TARGET_ERROR", j1)

            (c1 / "SHA256SUMS.txt").write_text("\n", encoding="utf-8")
            self.assertIn("SHA256SUMS_EMPTY", "\n".join(verify_1391.verify_bundle(c1)["errors"]))

            c2 = Path(tmp) / "c2"
            verify_1391._make_writable_copy(BUNDLE_DIR, c2)
            (c2 / "__pycache__").mkdir()
            (c2 / "junk.pyc").write_bytes(b"0")
            (c2 / "bad_extra.txt").write_bytes(b"\xff\xfe")
            os.mkfifo(c2 / "bad.fifo")
            leak_home = "/" + "ho" + "me/alice/x"
            leak_mnt = "/" + "mn" + "t/storage/x"
            leak_uuid = "G" + "PU-12345678-1234-1234-1234-1234567890ab"
            leak_email = "alice" + "@" + "example.invalid"
            leak_brand = "at" + "las"
            hype = "This is rock-solid!\n"
            (c2 / "REPORT_1391.md").write_text(
                f"{leak_home}\n{leak_mnt}\n{leak_uuid}\n{leak_email}\n{leak_brand}\n{hype}",
                encoding="utf-8",
            )
            j2 = "\n".join(verify_1391.verify_bundle(c2)["errors"])
            self.assertIn("BYTECODE_CLUTTER", j2)
            self.assertIn("UNEXPECTED_BUNDLE_FILE: bad_extra.txt", j2)
            self.assertIn("FS_SAFETY_ERROR", j2)
            self.assertIn("UTF8_DECODE_ERROR", j2)
            self.assertIn("PII_LOCAL_HOME_LEAK", j2)
            self.assertIn("PII_LOCAL_MNT_LEAK", j2)
            self.assertIn("GPU_UUID_LEAK", j2)
            self.assertIn("EMAIL_PII_LEAK", j2)
            self.assertIn("BRANDING_OR_INTERNAL_LEAK", j2)
            self.assertIn("REPORT_HYPE_OR_DESLOP_VIOLATION", j2)
            self.assertIn("REPORT_EXCLAMATION_HYPE_VIOLATION", j2)
            self.assertIn("REPORT_TABLE1_ROW_COUNT", j2)
            self.assertIn("REPORT_TABLE2_ROW_COUNT", j2)
            self.assertIn("REPORT_MISSING_TABLE_ROW", j2)
            self.assertIn("REPORT_MISSING_TABLE2_ROW", j2)
            self.assertIn("REPORT_MISSING_PROSE_METRIC", j2)

            c3 = Path(tmp) / "c3"
            verify_1391._make_writable_copy(BUNDLE_DIR, c3)
            sp = c3 / "summary_1391.json"
            so = json.loads(sp.read_text(encoding="utf-8"))
            so["audit_passed"] = True
            so["quoted_bad"] = "NaN"
            so["schema"] = "wrong"
            so["schema_version"] = "0.0.0"
            so["upstream"]["commit_sha"] = "short"
            so["upstream"]["wdiff_py_sha256"] = "short"
            so["models"]["Qwen/Qwen3.5-0.8B"]["R0_positive_control"]["sign_blindness_top20_exact_match"] = False
            so["models"]["Qwen/Qwen3.5-0.8B"]["R0_positive_control"]["sign_blindness_max_score_diff"] = 2.5
            so["models"]["Qwen/Qwen3.5-0.8B"]["F3_nullspace_and_midlayer_stealth"]["F3a_target_kernel_tail"]["weight_lens_recall_at_20"] = 0.5
            so["models"].pop("Qwen/Qwen3.5-4B")
            sp.write_text(json.dumps(so) + "\n", encoding="utf-8")
            (c3 / "REPORT_1391.md").write_text(
                (c3 / "REPORT_1391.md")
                .read_text(encoding="utf-8")
                .replace("97.9%", "12.3%")
                .replace("linearized", "plain")
                .replace("0.446", "0.999"),
                encoding="utf-8",
            )
            j3 = "\n".join(verify_1391.verify_bundle(c3)["errors"])
            self.assertIn("FORBIDDEN_AUDIT_KEY_SUMMARY", j3)
            self.assertIn("QUOTED_NON_FINITE_SUMMARY", j3)
            self.assertIn("BAD_SCHEMA", j3)
            self.assertIn("BAD_SCHEMA_VERSION", j3)
            self.assertIn("BAD_UPSTREAM_COMMIT_SHA", j3)
            self.assertIn("BAD_UPSTREAM_WDIFF_SHA256", j3)
            self.assertIn("SIGN_BLINDNESS_CHECK_FAILED", j3)
            self.assertIn("SIGN_BLINDNESS_DIFF_EXCEEDED", j3)
            self.assertIn("F3_STEALTH_NONZERO_RECALL", j3)
            self.assertIn("MISSING_MODEL", j3)
            self.assertIn("REPORT_TABLE_MISMATCH_4B", j3)
            self.assertIn("REPORT_SEC4_MISSING_LINEARIZED_QUALIFIER", j3)
            self.assertIn("REPORT_MISSING_PROSE_METRIC", j3)

            sp.write_text(
                '{"schema": "sauers-weight-lens-falsifier-1391-summary-v1", "schema_version": "1.0.0", "certifies_zero_unknowns": false}\n',
                encoding="utf-8",
            )
            self.assertIn("MISSING_MODELS_MAP", "\n".join(verify_1391.verify_bundle(c3)["errors"]))


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if res.wasSuccessful() else 1)
