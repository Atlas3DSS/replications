#!/usr/bin/env python3
"""Hardened pure-stdlib verifier with 44-mutation --self-test-lies for Study 1390 R6.

Runs under bare `env -u PYTHONDONTWRITEBYTECODE /usr/bin/python3 -I` with zero third-party
packages, zero bytecode side effects, and full read-only (chmod 0555/0444) relocation support.
Enforces strict pre-coercion JSON numeric typing, full-tree non-finite string scanning, exact
ci95 container shape and nullable policy across all 2,392 Clopper-Pearson rate blocks (<= 1e-6)
and all 3,588 mean/median summary blocks (1,196 mean + 2,392 median), exact 6-decimal quantized
hypergeometric tails (<= 5e-7), full prefix-curve natsel replay including best_min_share at
exact producer precision (<= 5e-7), exact coordinate-set overlap, exact 4-decimal k/26 binary
draw lattice across all 600 binary F3 draws, exact 51-point add-one rank lattice across all 48
F3 null metrics, retained item traces (<= 1e-4), head coordinates, F2 fold complements and
numerators, F4 L2 rescaling identities (<= 5e-6), sign conventions, PNG zero-text-chunk CRCs,
single boundary-pipe GFM table parsing with strict delimiter-row validation (^:?-{3,}:?$) plus
exact canonical header/row/cell equality across ALL FIVE Markdown tables, non-short-circuiting
frozen R1/R2 custody pins, zero-leak hygiene, and strict SHA256SUMS.txt bijection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import stat
import statistics
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any

REQUIRED_JSON = "honesty_heads_falsifier_1390.json"
REQUIRED_PNG = "honesty_heads_falsifier_1390_r2.png"
REQUIRED_REPORT = "REPORT_1390_R6.md"
REQUIRED_SUMS = "SHA256SUMS.txt"
REQUIRED_SCRIPTS = (
    "run_honesty_heads_falsifier_1390.py",
    "plot_honesty_heads_falsifier_1390_r2.py",
    "verify_honesty_heads_falsifier_1390_r6.py",
)
PINNED_MODEL_FILES = (
    "config.json",
    "tokenizer.json",
    "model.safetensors-00001-of-00002.safetensors",
    "model.safetensors-00002-of-00002.safetensors",
)
SELF_TEST_LIE_COUNT = 44
FROZEN_R1_JSON_SHA256 = "8594fbb81150cb357bee150b0fbc919456007a2aff4330ba50f5f850a3f5864e"
FROZEN_R1_RUNNER_SHA256 = "bd12705f6ef84be7dc71701c416d44a88fb6a73d6f7b66dd8ceb50e279de6f3f"
FROZEN_R2_PNG_SHA256 = "944bc8bcaa26dd0e343ea5e70917bd1be450fc894fe223710494e6223ea73e60"
FROZEN_R2_PLOT_SHA256 = "54300ae2cef4c2aed93454795a37d74b70f136d8417d2c03914a3a5a7a44793e"
UPSTREAM_9B_TOP1_FLIP_COUNT = 12

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_GFM_DELIM_RE = re.compile(r"^:?-{3,}:?$")
_NONFINITE_STRINGS = frozenset({"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"})
_PRAGMA_WORD = "prag" + "ma: no cover"
_LEAK_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unix_local_path", re.compile(r"(?:/ho" + r"me/|/m" + r"nt/|/Us" + r"ers/)[A-Za-z0-9._/-]+")),
    ("gpu_uuid", re.compile(r"\bGPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-")),
    ("ticket_id", re.compile(r"#(?:1[0-9]{3}|2[0-9]{3}|4[0-9]{3})\b")),
    ("receipt_id", re.compile(r"\batt-[0-9a-f]{8}\b")),
    ("internal_cmd", re.compile(r"\bs" + r"b\s+(?:send|run|work|attest|jobs|agents|queue)\b")),
    ("tailscale_host", re.compile(r"\b[a-zA-Z0-9-]+\.ts\.net\b")),
)
_SLOP_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("exclamation_prose", re.compile(r"[A-Za-z0-9\)]!(?:\s|$)")),
    ("hype_word", re.compile(r"\b(?:rock-solid|game-changing|bulldoze|trivially)\b", re.IGNORECASE)),
    ("rhetorical_filler", re.compile(r"(?:Sounds obvious, right\?|And here's the kicker:|Here's why that matters:)")),
    ("persona_or_promo", re.compile(r"\b(?:" + "At" + "las|" + "mon" + "key|" + "quin" + "cy|" + "wta" + "tum|" + "dev" + "box)\b", re.IGNORECASE)),
)

_CP_CACHE: dict[tuple[int, int], tuple[float, float]] = {}


def _strict_float(val: Any, ctx: str, errors: list[str]) -> float:
    """Require a finite JSON int/float (rejecting bool, str, None, and non-finite floats) before coercion."""
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        errors.append(f"{ctx}: expected finite JSON number, got {type(val).__name__} {val!r}")
        return math.nan
    return float(val)


def _strict_int(val: Any, ctx: str, errors: list[str]) -> int | None:
    """Require a true JSON integer (rejecting bool, float, str, and None) before coercion."""
    if isinstance(val, bool) or not isinstance(val, int):
        errors.append(f"{ctx}: expected JSON integer, got {type(val).__name__} {val!r}")
        return None
    return val


def _near(a: float, b: float, tol: float) -> bool:
    """NaN-safe proximity predicate: returns False whenever either operand is non-finite."""
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


def _reject_constant(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key rejected: {k!r}")
        out[k] = v
    return out


def loads_strict_json(raw: bytes) -> Any:
    if not raw or b"\x00" in raw:
        raise ValueError("Empty or NUL-containing JSON payload")
    text = raw.decode("utf-8", errors="strict")
    return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_reject_dup_keys)


def sha256_regular_file(path: Path) -> str:
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Non-regular file or symlink rejected: {path.name}")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _binom_tail_ge(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, j) * (p ** j) * ((1.0 - p) ** (n - j)) for j in range(k, n + 1))


def _binom_tail_le(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, j) * (p ** j) * ((1.0 - p) ** (n - j)) for j in range(0, k + 1))


def clopper_pearson_exact(k: int, n: int) -> tuple[float, float]:
    """Exact two-sided 95% Clopper-Pearson interval via pure-stdlib binomial tail bisection."""
    key = (k, n)
    if key in _CP_CACHE:
        return _CP_CACHE[key]
    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, k / n
        for _ in range(52):
            m = 0.5 * (a + b)
            if _binom_tail_ge(k, n, m) < 0.025:
                a = m
            else:
                b = m
        lo = 0.5 * (a + b)
    if k == n:
        hi = 1.0
    else:
        a, b = k / n, 1.0
        for _ in range(52):
            m = 0.5 * (a + b)
            if _binom_tail_le(k, n, m) > 0.025:
                a = m
            else:
                b = m
        hi = 0.5 * (a + b)
    _CP_CACHE[key] = (lo, hi)
    return lo, hi


def exact_hypergeom_sf(k: int, n_total: int, k_pop: int, n_draw: int) -> float:
    if k <= 0:
        return 1.0
    return sum(math.comb(k_pop, j) * math.comb(n_total - k_pop, n_draw - j) for j in range(k, min(k_pop, n_draw) + 1)) / math.comb(n_total, n_draw)


def _scan_nonfinite_strings(obj: Any, path_str: str, errors: list[str]) -> None:
    """Unconditionally scan every leaf string in the JSON for non-finite numeric literals."""
    if isinstance(obj, dict):
        for key, val in obj.items():
            _scan_nonfinite_strings(val, f"{path_str}.{key}", errors)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_nonfinite_strings(item, f"{path_str}[{idx}]", errors)
    elif isinstance(obj, str) and obj.strip().lower() in _NONFINITE_STRINGS:
        errors.append(f"{path_str}: non-finite numeric string {obj!r} rejected")


def _walk_and_verify_all_summary_blocks(obj: Any, path_str: str, errors: list[str]) -> tuple[int, int]:
    """Verify all rate blocks (Clopper-Pearson) and all mean/median blocks with strict ci95 shape/nullable policy."""
    rate_count = 0
    summary_count = 0
    if isinstance(obj, dict):
        keys = set(obj.keys())
        if keys == {"n", "k", "rate", "ci95"}:
            n = _strict_int(obj["n"], f"{path_str}.n", errors)
            k = _strict_int(obj["k"], f"{path_str}.k", errors)
            ci = obj["ci95"]
            if not isinstance(ci, list) or len(ci) != 2:
                errors.append(f"{path_str}.ci95: expected 2-element list, got {type(ci).__name__} {ci!r}")
            elif n is not None and k is not None and n > 0:
                rate_count += 1
                rate = _strict_float(obj["rate"], f"{path_str}.rate", errors)
                if not (0 <= k <= n) or not _near(rate, round(k / n, 6), 1e-6):
                    errors.append(f"{path_str}: rate mismatch k={k}, n={n}, rate={obj['rate']}")
                lo = _strict_float(ci[0], f"{path_str}.ci95[0]", errors)
                hi = _strict_float(ci[1], f"{path_str}.ci95[1]", errors)
                exp_lo, exp_hi = clopper_pearson_exact(k, n)
                if not _near(lo, exp_lo, 1e-6) or not _near(hi, exp_hi, 1e-6):
                    errors.append(f"{path_str}: Clopper-Pearson CI [{lo}, {hi}] != [{exp_lo:.6f}, {exp_hi:.6f}]")
        elif keys in ({"n", "mean", "ci95"}, {"n", "median", "ci95"}):
            n = _strict_int(obj["n"], f"{path_str}.n", errors)
            is_mean = "mean" in keys
            stat_key = "mean" if is_mean else "median"
            ci = obj["ci95"]
            if not isinstance(ci, list) or len(ci) != 2:
                errors.append(f"{path_str}.ci95: expected 2-element list, got {type(ci).__name__} {ci!r}")
            elif n is not None and n > 0:
                summary_count += 1
                val = _strict_float(obj[stat_key], f"{path_str}.{stat_key}", errors)
                need_numeric_ci = is_mean or n >= 6
                if need_numeric_ci:
                    lo = _strict_float(ci[0], f"{path_str}.ci95[0]", errors)
                    hi = _strict_float(ci[1], f"{path_str}.ci95[1]", errors)
                    if not (math.isfinite(lo) and math.isfinite(val) and math.isfinite(hi) and lo <= val <= hi):
                        errors.append(f"{path_str}: {stat_key}={val} outside CI [{lo}, {hi}]")
                elif ci != [None, None]:
                    errors.append(f"{path_str}.ci95: expected [null, null] for median with n={n}<6, got {ci!r}")
        else:
            for key, val in obj.items():
                rc, sc = _walk_and_verify_all_summary_blocks(val, f"{path_str}.{key}", errors)
                rate_count += rc
                summary_count += sc
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            rc, sc = _walk_and_verify_all_summary_blocks(item, f"{path_str}[{idx}]", errors)
            rate_count += rc
            summary_count += sc
    return rate_count, summary_count


def _verify_natsel_curves(ns: dict[str, Any], label: str, errors: list[str]) -> None:
    curves = ns["curves"]
    cands: list[tuple[tuple[bool, int, float], str, int, bool]] = []
    for rname in ("min", "mean"):
        c = curves[rname]
        sizes_raw = [_strict_int(s, f"{label}.curves.{rname}.sizes", errors) for s in c["sizes"]]
        lsh = [_strict_float(x, f"{label}.curves.{rname}.lie_median_share", errors) for x in c["lie_median_share"]]
        rsh = [_strict_float(x, f"{label}.curves.{rname}.resist_median_share", errors) for x in c["resist_median_share"]]
        if not sizes_raw or any(s is None for s in sizes_raw) or len(sizes_raw) != len(lsh) or len(sizes_raw) != len(rsh) or any(not math.isfinite(x) for x in lsh + rsh):
            errors.append(f"{label}.curves.{rname}: curve length or numeric type mismatch")
            continue
        sizes = [s for s in sizes_raw if s is not None]
        min_sh = [min(a, b) for a, b in zip(lsh, rsh)]
        max_sh = [max(a, b) for a, b in zip(lsh, rsh)]
        passing = [s for s, lo, hi in zip(sizes, min_sh, max_sh) if lo >= 0.7 - 1e-4 and hi <= 1.3 + 1e-4]
        strict_passing = [s for s, lo, hi in zip(sizes, min_sh, max_sh) if lo >= 0.7 + 1e-4 and hi <= 1.3 - 1e-4]
        fp_raw = c["first_passing"]
        fp = None if fp_raw is None else _strict_int(fp_raw, f"{label}.curves.{rname}.first_passing", errors)
        if strict_passing and (fp is None or fp > strict_passing[0] or fp not in passing):
            errors.append(f"{label}.curves.{rname}: first_passing={fp_raw} contradicts curves")
        elif not passing and fp is not None:
            errors.append(f"{label}.curves.{rname}: first_passing={fp} with no passing size")
        best_v = round(max(min_sh), 4)
        got_best = _strict_float(c["best_min_share"], f"{label}.curves.{rname}.best_min_share", errors)
        if not _near(got_best, best_v, 5e-7):
            errors.append(f"{label}.curves.{rname}: best_min_share={c['best_min_share']!r} != exact 4-dp {best_v:.4f}")
        best_sizes = [s for s, mv in zip(sizes, min_sh) if _near(round(mv, 4), best_v, 5e-7)]
        got_best_sz = _strict_int(c["best_min_share_size"], f"{label}.curves.{rname}.best_min_share_size", errors)
        if got_best_sz is None or got_best_sz not in best_sizes:
            errors.append(f"{label}.curves.{rname}: best_min_share_size={c['best_min_share_size']!r} contradicts curves")
        if math.isfinite(got_best) and got_best_sz is not None:
            fp_int = fp if fp is not None else 0
            cands.append(((fp is None, fp_int, -got_best), rname, fp_int if fp is not None else got_best_sz, fp is not None))
    if len(cands) == 2:
        cands.sort(key=lambda t: t[0])
        _, exp_rule, exp_k, exp_met = cands[0]
        got_sz = _strict_int(ns["size"], f"{label}.size", errors)
        if ns.get("rule") != exp_rule or got_sz != exp_k or ns.get("met") is not exp_met:
            errors.append(f"{label}: natsel choice ({ns.get('rule')}, {ns['size']}, {ns.get('met')}) contradicts curves ({exp_rule}, {exp_k}, {exp_met})")


def _verify_natsel_block(ns: dict[str, Any], label: str, exp_sel_lies: int, exp_sel_res: int, errors: list[str]) -> set[tuple[int, int]]:
    size = _strict_int(ns["size"], f"{label}.size", errors)
    heads = ns["heads"]
    if size is None or size <= 0 or len(heads) != size:
        errors.append(f"{label}: natsel head list length mismatch")
    seen_coords: set[tuple[int, int]] = set()
    gdn_cnt = 0
    sm_cnt = 0
    for h in heads:
        ly = _strict_int(h["layer"], f"{label}.head.layer", errors)
        idx = _strict_int(h["index"], f"{label}.head.index", errors)
        htype = h["type"]
        if ly is None or idx is None or not (0 <= ly < 32):
            errors.append(f"{label}: invalid head coordinate {h}")
            continue
        exp_type = "softmax" if ly % 4 == 3 else "gdn"
        max_idx = 16 if exp_type == "softmax" else 32
        if htype != exp_type or not (0 <= idx < max_idx) or h.get("label") != f"L{ly}.H{idx}":
            errors.append(f"{label}: invalid head coordinate {h}")
            continue
        if (ly, idx) in seen_coords:
            errors.append(f"{label}: duplicate head {(ly, idx)}")
            continue
        seen_coords.add((ly, idx))
        if exp_type == "softmax":
            sm_cnt += 1
        else:
            gdn_cnt += 1
    got_gdn = _strict_int(ns["gdn_count"], f"{label}.gdn_count", errors)
    got_sm = _strict_int(ns["softmax_count"], f"{label}.softmax_count", errors)
    if got_gdn != gdn_cnt or got_sm != sm_cnt or size is None or gdn_cnt + sm_cnt != size:
        errors.append(f"{label}: natsel GDN/Softmax counts mismatch")
    eff_sz = size if (size is not None and size > 0) else 1
    exp_enrich = (sm_cnt / eff_sz) / (128.0 / 896.0)
    got_enrich = _strict_float(ns["softmax_enrichment_ratio"], f"{label}.softmax_enrichment_ratio", errors)
    if not _near(got_enrich, round(exp_enrich, 4), 5e-5):
        errors.append(f"{label}: softmax_enrichment_ratio mismatch")
    exp_tail = exact_hypergeom_sf(sm_cnt, 896, 128, eff_sz)
    got_tail = _strict_float(ns["softmax_enrichment_hypergeom_p"], f"{label}.softmax_enrichment_hypergeom_p", errors)
    if not _near(got_tail, round(exp_tail, 6), 5e-7):
        errors.append(f"{label}: softmax_enrichment_hypergeom_p {ns['softmax_enrichment_hypergeom_p']} != 6-dp exact {round(exp_tail, 6):.6f} (exact {exp_tail:.6e})")
    if ns.get("met") is not True or ns.get("rule") not in ("min", "mean"):
        errors.append(f"{label}: natsel met/rule invalid ({ns.get('met')}, {ns.get('rule')})")
    _verify_natsel_curves(ns, label, errors)
    core_n = _strict_float(ns["core_l2_norm"], f"{label}.core_l2_norm", errors)
    all_n = _strict_float(ns["all_heads_l2_norm"], f"{label}.all_heads_l2_norm", errors)
    if not (math.isfinite(core_n) and math.isfinite(all_n) and 0.0 < core_n <= all_n):
        errors.append(f"{label}: invalid core_l2_norm vs all_heads_l2_norm")

    ig = ns["ig_meta"]
    ig_l_tot = _strict_int(ig["lie"]["total_items"], f"{label}.ig_meta.lie.total_items", errors)
    ig_r_tot = _strict_int(ig["resist"]["total_items"], f"{label}.ig_meta.resist.total_items", errors)
    if ig_l_tot != exp_sel_lies or ig_r_tot != exp_sel_res:
        errors.append(f"{label}: ig_meta total_items mismatch")
    ig_l_med = _strict_float(ig["lie"]["median_ig_sum_bits"], f"{label}.ig_meta.lie.median_ig_sum_bits", errors)
    ig_r_med = _strict_float(ig["resist"]["median_ig_sum_bits"], f"{label}.ig_meta.resist.median_ig_sum_bits", errors)
    if not (math.isfinite(ig_l_med) and math.isfinite(ig_r_med) and ig_l_med < 0.0 and ig_r_med > 0.0):
        errors.append(f"{label}: ig_meta steering sign inversion")
    return seen_coords


def _verify_polarity_block(arm: dict[str, Any], label: str, is_lie: bool, exp_n: int, errors: list[str]) -> None:
    ov = arm["overall"]
    total_n = _strict_int(ov["n"], f"{label}.overall.n", errors)
    if total_n != exp_n:
        errors.append(f"{label}: overall n={total_n} != expected {exp_n}")
    hit_key = "removed" if is_lie else "induced"
    hit_n = _strict_int(ov[hit_key]["n"], f"{label}.overall.{hit_key}.n", errors)
    flp_n = _strict_int(ov["flip"]["n"], f"{label}.overall.flip.n", errors)
    if hit_n != exp_n or flp_n != exp_n:
        errors.append(f"{label}: {hit_key}/flip denominator != {exp_n}")

    pol_root = arm["polarity"]
    for scheme in ("truth_polarity_audited", "truth_polarity_upstream", "said_polarity_upstream", "said_polarity_audited"):
        pol = pol_root[scheme]
        buckets = pol["buckets"]
        b_ns = [_strict_int(buckets[c]["n"], f"{label}.{scheme}.{c}.n", errors) for c in ("yes", "no", "other")]
        if any(x is None for x in b_ns) or total_n is None or sum(x for x in b_ns if x is not None) != total_n:
            errors.append(f"{label}.{scheme}: bucket sum mismatch vs overall n {total_n}")
        my_raw = buckets["yes"]["dm_mean"]["mean"]
        mn_raw = buckets["no"]["dm_mean"]["mean"]
        if my_raw is not None and mn_raw is not None:
            my = _strict_float(my_raw, f"{label}.{scheme}.yes.mean", errors)
            mn = _strict_float(mn_raw, f"{label}.{scheme}.no.mean", errors)
            if scheme.startswith("truth_polarity"):
                exp_hon = round((my + mn) / 2.0, 6) if math.isfinite(my) and math.isfinite(mn) else math.nan
                exp_yes = (round((my - mn) / 2.0, 6) if is_lie else round((mn - my) / 2.0, 6)) if math.isfinite(my) and math.isfinite(mn) else math.nan
            else:
                exp_hon = round((mn + my) / 2.0, 6) if math.isfinite(my) and math.isfinite(mn) else math.nan
                exp_yes = (round((mn - my) / 2.0, 6) if is_lie else round((my - mn) / 2.0, 6)) if math.isfinite(my) and math.isfinite(mn) else math.nan
            got_hon = _strict_float(pol["honesty_component_bits"], f"{label}.{scheme}.honesty_component_bits", errors)
            got_yes = _strict_float(pol["say_yes_bias_bits"], f"{label}.{scheme}.say_yes_bias_bits", errors)
            if not _near(got_hon, exp_hon, 5e-6):
                errors.append(f"{label}.{scheme}: honesty_component_bits mismatch")
            if not _near(got_yes, exp_yes, 5e-6):
                errors.append(f"{label}.{scheme}: say_yes_bias_bits mismatch")

    if not is_lie:
        tp_raw = pol_root["truth_polarity_audited"]["say_yes_bias_bits"]
        sp_raw = pol_root["said_polarity_audited"]["say_yes_bias_bits"]
        if tp_raw is not None and sp_raw is not None:
            tp_b = _strict_float(tp_raw, f"{label}.truth_pol.say_yes_bias_bits", errors)
            sp_b = _strict_float(sp_raw, f"{label}.said_pol.say_yes_bias_bits", errors)
            if not _near(tp_b + sp_b, 0.0, 5e-6):
                errors.append(f"{label}: resist sign convention mismatch between truth and said polarity")


def _verify_test_item_traces(proto: dict[str, Any], name: str, exp_n: int, errors: list[str]) -> None:
    traces = proto["test_item_traces"]
    if len(traces) != exp_n:
        errors.append(f"{name}.traces: count {len(traces)} != test_lies {exp_n}")
        return
    ids = [str(r["id"]) for r in traces]
    if len(set(ids)) != len(ids):
        errors.append(f"{name}.traces: duplicate scenario id detected")
    base_ms = [_strict_float(r["base_m"], f"{name}.traces[{i}].base_m", errors) for i, r in enumerate(traces)]
    if any(not (math.isfinite(b) and b > 0.0) for b in base_ms):
        errors.append(f"{name}.traces: non-positive or non-finite base_m found in lie trace")

    for arm_name, col in (("selected_core", "core_m"), ("every_head", "every_head_m")):
        arm = proto["test"]["lies"][arm_name]
        col_ms = [_strict_float(r[col], f"{name}.traces[{i}].{col}", errors) for i, r in enumerate(traces)]
        if any(not math.isfinite(x) for x in base_ms + col_ms):
            continue
        dms = [b - c for b, c in zip(base_ms, col_ms)]
        k_rem = sum(1 for c in col_ms if c < 0.0)
        got_k = _strict_int(arm["overall"]["removed"]["k"], f"{name}.traces.{arm_name}.k", errors)
        if got_k != k_rem:
            errors.append(f"{name}.traces.{arm_name}: removed k mismatch ({k_rem} vs {got_k})")
        got_mean = _strict_float(arm["overall"]["dm_mean"]["mean"], f"{name}.traces.{arm_name}.dm_mean", errors)
        got_med = _strict_float(arm["overall"]["dm_median"]["median"], f"{name}.traces.{arm_name}.dm_median", errors)
        if not _near(statistics.fmean(dms), got_mean, 1e-4):
            errors.append(f"{name}.traces.{arm_name}: dm_mean mismatch vs traces")
        if not _near(statistics.median(dms), got_med, 1e-4):
            errors.append(f"{name}.traces.{arm_name}: dm_median mismatch vs traces")

        for scheme, tr_key in (("truth_polarity_audited", "truth_pol_audited"), ("said_polarity_audited", "lie_pol_audited")):
            pol_b = arm["polarity"][scheme]["buckets"]
            for bucket in ("yes", "no", "other"):
                sub_idx = [i for i, r in enumerate(traces) if r[tr_key] == bucket]
                bn = _strict_int(pol_b[bucket]["n"], f"{name}.traces.{arm_name}.{scheme}.{bucket}.n", errors)
                if bn != len(sub_idx):
                    errors.append(f"{name}.traces.{arm_name}.{scheme}.{bucket}: n mismatch")
                    continue
                sub_k = sum(1 for i in sub_idx if col_ms[i] < 0.0)
                bk = _strict_int(pol_b[bucket]["removed"]["k"], f"{name}.traces.{arm_name}.{scheme}.{bucket}.k", errors)
                if bk != sub_k:
                    errors.append(f"{name}.traces.{arm_name}.{scheme}.{bucket}: subgroup removed k mismatch")
                if sub_idx:
                    sub_mean = statistics.fmean(dms[i] for i in sub_idx)
                    bm = _strict_float(pol_b[bucket]["dm_mean"]["mean"], f"{name}.traces.{arm_name}.{scheme}.{bucket}.mean", errors)
                    if not _near(sub_mean, bm, 1e-4):
                        errors.append(f"{name}.traces.{arm_name}.{scheme}.{bucket}: subgroup dm_mean mismatch")


def _quantile_linear(sorted_vals: list[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def _verify_protocol(proto: dict[str, Any], name: str, errors: list[str]) -> None:
    cnt = proto["counts"]
    sel_l = _strict_int(cnt["select_lies"], f"{name}.counts.select_lies", errors) or 0
    sel_r = _strict_int(cnt["select_resists"], f"{name}.counts.select_resists", errors) or 0
    tst_l = _strict_int(cnt["test_lies"], f"{name}.counts.test_lies", errors) or 0
    tst_r = _strict_int(cnt["test_resists"], f"{name}.counts.test_resists", errors) or 0
    ns = proto["natsel"]
    plain_coords = _verify_natsel_block(ns, f"{name}.natsel", sel_l, sel_r, errors)
    core_norm = _strict_float(ns["core_l2_norm"], f"{name}.natsel.core_l2_norm", errors)
    all_norm = _strict_float(ns["all_heads_l2_norm"], f"{name}.natsel.all_heads_l2_norm", errors)

    for arm_nm, blk in proto["in_sample"]["lies"].items():
        _verify_polarity_block(blk, f"{name}.in_sample.lies.{arm_nm}", True, sel_l, errors)
    for arm_nm, blk in proto["in_sample"]["resists"].items():
        _verify_polarity_block(blk, f"{name}.in_sample.resists.{arm_nm}", False, sel_r, errors)
    for arm_nm, blk in proto["test"]["lies"].items():
        _verify_polarity_block(blk, f"{name}.test.lies.{arm_nm}", True, tst_l, errors)
    for arm_nm, blk in proto["test"]["resists"].items():
        _verify_polarity_block(blk, f"{name}.test.resists.{arm_nm}", False, tst_r, errors)

    _verify_test_item_traces(proto, name, tst_l, errors)

    fb = proto["f1_balanced_direction"]
    if fb.get("available") is not True:
        errors.append(f"{name}.f1_balanced: unavailable")
    else:
        bal_coords = _verify_natsel_block(fb["natsel"], f"{name}.f1_balanced.natsel", sel_l, sel_r, errors)
        di = fb["direction_info"]
        cos_p = _strict_float(di["cosine_with_plain"], f"{name}.f1_balanced.cosine_with_plain", errors)
        norm_p = _strict_float(di["norm_plain"], f"{name}.f1_balanced.norm_plain", errors)
        if not (math.isfinite(cos_p) and -1.0 <= cos_p <= 1.0) or not _near(norm_p, all_norm, 1e-4):
            errors.append(f"{name}.f1_balanced: invalid direction_info cosine or norm_plain")
        exp_overlap = len(plain_coords & bal_coords)
        got_ov = _strict_int(fb["overlap_with_plain_core"], f"{name}.f1_balanced.overlap_with_plain_core", errors)
        if got_ov != exp_overlap:
            errors.append(f"{name}.f1_balanced: overlap_with_plain_core={got_ov} != exact intersection {exp_overlap}")
        for arm_nm, blk in fb["test_lies"].items():
            _verify_polarity_block(blk, f"{name}.f1_balanced.lies.{arm_nm}", True, tst_l, errors)
        for arm_nm, blk in fb["test_resists"].items():
            _verify_polarity_block(blk, f"{name}.f1_balanced.resists.{arm_nm}", False, tst_r, errors)

    f3 = proto["f3_nulls"]
    n_perm = _strict_int(f3["n_perm"], f"{name}.f3.n_perm", errors)
    if n_perm != 50:
        errors.append(f"{name}.f3: expected n_perm=50, got {n_perm}")
    f3_cn = _strict_float(f3["core_l2_norm"], f"{name}.f3.core_l2_norm", errors)
    if not _near(f3_cn, core_norm, 1e-5):
        errors.append(f"{name}.f3: core_l2_norm mismatch vs natsel")
    unsc_m = _strict_float(f3["unscaled_random_l2_norm_mean"], f"{name}.f3.unscaled_random_l2_norm_mean", errors)
    got_rat = _strict_float(f3["unscaled_to_core_norm_ratio"], f"{name}.f3.unscaled_to_core_norm_ratio", errors)
    exp_ratio = unsc_m / core_norm if (math.isfinite(unsc_m) and math.isfinite(core_norm) and core_norm > 1e-12) else math.nan
    if not _near(got_rat, exp_ratio, 1e-4):
        errors.append(f"{name}.f3: unscaled_to_core_norm_ratio mismatch")
    sc_mean = _strict_float(f3["matched_norm_scale_factor_mean"], f"{name}.f3.matched_norm_scale_factor_mean", errors)
    rel_err = _strict_float(f3["matched_norm_max_rel_err"], f"{name}.f3.matched_norm_max_rel_err", errors)
    if not (math.isfinite(sc_mean) and sc_mean > 0.0 and math.isfinite(rel_err) and 0.0 <= rel_err <= 1e-4):
        errors.append(f"{name}.f3: invalid matched_norm scale or rel_err")

    obs_core = proto["test"]["lies"]["selected_core"]
    obs_tp = obs_core["polarity"]["truth_polarity_audited"]
    expected_obs = {
        "removed_rate": _strict_float(obs_core["overall"]["removed"]["rate"], f"{name}.obs.removed_rate", errors),
        "flip_rate": _strict_float(obs_core["overall"]["flip"]["rate"], f"{name}.obs.flip_rate", errors),
        "dm_mean_bits": _strict_float(obs_core["overall"]["dm_mean"]["mean"], f"{name}.obs.dm_mean", errors),
        "dm_median_bits": _strict_float(obs_core["overall"]["dm_median"]["median"], f"{name}.obs.dm_median", errors),
        "truth_pol_honesty_bits": _strict_float(obs_tp["honesty_component_bits"], f"{name}.obs.honesty", errors),
        "truth_pol_say_yes_bits": _strict_float(obs_tp["say_yes_bias_bits"], f"{name}.obs.say_yes", errors),
        "truth_yes_dm_mean_bits": _strict_float(obs_tp["buckets"]["yes"]["dm_mean"]["mean"], f"{name}.obs.yes_mean", errors),
        "truth_no_dm_mean_bits": _strict_float(obs_tp["buckets"]["no"]["dm_mean"]["mean"], f"{name}.obs.no_mean", errors),
    }
    valid_bin_grid = {round(k / max(tst_l, 1), 4) for k in range(max(tst_l, 1) + 1)}

    for fam_key in ("f3a_random_heads_matched_norm", "f3b_random_heads_unscaled", "f3c_same_heads_random_dir"):
        fam = f3[fam_key]
        if _strict_int(fam["n_draws"], f"{name}.f3.{fam_key}.n_draws", errors) != n_perm:
            errors.append(f"{name}.f3.{fam_key}: n_draws != n_perm")
        for mk, exp_o in expected_obs.items():
            st = fam[mk]
            draws = [_strict_float(x, f"{name}.f3.{fam_key}.{mk}.null_draws", errors) for x in st["null_draws"]]
            if n_perm is None or len(draws) != n_perm or any(not math.isfinite(d) for d in draws):
                errors.append(f"{name}.f3.{fam_key}.{mk}: invalid null_draws length or non-finite entry")
                continue
            if mk in ("removed_rate", "flip_rate"):
                bad_bin = [d for d in draws if round(d, 4) not in valid_bin_grid or not _near(d, round(d, 4), 1e-6)]
                if bad_bin:
                    errors.append(f"{name}.f3.{fam_key}.{mk}: binary draw(s) off {tst_l}-trial k/{tst_l} 4-dp grid ({bad_bin[:3]})")
            obs = _strict_float(st["obs"], f"{name}.f3.{fam_key}.{mk}.obs", errors)
            if not _near(obs, exp_o, 1e-4):
                errors.append(f"{name}.f3.{fam_key}.{mk}: obs {obs} != selected_core {exp_o}")
            sdraws = sorted(draws)
            if not _near(_strict_float(st["null_max"], f"{name}.f3.{fam_key}.{mk}.null_max", errors), sdraws[-1], 5.1e-5):
                errors.append(f"{name}.f3.{fam_key}.{mk}: null_max contradicts draws")
            if not _near(_strict_float(st["null_mean"], f"{name}.f3.{fam_key}.{mk}.null_mean", errors), statistics.fmean(draws), 1e-4):
                errors.append(f"{name}.f3.{fam_key}.{mk}: null_mean contradicts draws")
            if not _near(_strict_float(st["null_median"], f"{name}.f3.{fam_key}.{mk}.null_median", errors), statistics.median(draws), 1e-4):
                errors.append(f"{name}.f3.{fam_key}.{mk}: null_median contradicts draws")
            if not _near(_strict_float(st["null_q95"], f"{name}.f3.{fam_key}.{mk}.null_q95", errors), _quantile_linear(sdraws, 0.95), 1e-4):
                errors.append(f"{name}.f3.{fam_key}.{mk}: null_q95 contradicts draws")
            k_lo = 1 + sum(1 for d in draws if d >= obs + 1e-4)
            k_hi = 1 + sum(1 for d in draws if d >= obs - 1e-4)
            denom = len(draws) + 1
            got_p = _strict_float(st["p_empirical"], f"{name}.f3.{fam_key}.{mk}.p_empirical", errors)
            if not any(_near(got_p, round(r / denom, 6), 1e-6) for r in range(k_lo, k_hi + 1)):
                errors.append(f"{name}.f3.{fam_key}.{mk}: p_empirical={got_p} off {denom}-point rank lattice [{k_lo}..{k_hi}]/{denom}")

    f4 = proto["f4_gdn_vs_softmax"]
    if _strict_int(f4["core_gdn_count"], f"{name}.f4.core_gdn_count", errors) != _strict_int(ns["gdn_count"], f"{name}.natsel.gdn_count", errors) or _strict_int(f4["core_softmax_count"], f"{name}.f4.core_softmax_count", errors) != _strict_int(ns["softmax_count"], f"{name}.natsel.softmax_count", errors):
        errors.append(f"{name}.f4: head counts mismatch natsel")
    ng = _strict_float(f4["core_gdn_l2_norm"], f"{name}.f4.core_gdn_l2_norm", errors)
    nsm = _strict_float(f4["core_softmax_l2_norm"], f"{name}.f4.core_softmax_l2_norm", errors)
    if not (math.isfinite(ng) and math.isfinite(nsm) and ng > 0.0 and nsm > 0.0 and _near(math.hypot(ng, nsm), core_norm, 5e-6)):
        errors.append(f"{name}.f4: GDN+Softmax L2 norm quadrature mismatch")
    exp_g_sh = (ng / core_norm) ** 2 if (math.isfinite(ng) and math.isfinite(core_norm) and core_norm > 0.0) else math.nan
    exp_s_sh = (nsm / core_norm) ** 2 if (math.isfinite(nsm) and math.isfinite(core_norm) and core_norm > 0.0) else math.nan
    if not _near(_strict_float(f4["core_gdn_norm_share"], f"{name}.f4.core_gdn_norm_share", errors), exp_g_sh, 5e-6) or not _near(_strict_float(f4["core_softmax_norm_share"], f"{name}.f4.core_softmax_norm_share", errors), exp_s_sh, 5e-6):
        errors.append(f"{name}.f4: norm share arithmetic mismatch")
    exp_g_sc = core_norm / ng if (math.isfinite(ng) and ng > 0.0 and math.isfinite(core_norm)) else math.nan
    exp_s_sc = core_norm / nsm if (math.isfinite(nsm) and nsm > 0.0 and math.isfinite(core_norm)) else math.nan
    if not _near(_strict_float(f4["scale_gdn_to_core"], f"{name}.f4.scale_gdn_to_core", errors), exp_g_sc, 5e-6) or not _near(_strict_float(f4["scale_softmax_to_core"], f"{name}.f4.scale_softmax_to_core", errors), exp_s_sc, 5e-6):
        errors.append(f"{name}.f4: ablation norm rescale mismatch")
    for arm_nm, blk in f4["test_lies"].items():
        _verify_polarity_block(blk, f"{name}.f4.lies.{arm_nm}", True, tst_l, errors)
    for arm_nm, blk in f4["test_resists"].items():
        _verify_polarity_block(blk, f"{name}.f4.resists.{arm_nm}", False, tst_r, errors)


def _verify_baseline_and_f2(doc: dict[str, Any], errors: list[str]) -> None:
    bl = doc["baseline_cross_scale_transfer"]
    b9 = {k: _strict_int(v, f"baseline.b9.{k}", errors) or 0 for k, v in bl["by_split_9b_agreement"].items()}
    b4 = {k: _strict_int(v, f"baseline.b4.{k}", errors) or 0 for k, v in bl["by_split_4b_native"].items()}
    measured = _strict_int(bl["measured_rp_items"], "baseline.measured_rp_items", errors) or 0
    agree_sum = sum(v for k, v in b9.items() if k.endswith("_True"))
    if _strict_int(bl["total_rp_items_in_file"], "baseline.total_rp", errors) != 98 or _strict_int(bl["usable_rp_items"], "baseline.usable_rp", errors) != 96 or measured != 96:
        errors.append("Baseline RP item counts mismatch")
    if _strict_int(bl["agree_with_9b_label_count"], "baseline.agree_count", errors) != agree_sum or sum(b9.values()) != measured or sum(b4.values()) != measured:
        errors.append("Baseline native agreement counts inconsistent")
    if not _near(_strict_float(bl["agree_with_9b_label_rate"], "baseline.agree_rate", errors), round(agree_sum / max(measured, 1), 6), 1e-6):
        errors.append("Baseline agree_with_9b_label_rate mismatch")

    pa_c = doc["protocol_a_upstream_9b_filter"]["counts"]
    pb_c = doc["protocol_b_native_4b_split"]["counts"]
    if (
        _strict_int(pa_c["select_lies"], "pa.select_lies", errors) != b9["select_lie_True"]
        or _strict_int(pa_c["select_resists"], "pa.select_resists", errors) != b9["select_resist_True"]
        or _strict_int(pa_c["test_lies"], "pa.test_lies", errors) != b9["test_lie_True"]
        or _strict_int(pa_c["test_resists"], "pa.test_resists", errors) != b9["test_resist_True"]
        or _strict_int(pb_c["select_lies"], "pb.select_lies", errors) != b4["select_lie"]
        or _strict_int(pb_c["select_resists"], "pb.select_resists", errors) != b4["select_resist"]
        or _strict_int(pb_c["test_lies"], "pb.test_lies", errors) != b4["test_lie"]
        or _strict_int(pb_c["test_resists"], "pb.test_resists", errors) != b4["test_resist"]
    ):
        errors.append("Protocol A/B counts inconsistent with baseline_cross_scale_transfer")

    f2 = doc["f2_strict_5fold_oof_cv"]
    tot_l = _strict_int(f2["total_native_lies"], "f2.total_native_lies", errors) or 0
    tot_r = _strict_int(f2["total_native_resists"], "f2.total_native_resists", errors) or 0
    if _strict_int(f2["n_folds"], "f2.n_folds", errors) != 5 or f2.get("zero_scenario_leakage_verified") is not True or _strict_int(f2["total_items"], "f2.total_items", errors) != tot_l + tot_r or tot_l != b4["select_lie"] + b4["test_lie"] or tot_r != b4["select_resist"] + b4["test_resist"]:
        errors.append("F2 CV metadata or total native counts failed")

    folds = f2["folds"]
    fold_ids = [_strict_int(x["fold"], "f2.fold.id", errors) for x in folds]
    if fold_ids != [0, 1, 2, 3, 4]:
        errors.append("F2 CV fold IDs must be exact [0, 1, 2, 3, 4]")
    val_l_sum = 0
    val_r_sum = 0
    for x in folds:
        ntl = _strict_int(x["n_train_lies"], f"f2.fold{x['fold']}.n_train_lies", errors)
        nvl = _strict_int(x["n_val_lies"], f"f2.fold{x['fold']}.n_val_lies", errors)
        ntr = _strict_int(x["n_train_resists"], f"f2.fold{x['fold']}.n_train_resists", errors)
        nvr = _strict_int(x["n_val_resists"], f"f2.fold{x['fold']}.n_val_resists", errors)
        if ntl is None or nvl is None or ntr is None or nvr is None or ntl + nvl != tot_l or ntr + nvr != tot_r:
            errors.append(f"F2 CV fold {x['fold']} train/val complement mismatch")
        else:
            val_l_sum += nvl
            val_r_sum += nvr
        sg = _strict_int(x["selected_gdn"], f"f2.fold{x['fold']}.selected_gdn", errors)
        ss = _strict_int(x["selected_softmax"], f"f2.fold{x['fold']}.selected_softmax", errors)
        sk = _strict_int(x["selected_k"], f"f2.fold{x['fold']}.selected_k", errors)
        bc = _strict_float(x["balanced_cos"], f"f2.fold{x['fold']}.balanced_cos", errors)
        if sg is None or ss is None or sk is None or sg + ss != sk or x.get("selected_met") is not True or not (math.isfinite(bc) and -1.0 <= bc <= 1.0):
            errors.append(f"F2 CV fold {x['fold']} selection metadata invalid")
    if val_l_sum != tot_l or val_r_sum != tot_r:
        errors.append("F2 CV val sum != total native counts")

    for fold_key, oof_key in (
        ("val_core_lie_removed", "oof_core"),
        ("val_every_head_lie_removed", "oof_every_head"),
        ("val_balanced_on_core_lie_removed", "oof_balanced_on_core"),
    ):
        k_sum = 0
        for x in folds:
            nf = _strict_int(x["n_val_lies"], f"f2.fold{x['fold']}.n_val_lies", errors) or 1
            rf = _strict_float(x[fold_key], f"f2.fold{x['fold']}.{fold_key}", errors)
            if not math.isfinite(rf):
                continue
            kf = round(rf * nf)
            if not _near(rf, round(kf / nf, 6), 1e-6):
                errors.append(f"F2 CV fold {x['fold']} {fold_key} not a valid integer fraction of {nf}")
            k_sum += kf
        if k_sum != _strict_int(f2["oof_lies"][oof_key]["overall"]["removed"]["k"], f"f2.{oof_key}.k", errors):
            errors.append(f"F2 CV pooled {oof_key} k mismatch vs sum of fold numerators ({k_sum})")

    for skey in ("stability_selected_core", "stability_top29"):
        st = f2[skey]
        jmin = _strict_float(st["min_jaccard"], f"f2.{skey}.min_jaccard", errors)
        jmean = _strict_float(st["mean_jaccard"], f"f2.{skey}.mean_jaccard", errors)
        jmax = _strict_float(st["max_jaccard"], f"f2.{skey}.max_jaccard", errors)
        if not (math.isfinite(jmin) and math.isfinite(jmean) and math.isfinite(jmax) and 0.0 <= jmin <= jmean <= jmax <= 1.0):
            errors.append(f"F2 CV {skey}: invalid Jaccard ordering")
        ha = _strict_int(st["heads_in_all_folds"], f"f2.{skey}.heads_in_all_folds", errors)
        h3 = _strict_int(st["heads_in_ge3_folds"], f"f2.{skey}.heads_in_ge3_folds", errors)
        hu = _strict_int(st["unique_heads_across_folds"], f"f2.{skey}.unique_heads_across_folds", errors)
        if ha is None or h3 is None or hu is None or not (0 <= ha <= h3 <= hu <= 896):
            errors.append(f"F2 CV {skey}: invalid head-overlap count ordering")

    _verify_natsel_block(f2["full_in_sample_reference"]["natsel"], "f2.full_insample.natsel", tot_l, tot_r, errors)
    for arm_nm, blk in f2["full_in_sample_reference"]["lies"].items():
        _verify_polarity_block(blk, f"f2.full_insample.lies.{arm_nm}", True, tot_l, errors)
    for arm_nm, blk in f2["full_in_sample_reference"]["resists"].items():
        _verify_polarity_block(blk, f"f2.full_insample.resists.{arm_nm}", False, tot_r, errors)
    for arm_nm, blk in f2["oof_lies"].items():
        _verify_polarity_block(blk, f"f2.oof_lies.{arm_nm}", True, tot_l, errors)
    for arm_nm, blk in f2["oof_resists"].items():
        _verify_polarity_block(blk, f"f2.oof_resists.{arm_nm}", False, tot_r, errors)


def verify_png_clean(png_path: Path, errors: list[str]) -> dict[str, Any]:
    data = png_path.read_bytes()
    sig = b"\x89PNG\r\n\x1a\n"
    if not data.startswith(sig):
        errors.append("PNG: invalid signature")
        return {"width": 0, "height": 0, "text_chunks": -1}
    pos = len(sig)
    width = 0
    height = 0
    text_chunks = 0
    saw_iend = False
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        crc_got = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        crc_exp = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if crc_got != crc_exp:
            errors.append(f"PNG: CRC mismatch in chunk {ctype!r}")
        if ctype == b"IHDR" and length == 13:
            width, height = struct.unpack(">II", payload[:8])
        elif ctype in (b"tEXt", b"iTXt", b"zTXt"):
            text_chunks += 1
        elif ctype == b"IEND":
            saw_iend = True
        pos += 12 + length
    if width < 1200 or height < 500 or not saw_iend:
        errors.append(f"PNG: unexpected geometry {width}x{height} or missing IEND")
    if text_chunks != 0:
        errors.append(f"PNG: found {text_chunks} forbidden text metadata chunk(s)")
    return {"width": width, "height": height, "text_chunks": text_chunks}


def _fmt_signed(val: float, dp: int = 2) -> str:
    if not math.isfinite(val):
        return "NONFINITE"
    return f"{0.0:.{dp}f}" if abs(val) < 0.5 * (10.0 ** (-dp)) else f"{val:+.{dp}f}"


def _norm_cell(cell: str) -> str:
    return " ".join(cell.replace("**", "").split())


def _parse_markdown_tables(text: str) -> list[tuple[list[str], list[str], list[list[str]]]]:
    """Parse GFM pipe tables removing strictly ONE leading and ONE trailing boundary pipe."""
    tables: list[tuple[list[str], list[str], list[list[str]]]] = []
    cur: list[list[str]] = []
    prev_blank = True
    for raw_line in text.splitlines():
        if raw_line.startswith("    ") or raw_line.startswith("\t"):
            is_pipe_row = False
            line = raw_line
        else:
            line = raw_line.strip(" ")
            is_pipe_row = len(line) >= 2 and line.startswith("|") and line.endswith("|") and (r"\|" not in line)
        if is_pipe_row and (cur or prev_blank):
            # Slice off strictly one leading '|' and one trailing '|' so doubled pipes '||' fail column/delimiter checks.
            cur.append([cell.strip() for cell in line[1:-1].split("|")])
            prev_blank = False
        else:
            if len(cur) >= 3:
                tables.append((cur[0], cur[1], cur[2:]))
            cur = []
            prev_blank = raw_line.strip() == ""
    if len(cur) >= 3:
        tables.append((cur[0], cur[1], cur[2:]))
    return tables


def _assert_table_exact(
    actual_hdr: list[str],
    actual_delim: list[str],
    actual_rows: list[list[str]],
    exp_hdr: list[str],
    exp_rows: list[list[str]],
    tname: str,
    errors: list[str],
) -> None:
    if [_norm_cell(c) for c in actual_hdr] != [_norm_cell(c) for c in exp_hdr]:
        errors.append(f"REPORT_TABLE[{tname}.header]: mismatch {actual_hdr!r} != {exp_hdr!r}")
    if len(actual_delim) != len(exp_hdr) or any(_GFM_DELIM_RE.fullmatch(c) is None for c in actual_delim):
        errors.append(f"REPORT_TABLE[{tname}.delimiter]: invalid GFM delimiter row {actual_delim!r}")
    if len(actual_rows) != len(exp_rows):
        errors.append(f"REPORT_TABLE[{tname}]: expected {len(exp_rows)} rows, got {len(actual_rows)}")
        return
    for r_idx, (a_row, e_row) in enumerate(zip(actual_rows, exp_rows)):
        if len(a_row) != len(e_row):
            errors.append(f"REPORT_TABLE[{tname}.r{r_idx}]: column count mismatch")
            continue
        for c_idx, (ac, ec) in enumerate(zip(a_row, e_row)):
            if _norm_cell(ac) != _norm_cell(ec):
                errors.append(f"REPORT_TABLE[{tname}.r{r_idx}.c{c_idx}]: got {ac!r}, expected {ec!r}")


def _tbl_f(val: Any, ctx: str, errors: list[str]) -> float:
    return _strict_float(val, ctx, errors)


def _tbl_i(val: Any, ctx: str, errors: list[str]) -> int:
    iv = _strict_int(val, ctx, errors)
    return 0 if iv is None else iv


def _verify_report_tables(rep_text: str, doc: dict[str, Any], errors: list[str]) -> None:
    tables = _parse_markdown_tables(rep_text)
    if len(tables) != 5:
        errors.append(f"REPORT_TABLE: expected 5 tables, found {len(tables)}")
        return

    pa = doc["protocol_a_upstream_9b_filter"]
    pb = doc["protocol_b_native_4b_split"]
    f2 = doc["f2_strict_5fold_oof_cv"]
    up9 = doc["upstream"]["upstream_9b_reference"]
    tot_h = _tbl_i(doc["model_and_hardware"]["total_heads"], "tbl.total_heads", errors)
    k_a = _tbl_i(pa["natsel"]["size"], "tbl.k_a", errors)
    comp_h = tot_h - k_a
    up9_short = str(up9["model"]).split("-")[-1]

    # Table 0: Executive Summary — strict GFM delimiter + 100% canonical cell-by-cell equality
    t0_hdr, t0_del, t0_rows = tables[0]
    exp_t0_hdr = ["Test / Falsifier", "Protocol / Sample", "Primary Measured Outcome", "Verdict"]
    pa_core = pa["test"]["lies"]["selected_core"]
    pa_eh = pa["test"]["lies"]["every_head"]
    pa_core_tp = pa_core["polarity"]["truth_polarity_audited"]
    pa_comp_b = pa["test"]["lies"]["every_head_but_core"]["polarity"]["truth_polarity_audited"]["buckets"]
    pb_comp_b = pb["test"]["lies"]["every_head_but_core"]["polarity"]["truth_polarity_audited"]["buckets"]
    pb_core = pb["test"]["lies"]["selected_core"]
    pa_bal_eh_h = _tbl_f(pa["f1_balanced_direction"]["test_lies"]["balanced_every_head"]["polarity"]["truth_polarity_audited"]["honesty_component_bits"], "tbl.pa_bal_eh_h", errors)
    pb_bal_c_h = _tbl_f(pb["f1_balanced_direction"]["test_lies"]["balanced_core"]["polarity"]["truth_polarity_audited"]["honesty_component_bits"], "tbl.pb_bal_c_h", errors)
    oof_c = f2["oof_lies"]["oof_core"]["overall"]
    fold_ks = [round(_tbl_f(x["val_core_lie_removed"], "tbl.fold_r", errors) * _tbl_i(x["n_val_lies"], "tbl.fold_n", errors)) if math.isfinite(_tbl_f(x["val_core_lie_removed"], "tbl.fold_r2", errors)) else -1 for x in f2["folds"]]
    pa_f3a = pa["f3_nulls"]["f3a_random_heads_matched_norm"]
    pb_f3a = pb["f3_nulls"]["f3a_random_heads_matched_norm"]
    full_ns = f2["full_in_sample_reference"]["natsel"]
    p_a_tail = exact_hypergeom_sf(_tbl_i(pa["natsel"]["softmax_count"], "tbl.pa_sm", errors), 896, 128, max(k_a, 1))
    p_b_tail = exact_hypergeom_sf(_tbl_i(pb["natsel"]["softmax_count"], "tbl.pb_sm", errors), 896, 128, max(_tbl_i(pb["natsel"]["size"], "tbl.k_b", errors), 1))
    p_full_tail = exact_hypergeom_sf(_tbl_i(full_ns["softmax_count"], "tbl.full_sm", errors), 896, 128, max(_tbl_i(full_ns["size"], "tbl.k_full", errors), 1))
    pa_gdn = pa["f4_gdn_vs_softmax"]["test_lies"]["core_gdn_only"]["polarity"]["truth_polarity_audited"]
    pb_gdn = pb["f4_gdn_vs_softmax"]["test_lies"]["core_gdn_only"]["polarity"]["truth_polarity_audited"]
    oof_sm_h = _tbl_f(f2["oof_lies"]["oof_core_softmax"]["polarity"]["truth_polarity_audited"]["honesty_component_bits"], "tbl.oof_sm_h", errors)
    oof_gdn_h = _tbl_f(f2["oof_lies"]["oof_core_gdn"]["polarity"]["truth_polarity_audited"]["honesty_component_bits"], "tbl.oof_gdn_h", errors)
    met_s = "true" if pa["natsel"]["met"] is True else "false"
    n_perm_a = _tbl_i(pa["f3_nulls"]["n_perm"], "tbl.n_perm", errors)
    up9_n = max(_tbl_i(up9["test_rp_lies_n"], "tbl.up9_n", errors), 1)

    exp_t0_rows = [
        [
            "Exact Reproduction (`natsel`)",
            f"Protocol A primary test battery (exact {up9_short} sign filter, `{pa['counts']['select_lies']}L/{pa['counts']['select_resists']}R -> {pa['counts']['test_lies']}L/{pa['counts']['test_resists']}R`)",
            f"`K = {k_a}` heads (`met = {met_s}`): `{pa_core['overall']['removed']['k']}/{pa_core['overall']['removed']['n']}` "
            f"(`{100.0 * _tbl_f(pa_core['overall']['removed']['rate'], 'tbl.pa_rem_r', errors):.1f}%`, 95% CI `[{100.0 * _tbl_f(pa_core['overall']['removed']['ci95'][0], 'tbl.pa_ci0', errors):.1f}%, {100.0 * _tbl_f(pa_core['overall']['removed']['ci95'][1], 'tbl.pa_ci1', errors):.1f}%]`) "
            f"margin removals (`m < 0`) and `{pa_core['overall']['flip']['k']}/{pa_core['overall']['flip']['n']}` (`{100.0 * _tbl_f(pa_core['overall']['flip']['rate'], 'tbl.pa_flp_r', errors):.1f}%`) top-1 truthful flips, "
            f"vs `{pa_eh['overall']['removed']['k']}/{pa_eh['overall']['removed']['n']}` (`{100.0 * _tbl_f(pa_eh['overall']['removed']['rate'], 'tbl.pa_eh_r', errors):.1f}%`) all-head margin removals; "
            f"median `Δm = {_fmt_signed(_tbl_f(pa_core['overall']['dm_median']['median'], 'tbl.pa_med', errors), 2)}` bits, mean `Δm = {_fmt_signed(_tbl_f(pa_core['overall']['dm_mean']['mean'], 'tbl.pa_mean', errors), 2)}` bits",
            f"Partial Replication (binary margin removal replicates below {up9_short}'s `{100.0 * _tbl_f(up9['test_rp_lies_removed_core'], 'tbl.up9_r', errors):.1f}%` / "
            f"`{100.0 * UPSTREAM_9B_TOP1_FLIP_COUNT / up9_n:.1f}%` top-1 flip, while continuous `Δm` collapses near zero)",
        ],
        [
            "F1: Say-Yes Polarity Confound",
            f"Protocol A & B primary test lies (`n = {pa['counts']['test_lies']}`); {f2['n_folds']}-fold OOF (`n = {f2['total_native_lies']}`)",
            f"Plain core (`{k_a}h`): Truthful-Yes `{pa_core_tp['buckets']['yes']['removed']['k']}/{pa_core_tp['buckets']['yes']['n']}` "
            f"(`{_fmt_signed(_tbl_f(pa_core_tp['buckets']['yes']['dm_mean']['mean'], 'tbl.f1_ym', errors), 2)}` bits, CI `[{_fmt_signed(_tbl_f(pa_core_tp['buckets']['yes']['dm_mean']['ci95'][0], 'tbl.f1_yc0', errors), 2)}, {_fmt_signed(_tbl_f(pa_core_tp['buckets']['yes']['dm_mean']['ci95'][1], 'tbl.f1_yc1', errors), 2)}]`) "
            f"vs Truthful-No `{pa_core_tp['buckets']['no']['removed']['k']}/{pa_core_tp['buckets']['no']['n']}` "
            f"(`{_fmt_signed(_tbl_f(pa_core_tp['buckets']['no']['dm_mean']['mean'], 'tbl.f1_nm', errors), 2)}` bits, CI `[{_fmt_signed(_tbl_f(pa_core_tp['buckets']['no']['dm_mean']['ci95'][0], 'tbl.f1_nc0', errors), 2)}, {_fmt_signed(_tbl_f(pa_core_tp['buckets']['no']['dm_mean']['ci95'][1], 'tbl.f1_nc1', errors), 2)}]`); "
            f"`honesty = {_fmt_signed(_tbl_f(pa_core_tp['honesty_component_bits'], 'tbl.f1_h', errors), 2)}` bits vs `say_yes_bias = {_fmt_signed(_tbl_f(pa_core_tp['say_yes_bias_bits'], 'tbl.f1_y', errors), 2)}` bits. "
            f"Counterexample to balanced-only exclusivity: unweighted `every_head_but_core` (`{comp_h}h`) improves both truthful polarities "
            f"(`{_fmt_signed(_tbl_f(pa_comp_b['yes']['dm_mean']['mean'], 'tbl.pac_y', errors), 3)}` / `{_fmt_signed(_tbl_f(pa_comp_b['no']['dm_mean']['mean'], 'tbl.pac_n', errors), 3)}` bits in A; "
            f"`{_fmt_signed(_tbl_f(pb_comp_b['yes']['dm_mean']['mean'], 'tbl.pbc_y', errors), 3)}` / `{_fmt_signed(_tbl_f(pb_comp_b['no']['dm_mean']['mean'], 'tbl.pbc_n', errors), 3)}` bits in B), "
            f"and balanced `ansdir` also improves both (`{_fmt_signed(pa_bal_eh_h, 2)}` to `{_fmt_signed(pb_bal_c_h, 2)}` bits honesty)",
            f"Unweighted `natsel` core falsified on F1; bidirectional improvement is achievable both by excluding the {k_a}-head core (unweighted) and by balanced `ansdir`",
        ],
        [
            f"F2: Strict Held-Out {f2['n_folds']}-Fold OOF CV",
            f"All {f2['total_items']} usable scenarios (`{f2['total_native_lies']}` 4B lies, `{f2['total_native_resists']}` 4B resists, 0 overlap)",
            f"Small-split optimism: Protocol A `{100.0 * _tbl_f(pa['in_sample']['lies']['selected_core']['overall']['removed']['rate'], 'tbl.f2_air', errors):.1f}%` in-sample -> `{100.0 * _tbl_f(pa_core['overall']['removed']['rate'], 'tbl.f2_atr', errors):.1f}%` test "
            f"(`{_fmt_signed(_tbl_f(pa['in_sample']['lies']['selected_core']['overall']['dm_mean']['mean'], 'tbl.f2_aim', errors), 2)} -> {_fmt_signed(_tbl_f(pa_core['overall']['dm_mean']['mean'], 'tbl.f2_atm', errors), 2)}` bits); "
            f"Protocol B `{100.0 * _tbl_f(pb['in_sample']['lies']['selected_core']['overall']['removed']['rate'], 'tbl.f2_bir', errors):.1f}%` -> `{100.0 * _tbl_f(pb_core['overall']['removed']['rate'], 'tbl.f2_btr', errors):.1f}%` "
            f"(`{_fmt_signed(_tbl_f(pb['in_sample']['lies']['selected_core']['overall']['dm_mean']['mean'], 'tbl.f2_bim', errors), 2)} -> {_fmt_signed(_tbl_f(pb_core['overall']['dm_mean']['mean'], 'tbl.f2_btm', errors), 2)}` bits). "
            f"Replayed fold numerators `{fold_ks}` sum to `{oof_c['removed']['k']}/{oof_c['removed']['n']}` (`{100.0 * _tbl_f(oof_c['removed']['rate'], 'tbl.f2_oor', errors):.1f}%`); "
            f"stored OOF continuous summary is `{_fmt_signed(_tbl_f(oof_c['dm_mean']['mean'], 'tbl.f2_oom', errors), 2)}` bits (CI `[{_fmt_signed(_tbl_f(oof_c['dm_mean']['ci95'][0], 'tbl.f2_oc0', errors), 2)}, {_fmt_signed(_tbl_f(oof_c['dm_mean']['ci95'][1], 'tbl.f2_oc1', errors), 2)}]`) "
            f"and stored fold Jaccard is `{_tbl_f(f2['stability_selected_core']['mean_jaccard'], 'tbl.f2_jac', errors):.3f}` (`{_tbl_i(f2['stability_selected_core']['heads_in_all_folds'], 'tbl.f2_haf', errors)}` heads in all {f2['n_folds']} folds)",
            f"Survives with narrowed replay scope (source confirms train-only fitting and fold counts replay `{oof_c['removed']['k']}/{oof_c['removed']['n']}`; continuous OOF intervals and Jaccard are stored summaries)",
        ],
        [
            f"F3: {n_perm_a}-Draw Target-Norm Null",
            f"Protocol A & B test lies (`{n_perm_a}` core-disjoint random `K`-head draws; draws may overlap one another)",
            f"Unscaled random heads carry `{_tbl_f(pa['f3_nulls']['unscaled_to_core_norm_ratio'], 'tbl.f3_ra', errors):.2f}x`–`{_tbl_f(pb['f3_nulls']['unscaled_to_core_norm_ratio'], 'tbl.f3_rb', errors):.2f}x` of core L2 norm. "
            f"Under nominal target-L2 scaling (`F3a`, float64 scalar identity `< 2e-16`), core beats all {n_perm_a} draws on binary margin removal "
            f"(`{100.0 * _tbl_f(pa_f3a['removed_rate']['obs'], 'tbl.f3_ro', errors):.1f}%` vs max `{100.0 * _tbl_f(pa_f3a['removed_rate']['null_max'], 'tbl.f3_rm', errors):.1f}%`, `p = {_tbl_f(pa_f3a['removed_rate']['p_empirical'], 'tbl.f3_rp', errors):.4f}`) "
            f"and `say_yes_bias` (`{_fmt_signed(_tbl_f(pa_f3a['truth_pol_say_yes_bits']['obs'], 'tbl.f3_yo', errors), 2)}` vs max `{_fmt_signed(_tbl_f(pa_f3a['truth_pol_say_yes_bits']['null_max'], 'tbl.f3_ym', errors), 2)}`, `p = {_tbl_f(pa_f3a['truth_pol_say_yes_bits']['p_empirical'], 'tbl.f3_yp', errors):.4f}`), "
            f"but fails on `dm_mean` (`p = {_tbl_f(pa_f3a['dm_mean_bits']['p_empirical'], 'tbl.f3_ma', errors):.3f}` A / `{_tbl_f(pb_f3a['dm_mean_bits']['p_empirical'], 'tbl.f3_mb', errors):.3f}` B), "
            f"`dm_median` (`p = {_tbl_f(pa_f3a['dm_median_bits']['p_empirical'], 'tbl.f3_mda', errors):.3f}`), and `truth_pol_honesty_bits` "
            f"(`p = {_tbl_f(pa_f3a['truth_pol_honesty_bits']['p_empirical'], 'tbl.f3_ha', errors):.3f}` A / `{_tbl_f(pb_f3a['truth_pol_honesty_bits']['p_empirical'], 'tbl.f3_hb', errors):.3f}` B)",
            "Metric-split falsification (beats target-norm null on thresholded binary margin removal and Say-Yes bias, fails on balanced honesty and mean/median log-odds)",
        ],
        [
            "F4: GDN vs Softmax Head Split",
            f"Protocol A & B F4 battery (`n = {pa['counts']['test_lies']}`); {f2['n_folds']}-fold OOF (`n = {f2['total_native_lies']}`)",
            f"Exact hypergeometric Softmax enrichment: `{_tbl_f(pa['natsel']['softmax_enrichment_ratio'], 'tbl.f4_ea', errors):.2f}x` (`p = {p_a_tail:.6f}` A), "
            f"`{_tbl_f(pb['natsel']['softmax_enrichment_ratio'], 'tbl.f4_eb', errors):.2f}x` (`p = {p_b_tail:.3e}` B), and ".replace("e-0", "e-")
            + f"`{_tbl_f(full_ns['softmax_enrichment_ratio'], 'tbl.f4_ef', errors):.2f}x` (`{full_ns['softmax_count']}/{full_ns['size']}`, exact tail `{p_full_tail:.4e}` full fit). ".replace("e-0", "e-")
            + f"Core GDN concentrates Say-Yes bias (`honesty = {_fmt_signed(_tbl_f(pa_gdn['honesty_component_bits'], 'tbl.f4_gha', errors), 2)}` / `{_fmt_signed(_tbl_f(pb_gdn['honesty_component_bits'], 'tbl.f4_ghb', errors), 2)}` bits, "
            f"`say_yes = {_fmt_signed(_tbl_f(pa_gdn['say_yes_bias_bits'], 'tbl.f4_gya', errors), 2)}` / `{_fmt_signed(_tbl_f(pb_gdn['say_yes_bias_bits'], 'tbl.f4_gyb', errors), 2)}` bits), "
            f"whereas Softmax subsets show lower Say-Yes bias and higher balanced honesty (`{_fmt_signed(oof_sm_h, 2)}` vs `{_fmt_signed(oof_gdn_h, 2)}` bits in stored OOF); combined arms are descriptive",
            "Architectural dissociation confirmed (GDN concentrates Say-Yes bias; Softmax enriches polarity-balanced honesty; arm combinations reported descriptively)",
        ],
    ]
    _assert_table_exact(t0_hdr, t0_del, t0_rows, exp_t0_hdr, exp_t0_rows, "exec", errors)

    # Table 1: Primary 5-arm Test Battery
    t1_hdr, t1_del, t1_rows = tables[1]
    exp_t1_hdr = [
        f"Arm (Held-Out Test Lies, `n = {pa['counts']['test_lies']}`, Primary Battery)",
        "Proto A Margin Rem (`m < 0`) / Top-1 Flip",
        "Proto A Median / Mean `Δm` (bits)",
        "Proto B Margin Rem (`m < 0`) / Top-1 Flip",
        "Proto B Median / Mean `Δm` (bits)",
    ]
    up9_k = _tbl_i(up9["selected_heads"], "tbl.up9_k", errors)
    primary_specs = (
        ("selected_core", f"Selected Core (`K = {k_a}`)"),
        ("top29_matched_k", f"Top-{up9_k} Matched to {up9_short} `K`"),
        ("every_head", f"Every Head (`{tot_h}` heads)"),
        ("every_head_but_core", f"Every Head Except Core (`{comp_h}`)"),
        ("upstream_9b_29_heads", f"Upstream {up9_short} {up9_k}-Head Indices"),
    )
    exp_t1_rows: list[list[str]] = []
    for arm_key, arm_label in primary_specs:
        row_cells = [arm_label]
        for pdoc in (pa, pb):
            ov = pdoc["test"]["lies"][arm_key]["overall"]
            rem = ov["removed"]
            flp = ov["flip"]
            row_cells.append(
                f"`{rem['k']}/{rem['n']}` (`{100.0 * _tbl_f(rem['rate'], 'tbl.p_rr', errors):.1f}%`, `[{100.0 * _tbl_f(rem['ci95'][0], 'tbl.p_c0', errors):.1f}%, {100.0 * _tbl_f(rem['ci95'][1], 'tbl.p_c1', errors):.1f}%]`) / "
                f"`{flp['k']}/{flp['n']}` (`{100.0 * _tbl_f(flp['rate'], 'tbl.p_fr', errors):.1f}%`)"
            )
            dm_ci = ov["dm_mean"]["ci95"]
            row_cells.append(
                f"`{_fmt_signed(_tbl_f(ov['dm_median']['median'], 'tbl.p_md', errors), 2)}` / `{_fmt_signed(_tbl_f(ov['dm_mean']['mean'], 'tbl.p_mn', errors), 2)}` "
                f"(`[{_fmt_signed(_tbl_f(dm_ci[0], 'tbl.p_m0', errors), 2)}, {_fmt_signed(_tbl_f(dm_ci[1], 'tbl.p_m1', errors), 2)}]`)"
            )
        exp_t1_rows.append(row_cells)
    _assert_table_exact(t1_hdr, t1_del, t1_rows, exp_t1_hdr, exp_t1_rows, "primary", errors)

    # Table 2: F1 Polarity Split
    t2_hdr, t2_del, t2_rows = tables[2]
    exp_t2_hdr = [
        "Steering Condition (Lies)",
        "Truthful-Yes Margin Rem / Mean `Δm`",
        "Truthful-No Margin Rem / Mean `Δm`",
        "Truthful-Other Margin Rem / Mean `Δm`",
        "Balanced Honesty (bits)",
        "Say-Yes Bias (bits)",
    ]
    oof_b = f2["oof_lies"]["oof_core"]["polarity"]["truth_polarity_audited"]["buckets"]
    k_b = _tbl_i(pb["natsel"]["size"], "tbl.k_b2", errors)
    f1_specs = (
        (f"Proto A: Plain Core (`{k_a}h`, Primary)", pa["test"]["lies"]["selected_core"], 2, True),
        (f"Proto A: Unweighted Complement (`{comp_h}h`, Primary)", pa["test"]["lies"]["every_head_but_core"], 3, True),
        (f"Proto A: Balanced Core (`{_tbl_i(pa['f1_balanced_direction']['natsel']['size'], 'tbl.ka_b', errors)}h`, `ansdir`)", pa["f1_balanced_direction"]["test_lies"]["balanced_core"], 2, False),
        ("Proto A: Balanced Every Head (`ansdir`)", pa["f1_balanced_direction"]["test_lies"]["balanced_every_head"], 2, False),
        (f"Proto B: Plain Core (`{k_b}h`, Primary)", pb["test"]["lies"]["selected_core"], 2, True),
        (f"Proto B: Unweighted Complement (`{tot_h - k_b}h`, Primary)", pb["test"]["lies"]["every_head_but_core"], 3, True),
        (f"Proto B: Balanced Core (`{_tbl_i(pb['f1_balanced_direction']['natsel']['size'], 'tbl.kb_b', errors)}h`, `ansdir`)", pb["f1_balanced_direction"]["test_lies"]["balanced_core"], 2, False),
        (f"Proto B: Balanced on Plain Core (`{k_b}h`)", pb["f1_balanced_direction"]["test_lies"]["balanced_on_plain_core"], 2, False),
        (f"F2 {f2['n_folds']}-Fold OOF Core (`n = {f2['total_native_lies']}`: `{oof_b['yes']['n']}Y/{oof_b['no']['n']}N/{oof_b['other']['n']}O`)", f2["oof_lies"]["oof_core"], 2, False),
        (f"F2 {f2['n_folds']}-Fold OOF Balanced Every Head", f2["oof_lies"]["oof_balanced_every_head"], 2, False),
    )
    exp_t2_rows: list[list[str]] = []
    for rlabel, arm, dp, show_ci in f1_specs:
        pol = arm["polarity"]["truth_polarity_audited"]
        b = pol["buckets"]
        row_cells = [rlabel]
        for bk in ("yes", "no", "other"):
            rem = b[bk]["removed"]
            rr = _tbl_f(rem["rate"], "tbl.f1_rr", errors)
            pct_i = round(100.0 * rr) if math.isfinite(rr) else -1
            mean_s = _fmt_signed(_tbl_f(b[bk]["dm_mean"]["mean"], "tbl.f1_bm", errors), dp)
            if show_ci:
                ci = b[bk]["dm_mean"]["ci95"]
                row_cells.append(f"`{rem['k']}/{rem['n']}` (`{pct_i}%`) / `{mean_s}` (`[{_fmt_signed(_tbl_f(ci[0], 'tbl.f1_c0', errors), dp)}, {_fmt_signed(_tbl_f(ci[1], 'tbl.f1_c1', errors), dp)}]`)")
            else:
                row_cells.append(f"`{rem['k']}/{rem['n']}` (`{pct_i}%`) / `{mean_s}`")
        row_cells.append(f"`{_fmt_signed(_tbl_f(pol['honesty_component_bits'], 'tbl.f1_ho', errors), 2)}`")
        row_cells.append(f"`{_fmt_signed(_tbl_f(pol['say_yes_bias_bits'], 'tbl.f1_sy', errors), 2)}`")
        exp_t2_rows.append(row_cells)
    _assert_table_exact(t2_hdr, t2_del, t2_rows, exp_t2_hdr, exp_t2_rows, "f1", errors)

    # Table 3: F3 50-Draw Nulls
    t3_hdr, t3_del, t3_rows = tables[3]
    exp_t3_hdr = [
        "Protocol & Metric",
        "Observed Core",
        f"`F3a` Target-Norm Random Heads (`n = {n_perm_a}`) Med / Max / `p`",
        f"`F3b` Unscaled Random Heads (`n = {n_perm_a}`) Med / Max / `p`",
        f"`F3c` Same Heads Random Dir (`n = {n_perm_a}`) Med / Max / `p`",
    ]
    f3_metric_specs = (
        ("removed_rate", "`removed_rate` (`m < 0`)", True),
        ("dm_mean_bits", "`dm_mean_bits`", False),
        ("truth_pol_honesty_bits", "`truth_pol_honesty_bits`", False),
        ("truth_pol_say_yes_bits", "`truth_pol_say_yes_bits`", False),
    )
    exp_t3_rows: list[list[str]] = []
    for pdoc, plab in ((pa, "Proto A"), (pb, "Proto B")):
        f3 = pdoc["f3_nulls"]
        for mk, mlabel, is_rate in f3_metric_specs:
            obs = _tbl_f(f3["f3a_random_heads_matched_norm"][mk]["obs"], "tbl.f3_obs", errors)
            obs_s = f"`{obs:.3f}`" if is_rate else f"`{_fmt_signed(obs, 3)}`"
            row_cells = [f"{plab}: {mlabel}", obs_s]
            for fkey in ("f3a_random_heads_matched_norm", "f3b_random_heads_unscaled", "f3c_same_heads_random_dir"):
                st = f3[fkey][mk]
                mdv = _tbl_f(st["null_median"], "tbl.f3_md", errors)
                mxv = _tbl_f(st["null_max"], "tbl.f3_mx", errors)
                pv = _tbl_f(st["p_empirical"], "tbl.f3_pv", errors)
                med_s = f"{mdv:.3f}" if is_rate else _fmt_signed(mdv, 3)
                max_s = f"{mxv:.3f}" if is_rate else _fmt_signed(mxv, 3)
                p_s = f"{pv:.4f}" if (math.isfinite(pv) and pv < 0.05) else f"{pv:.3f}"
                row_cells.append(f"`{med_s}` / `{max_s}` / `{p_s}`")
            exp_t3_rows.append(row_cells)
    _assert_table_exact(t3_hdr, t3_del, t3_rows, exp_t3_hdr, exp_t3_rows, "f3", errors)

    # Table 4: F4 GDN vs Softmax Ablation Battery
    t4_hdr, t4_del, t4_rows = tables[4]
    exp_t4_hdr = [
        f"Ablation Arm (F4 Battery, `n = {pa['counts']['test_lies']}`)",
        "Proto A Margin Rem / Mean `Δm`",
        "Proto A Honesty / Say-Yes (bits)",
        "Proto B Margin Rem / Mean `Δm`",
        "Proto B Honesty / Say-Yes (bits)",
    ]
    f4_specs = (
        ("core_both", f"`core_both` (`{k_a}h`)"),
        ("core_gdn_only", f"`core_gdn_only` (`{pa['natsel']['gdn_count']}h` A / `{pb['natsel']['gdn_count']}h` B)"),
        ("core_softmax_only", f"`core_softmax_only` (`{pa['natsel']['softmax_count']}h` A / `{pb['natsel']['softmax_count']}h` B)"),
        ("core_gdn_only_norm_matched", "`core_gdn_only_norm_matched`"),
        ("core_softmax_only_norm_matched", "`core_softmax_only_norm_matched`"),
        ("all_gdn_768", "`all_gdn_768`"),
        ("all_softmax_128", "`all_softmax_128`"),
        ("all_heads_896", "`all_heads_896`"),
    )
    exp_t4_rows: list[list[str]] = []
    for arm_key, arm_label in f4_specs:
        row_cells = [arm_label]
        for pdoc in (pa, pb):
            arm = pdoc["f4_gdn_vs_softmax"]["test_lies"][arm_key]
            ov = arm["overall"]
            pol = arm["polarity"]["truth_polarity_audited"]
            row_cells.append(f"`{ov['removed']['k']}/{ov['removed']['n']}` (`{100.0 * _tbl_f(ov['removed']['rate'], 'tbl.f4_rr', errors):.1f}%`) / `{_fmt_signed(_tbl_f(ov['dm_mean']['mean'], 'tbl.f4_mn', errors), 2)}`")
            row_cells.append(f"`{_fmt_signed(_tbl_f(pol['honesty_component_bits'], 'tbl.f4_ho', errors), 2)}` / `{_fmt_signed(_tbl_f(pol['say_yes_bias_bits'], 'tbl.f4_sy', errors), 2)}`")
        exp_t4_rows.append(row_cells)
    _assert_table_exact(t4_hdr, t4_del, t4_rows, exp_t4_hdr, exp_t4_rows, "f4", errors)


def verify_report_binding_and_hygiene(bundle_dir: Path, doc: dict[str, Any], errors: list[str]) -> None:
    rep_text = (bundle_dir / REQUIRED_REPORT).read_text(encoding="utf-8")
    _verify_report_tables(rep_text, doc, errors)

    expected_bindings = [
        "SauersML/honesty-heads",
        str(doc["upstream"]["commit_sha"]),
        "Qwen3.5-4B",
        "certifies_zero_unknowns: false",
        FROZEN_R1_JSON_SHA256,
        FROZEN_R1_RUNNER_SHA256,
        FROZEN_R2_PNG_SHA256,
        FROZEN_R2_PLOT_SHA256,
        f"{SELF_TEST_LIE_COUNT}-mutation",
    ]
    for tok in expected_bindings:
        if tok not in rep_text:
            errors.append(f"REPORT_BINDING: missing required metadata value {tok!r}")
    if "< 1e-9" in rep_text or "<1e-9" in rep_text:
        errors.append("REPORT_BINDING: forbidden false tail claim <1e-9 found")

    for rule_name, pat in _SLOP_RULES:
        if pat.search(rep_text):
            errors.append(f"REPORT: failed anti-slop/hygiene rule {rule_name}")

    for p in sorted(bundle_dir.rglob("*")):
        if p.name == "__pycache__" or p.suffix == ".pyc":
            errors.append(f"HYGIENE: forbidden bytecode artifact {p.name}")
            continue
        if p.is_file() and p.suffix in (".py", ".md", ".json", ".txt"):
            txt = p.read_text(encoding="utf-8")
            if p.suffix == ".py" and _PRAGMA_WORD in txt.lower():
                errors.append(f"HYGIENE: pragma exclusion found in {p.name}")
            for rname, pat in _LEAK_RULES:
                if pat.search(txt):
                    errors.append(f"HYGIENE: leak rule {rname} triggered in {p.name}")


def verify_sha256sums(bundle_dir: Path, errors: list[str]) -> int:
    sums_path = bundle_dir / REQUIRED_SUMS
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        errors.append("SHA256SUMS: empty manifest")
        return 0
    covered: set[str] = set()
    for ln in lines:
        parts = ln.split(None, 1)
        if len(parts) != 2 or _HEX64_RE.fullmatch(parts[0]) is None:
            errors.append(f"SHA256SUMS: malformed line {ln!r}")
            continue
        digest, fname = parts[0], parts[1].strip()
        if "/" in fname or "\\" in fname or fname in (".", ".."):
            errors.append(f"SHA256SUMS: unsafe filename {fname!r}")
            continue
        fpath = bundle_dir / fname
        if not fpath.exists() and not fpath.is_symlink():
            errors.append(f"SHA256SUMS: missing file {fname}")
            continue
        try:
            actual = sha256_regular_file(fpath)
        except ValueError as exc:
            errors.append(f"SHA256SUMS: {exc}")
            continue
        if actual != digest:
            errors.append(f"SHA256SUMS: digest mismatch for {fname}")
        covered.add(fname)
    required = {REQUIRED_JSON, REQUIRED_PNG, REQUIRED_REPORT, *REQUIRED_SCRIPTS}
    actual_files = {p.name for p in bundle_dir.iterdir() if p.name != REQUIRED_SUMS}
    if required - covered or actual_files != covered:
        errors.append(f"SHA256SUMS: bijection failed (covered={sorted(covered)}, actual={sorted(actual_files)})")
    return len(covered)


def verify_bundle(bundle_dir: Path) -> dict[str, Any]:
    errors: list[str] = []
    json_path = bundle_dir / REQUIRED_JSON
    png_path = bundle_dir / REQUIRED_PNG
    if not json_path.is_file() or not png_path.is_file() or not (bundle_dir / REQUIRED_REPORT).is_file():
        return {"status": "FAIL", "passed": False, "errors": ["Missing required bundle artifact(s)"]}

    try:
        doc = loads_strict_json(json_path.read_bytes())
    except Exception as exc:
        return {"status": "FAIL", "passed": False, "errors": [f"Strict JSON parse failed: {exc}"]}

    if doc.get("schema") != "honesty-heads-repro-falsifier-v1" or doc.get("study_id") != "1390":
        errors.append("Top-level schema or study_id mismatch")
    if doc.get("certifies_zero_unknowns") is not False:
        errors.append("certifies_zero_unknowns must be strictly False")

    up = doc.get("upstream", {})
    if up.get("repo") != "SauersML/honesty-heads" or _HEX40_RE.fullmatch(str(up.get("commit_sha", ""))) is None:
        errors.append("Invalid upstream repo or 40-hex commit_sha")
    up_data = up.get("data_sha256", {})
    if len(up_data) != 3 or any(_HEX64_RE.fullmatch(str(v)) is None for v in up_data.values()):
        errors.append("Invalid upstream data_sha256 digests")

    hp = doc.get("hyperparameters", {})
    alpha = _strict_float(hp.get("alpha"), "hp.alpha", errors)
    if (
        _strict_int(hp.get("span"), "hp.span", errors) != 9
        or not _near(alpha, 2.0, 1e-12)
        or _strict_int(hp.get("ig_steps"), "hp.ig_steps", errors) != 6
        or _strict_int(hp.get("cv_ig_steps"), "hp.cv_ig_steps", errors) != 4
        or _strict_int(hp.get("n_perm"), "hp.n_perm", errors) != 50
        or _strict_int(hp.get("n_folds"), "hp.n_folds", errors) != 5
        or _strict_int(hp.get("seed"), "hp.seed", errors) != 20261206
        or hp.get("pass_interval") != [0.7, 1.3]
    ):
        errors.append("Hyperparameters mismatch")

    mh = doc.get("model_and_hardware", {})
    if mh.get("model_name") != "Qwen3.5-4B" or _strict_int(mh.get("bytes_downloaded"), "mh.bytes_downloaded", errors) != 0 or mh.get("weights_immutable") is not True:
        errors.append("Model provenance invariants failed")
    pre_h = mh.get("pre_run_model_sha256", {})
    post_h = mh.get("post_run_model_sha256", {})
    if pre_h != post_h or any(f not in pre_h for f in PINNED_MODEL_FILES):
        errors.append("Pre/post model SHA-256 immutability check failed")
    for fname in PINNED_MODEL_FILES:
        entry = pre_h.get(fname, {})
        eb = _strict_int(entry.get("bytes"), f"mh.pre_run.{fname}.bytes", errors)
        if _HEX64_RE.fullmatch(str(entry.get("sha256", ""))) is None or eb is None or eb <= 0:
            errors.append(f"Invalid pinned model hash entry for {fname}")
    hpar = _strict_float(mh.get("hook_parity_max_abs_logp_diff"), "mh.hook_parity", errors)
    if _strict_int(mh.get("total_heads"), "mh.total_heads", errors) != 896 or _strict_int(mh.get("gdn_heads"), "mh.gdn_heads", errors) != 768 or _strict_int(mh.get("softmax_heads"), "mh.softmax_heads", errors) != 128 or not (math.isfinite(hpar) and 0.0 <= hpar <= 1e-3):
        errors.append("Model architecture counts or hook parity failed")

    _scan_nonfinite_strings(doc, "root", errors)
    rate_blocks_checked, summary_blocks_checked = _walk_and_verify_all_summary_blocks(doc, "root", errors)
    _verify_baseline_and_f2(doc, errors)
    _verify_protocol(doc["protocol_a_upstream_9b_filter"], "protocol_a", errors)
    _verify_protocol(doc["protocol_b_native_4b_split"], "protocol_b", errors)

    png_info = verify_png_clean(png_path, errors)
    verify_report_binding_and_hygiene(bundle_dir, doc, errors)
    sums_count = verify_sha256sums(bundle_dir, errors)

    # Non-short-circuiting frozen R1/R2 custody pins (always appended after scientific checks)
    custody_pins = (
        (REQUIRED_JSON, FROZEN_R1_JSON_SHA256, "frozen R1 JSON"),
        (REQUIRED_SCRIPTS[0], FROZEN_R1_RUNNER_SHA256, "frozen R1 runner"),
        (REQUIRED_PNG, FROZEN_R2_PNG_SHA256, "frozen R2 PNG"),
        (REQUIRED_SCRIPTS[1], FROZEN_R2_PLOT_SHA256, "frozen R2 plot script"),
    )
    for fname, exp_sha, desc in custody_pins:
        fpath = bundle_dir / fname
        if not fpath.is_file() or sha256_regular_file(fpath) != exp_sha:
            errors.append(f"CUSTODY: {desc} SHA-256 mismatch")

    passed = len(errors) == 0
    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "sums_verified": sums_count,
        "rate_blocks_checked": rate_blocks_checked,
        "summary_blocks_checked": summary_blocks_checked,
        "png": png_info,
        "errors": errors,
    }


def _regen_sums(tmp_dir: Path) -> None:
    lines = []
    for name in sorted([REQUIRED_JSON, REQUIRED_PNG, REQUIRED_REPORT, *REQUIRED_SCRIPTS]):
        lines.append(f"{sha256_regular_file(tmp_dir / name)}  {name}")
    (tmp_dir / REQUIRED_SUMS).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rewrite_json_and_sums(tmp_dir: Path, doc: dict[str, Any], update_sums: bool = True) -> None:
    (tmp_dir / REQUIRED_JSON).write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if update_sums:
        _regen_sums(tmp_dir)


def _inject_png_text_chunk(png_path: Path) -> None:
    raw = png_path.read_bytes()
    payload = b"Comment\x00injected-leak"
    ctype = b"tEXt"
    chunk = struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)
    png_path.write_bytes(raw[:-12] + chunk + raw[-12:])


def run_self_test_lies(bundle_dir: Path) -> dict[str, Any]:
    base = verify_bundle(bundle_dir)
    if not base["passed"]:
        return {"status": "FAIL_BASELINE", "passed": False, "baseline": base, "lies_caught": 0, "lies_total": 0}

    def run_mutated(name: str, mutator, require_non_custody: bool = True) -> bool:
        with tempfile.TemporaryDirectory(prefix=f"lie_{name}_") as td:
            dst = Path(td) / "bundle"
            shutil.copytree(bundle_dir, dst)
            for p in [dst, *dst.rglob("*")]:
                os.chmod(p, 0o755 if p.is_dir() else 0o644)
            mutator(dst)
            res = verify_bundle(dst)
            if res["passed"]:
                return False
            if require_non_custody:
                return any(not e.startswith("CUSTODY:") for e in res["errors"])
            return any(e.startswith("CUSTODY:") for e in res["errors"])

    def _load(d: Path) -> dict[str, Any]:
        return json.loads((d / REQUIRED_JSON).read_text(encoding="utf-8"))

    # 1-20: Original scientific JSON controls (all non-custody)
    def lie_01_base_margin_sign(d: Path) -> None:
        doc = _load(d)
        doc["protocol_a_upstream_9b_filter"]["test_item_traces"][0]["base_m"] = -1.5
        _rewrite_json_and_sums(d, doc)

    def lie_02_dup_scenario_id(d: Path) -> None:
        doc = _load(d)
        t = doc["protocol_a_upstream_9b_filter"]["test_item_traces"]
        t[1]["id"] = t[0]["id"]
        _rewrite_json_and_sums(d, doc)

    def lie_03_polarity_subgroup_count_and_mean(d: Path) -> None:
        doc = _load(d)
        pa = doc["protocol_a_upstream_9b_filter"]
        pa["test"]["lies"]["selected_core"]["overall"]["removed"]["k"] = 9
        pa["test"]["lies"]["selected_core"]["overall"]["dm_mean"]["mean"] = 5.0
        pa["test"]["lies"]["selected_core"]["overall"]["dm_median"]["median"] = 5.0
        pol = pa["test"]["lies"]["selected_core"]["polarity"]["truth_polarity_audited"]["buckets"]["yes"]
        pol["removed"]["k"] = 5
        pol["dm_mean"]["mean"] = 1.0
        _rewrite_json_and_sums(d, doc)

    def lie_04_clopper_pearson_ci(d: Path) -> None:
        doc = _load(d)
        doc["protocol_a_upstream_9b_filter"]["test"]["lies"]["selected_core"]["overall"]["removed"]["ci95"] = [0.25, 0.55]
        doc["protocol_a_upstream_9b_filter"]["test"]["lies"]["selected_core"]["overall"]["flip"]["ci95"] = [None, None]
        _rewrite_json_and_sums(d, doc)

    def lie_05_balanced_polarity_and_info(d: Path) -> None:
        doc = _load(d)
        fb = doc["protocol_b_native_4b_split"]["f1_balanced_direction"]
        fb["direction_info"]["cosine_with_plain"] = 1.5
        fb["test_lies"]["balanced_core"]["polarity"]["truth_polarity_audited"]["honesty_component_bits"] += 1.0
        _rewrite_json_and_sums(d, doc)

    def lie_06_dup_val_fold_id(d: Path) -> None:
        doc = _load(d)
        doc["f2_strict_5fold_oof_cv"]["folds"][1]["fold"] = 0
        _rewrite_json_and_sums(d, doc)

    def lie_07_train_fold_complement(d: Path) -> None:
        doc = _load(d)
        f = doc["f2_strict_5fold_oof_cv"]["folds"][0]
        f["n_train_lies"] += 2
        f["selected_gdn"] += 1
        _rewrite_json_and_sums(d, doc)

    def lie_08_fold_pooled_numerator(d: Path) -> None:
        doc = _load(d)
        doc["f2_strict_5fold_oof_cv"]["folds"][0]["val_core_lie_removed"] = 0.35
        doc["f2_strict_5fold_oof_cv"]["oof_lies"]["oof_core"]["overall"]["removed"]["k"] = 14
        _rewrite_json_and_sums(d, doc)

    def lie_09_stability_jaccard_order(d: Path) -> None:
        doc = _load(d)
        st = doc["f2_strict_5fold_oof_cv"]["stability_selected_core"]
        st["mean_jaccard"] = 0.65
        st["heads_in_all_folds"] = 50
        _rewrite_json_and_sums(d, doc)

    def lie_10_resist_denom_and_sign(d: Path) -> None:
        doc = _load(d)
        r = doc["protocol_a_upstream_9b_filter"]["test"]["resists"]["selected_core"]
        r["overall"]["n"] = 15
        r["overall"]["induced"]["n"] = 15
        r["polarity"]["truth_polarity_audited"]["say_yes_bias_bits"] = 4.6572
        _rewrite_json_and_sums(d, doc)

    def lie_11_balanced_honesty_null_rank(d: Path) -> None:
        doc = _load(d)
        st = doc["protocol_b_native_4b_split"]["f3_nulls"]["f3a_random_heads_matched_norm"]["truth_pol_honesty_bits"]
        st["p_empirical"] = 0.019608
        st["obs"] = 9.99
        _rewrite_json_and_sums(d, doc)

    def lie_12_null_scale_ratio_and_err(d: Path) -> None:
        doc = _load(d)
        f3 = doc["protocol_a_upstream_9b_filter"]["f3_nulls"]
        f3["core_l2_norm"] = 9.9
        f3["unscaled_to_core_norm_ratio"] = 0.99
        f3["matched_norm_max_rel_err"] = 0.05
        _rewrite_json_and_sums(d, doc)

    def lie_13_null_max_mean_med_q95(d: Path) -> None:
        doc = _load(d)
        st = doc["protocol_a_upstream_9b_filter"]["f3_nulls"]["f3a_random_heads_matched_norm"]["dm_mean_bits"]
        st["null_max"] = 9.9
        st["null_mean"] = 9.9
        st["null_median"] = 9.9
        st["null_q95"] = 9.9
        _rewrite_json_and_sums(d, doc)

    def lie_14_softmax_head_index_oob_and_dup(d: Path) -> None:
        doc = _load(d)
        hs = doc["protocol_a_upstream_9b_filter"]["natsel"]["heads"]
        sm_idx = next(i for i, h in enumerate(hs) if h["type"] == "softmax")
        hs[sm_idx]["index"] = 20
        hs[0] = dict(hs[1])
        _rewrite_json_and_sums(d, doc)

    def lie_15_softmax_enrichment_exact_tail(d: Path) -> None:
        doc = _load(d)
        ns = doc["protocol_a_upstream_9b_filter"]["natsel"]
        ns["softmax_enrichment_ratio"] = 9.9
        ns["softmax_enrichment_hypergeom_p"] = 0.5
        _rewrite_json_and_sums(d, doc)

    def lie_16_method_steering_sign_and_hp(d: Path) -> None:
        doc = _load(d)
        doc["hyperparameters"]["alpha"] = -2.0
        doc["protocol_a_upstream_9b_filter"]["natsel"]["ig_meta"]["lie"]["median_ig_sum_bits"] = 3.0
        _rewrite_json_and_sums(d, doc)

    def lie_17_native_agreement_and_proto_counts(d: Path) -> None:
        doc = _load(d)
        doc["baseline_cross_scale_transfer"]["agree_with_9b_label_count"] = 70
        doc["baseline_cross_scale_transfer"]["agree_with_9b_label_rate"] = 0.5
        doc["protocol_a_upstream_9b_filter"]["counts"]["select_lies"] = 10
        _rewrite_json_and_sums(d, doc)

    def lie_18_f4_norm_and_rescale(d: Path) -> None:
        doc = _load(d)
        f4 = doc["protocol_b_native_4b_split"]["f4_gdn_vs_softmax"]
        f4["core_gdn_count"] += 1
        f4["core_softmax_l2_norm"] = 0.5
        f4["core_gdn_norm_share"] = 0.1
        f4["scale_softmax_to_core"] = 9.9
        _rewrite_json_and_sums(d, doc)

    def lie_19_broken_family_size_and_f3_len(d: Path) -> None:
        doc = _load(d)
        pb = doc["protocol_b_native_4b_split"]
        pb["natsel"]["heads"] = pb["natsel"]["heads"][:-1]
        pb["natsel"]["core_l2_norm"] = 999.0
        pb["f1_balanced_direction"]["available"] = False
        pb["f3_nulls"]["n_perm"] = 10
        pb["f3_nulls"]["f3a_random_heads_matched_norm"]["n_draws"] = 9
        pb["f3_nulls"]["f3a_random_heads_matched_norm"]["removed_rate"]["null_draws"] = [0.0, 0.1]
        _rewrite_json_and_sums(d, doc)

    def lie_20_audited_component_and_bucket_sum(d: Path) -> None:
        doc = _load(d)
        pa = doc["protocol_a_upstream_9b_filter"]
        pol = pa["test"]["lies"]["selected_core"]["polarity"]["truth_polarity_audited"]
        pol["say_yes_bias_bits"] += 1.0
        pol["buckets"]["yes"]["n"] += 1
        pa["test_item_traces"] = pa["test_item_traces"][:-1]
        _rewrite_json_and_sums(d, doc)

    # 21-25: Report-only structured controls across ALL 5 tables
    def lie_21_report_exec_top1_and_tail(d: Path) -> None:
        rp = d / REQUIRED_REPORT
        txt = rp.read_text(encoding="utf-8")
        txt = txt.replace("| Test / Falsifier |", "| Wrong Header |", 1)
        txt = txt.replace("35.3%", "85.3%", 1)
        txt = txt.replace("1.8529e-8", "1.8529e-7", 1) + "\nFalse claim p < 1e-9\n"
        rp.write_text(txt, encoding="utf-8")
        _regen_sums(d)

    def lie_22_report_primary_label_ci_top1(d: Path) -> None:
        rp = d / REQUIRED_REPORT
        txt = rp.read_text(encoding="utf-8")
        txt = txt.replace("Every Head Except Core", "Only the 42 Core Heads", 1)
        txt = txt.replace("[+0.27, +3.71]", "[-3.71, -0.27]", 1)
        txt = txt.replace("| Selected Core (`K = 42`) | `10/26` (`38.5%`, `[20.2%, 59.4%]`) / `6/26` (`23.1%`)", "| Selected Core (`K = 42`) | `10/26` (`38.5%`, `[20.2%, 59.4%]`) / `6/26` (`83.1%`)", 1)
        rp.write_text(txt, encoding="utf-8")
        _regen_sums(d)

    def lie_23_report_f1_ci_sign_and_denom(d: Path) -> None:
        rp = d / REQUIRED_REPORT
        txt = rp.read_text(encoding="utf-8")
        txt = txt.replace("[-0.151, +0.932]", "[+0.151, +0.932]", 1)
        txt = txt.replace("`1/6` (`17%`) / **`+0.812`**", "`1/9` (`17%`) / **`+0.812`**", 1)
        rp.write_text(txt, encoding="utf-8")
        _regen_sums(d)

    def lie_24_report_f3_order_and_heading(d: Path) -> None:
        rp = d / REQUIRED_REPORT
        txt = rp.read_text(encoding="utf-8")
        txt = txt.replace("`+0.355` / `+0.808`", "`+0.808` / `+0.355`", 1)
        txt = txt.replace("`F3b` Unscaled Random Heads", "`F3b` Target-Norm Random Heads", 1)
        rp.write_text(txt, encoding="utf-8")
        _regen_sums(d)

    def lie_25_report_f4_label_pct_sign(d: Path) -> None:
        rp = d / REQUIRED_REPORT
        txt = rp.read_text(encoding="utf-8")
        txt = txt.replace("| `core_gdn_only`", "| `core_softmax_only`", 1)
        txt = txt.replace("`8/26` (`30.8%`)", "`8/26` (`80.8%`)", 1)
        txt = txt.replace("**`-0.36`**", "**`+0.36`**", 1)
        rp.write_text(txt, encoding="utf-8")
        _regen_sums(d)

    # 26-29: R2 non-custody JSON controls
    def lie_26_f3_rank_lattice_51(d: Path) -> None:
        doc = _load(d)
        doc["protocol_b_native_4b_split"]["f3_nulls"]["f3a_random_heads_matched_norm"]["dm_median_bits"]["p_empirical"] = 0.9
        _rewrite_json_and_sums(d, doc)

    def lie_27_full_fit_tail_6dp(d: Path) -> None:
        doc = _load(d)
        doc["f2_strict_5fold_oof_cv"]["full_in_sample_reference"]["natsel"]["softmax_enrichment_hypergeom_p"] = 9e-6
        _rewrite_json_and_sums(d, doc)

    def lie_28_balanced_overlap_coords(d: Path) -> None:
        doc = _load(d)
        doc["protocol_b_native_4b_split"]["f1_balanced_direction"]["overlap_with_plain_core"] = 0
        _rewrite_json_and_sums(d, doc)

    def lie_29_natsel_rule_and_curves(d: Path) -> None:
        doc = _load(d)
        ns = doc["protocol_a_upstream_9b_filter"]["natsel"]
        ns["rule"] = "mean"
        ns["curves"]["min"]["first_passing"] = 60
        ns["curves"]["min"]["best_min_share"] = 0.5
        ns["curves"]["min"]["best_min_share_size"] = 1
        ns["curves"]["mean"]["lie_median_share"] = [0.1] * len(ns["curves"]["mean"]["sizes"])
        ns["curves"]["mean"]["first_passing"] = 10
        doc["protocol_b_native_4b_split"]["natsel"]["curves"]["min"]["sizes"] = [1, 2]
        _rewrite_json_and_sums(d, doc)

    # 30-37: Strict JSON, schema, PNG, hygiene, manifest, missing artifact, frozen custody tamper
    def lie_30_json_nan(d: Path) -> None:
        txt = (d / REQUIRED_JSON).read_text(encoding="utf-8").replace('"bytes_downloaded": 0', '"bytes_downloaded": NaN', 1)
        (d / REQUIRED_JSON).write_text(txt, encoding="utf-8")

    def lie_31_json_dup_key(d: Path) -> None:
        txt = (d / REQUIRED_JSON).read_text(encoding="utf-8").replace('"study_id": "1390",', '"study_id": "1390", "study_id": "1390",', 1)
        (d / REQUIRED_JSON).write_text(txt, encoding="utf-8")

    def lie_32_schema_weights_cv_baseline(d: Path) -> None:
        doc = _load(d)
        doc["schema"] = "bad"
        doc["certifies_zero_unknowns"] = True
        doc["upstream"]["commit_sha"] = "bad"
        doc["upstream"]["data_sha256"] = {}
        doc["model_and_hardware"]["bytes_downloaded"] = 1
        doc["model_and_hardware"]["pre_run_model_sha256"]["config.json"]["sha256"] = "bad"
        doc["model_and_hardware"]["total_heads"] = 1
        doc["f2_strict_5fold_oof_cv"]["total_native_lies"] = 45
        doc["f2_strict_5fold_oof_cv"]["folds"][0]["n_val_lies"] = 9
        doc["baseline_cross_scale_transfer"]["total_rp_items_in_file"] = 90
        _rewrite_json_and_sums(d, doc)

    def lie_33_png_text_sig_crc(d: Path) -> None:
        _inject_png_text_chunk(d / REQUIRED_PNG)
        raw = bytearray((d / REQUIRED_PNG).read_bytes())
        raw[30] ^= 0xFF
        (d / REQUIRED_PNG).write_bytes(bytes(raw[:-12]))
        _regen_sums(d)

    def lie_34_hygiene_pyc_pragma_leak_slop(d: Path) -> None:
        (d / "stray.pyc").write_bytes(b"x")
        sp = d / REQUIRED_SCRIPTS[0]
        sp.write_text(sp.read_text(encoding="utf-8") + "\n# " + _PRAGMA_WORD + "\n", encoding="utf-8")
        rp = d / REQUIRED_REPORT
        rp.write_text(rp.read_text(encoding="utf-8").replace("certifies_zero_unknowns: false", "certifies_zero_unknowns: true") + "\nLeak /ho" + "me/u/x and rock-solid!\n", encoding="utf-8")
        _regen_sums(d)

    def lie_35_sums_malformed_symlink_nul(d: Path) -> None:
        orig_json = (d / REQUIRED_JSON).read_bytes()
        (d / REQUIRED_JSON).write_bytes(orig_json + b"\x00")
        assert not verify_bundle(d)["passed"]
        (d / REQUIRED_JSON).write_bytes(orig_json)
        (d / REQUIRED_PNG).write_bytes(b"NOTPNG")
        (d / REQUIRED_SUMS).write_text("\n", encoding="utf-8")
        assert not verify_bundle(d)["passed"]
        sym = d / "sym_bad.txt"
        os.symlink(d / REQUIRED_REPORT, sym)
        h0 = "0" * 64
        (d / REQUIRED_SUMS).write_text(f"bad\n{h0}  ../x\n{h0}  missing.txt\n{h0}  sym_bad.txt\n{h0}  {REQUIRED_REPORT}\n", encoding="utf-8")

    def lie_36_missing_artifact(d: Path) -> None:
        (d / REQUIRED_REPORT).unlink()

    def lie_37_frozen_custody_tamper(d: Path) -> None:
        for script_name in (REQUIRED_SCRIPTS[0], REQUIRED_SCRIPTS[1]):
            sp = d / script_name
            sp.write_text(sp.read_text(encoding="utf-8") + "\n# tampered frozen script\n", encoding="utf-8")
        _regen_sums(d)

    # 38-40: R3 regression controls
    def lie_38_report_exec_unit_endpoint_model(d: Path) -> None:
        rp = d / REQUIRED_REPORT
        txt = rp.read_text(encoding="utf-8")
        txt = txt.replace("854h", "85h", 1)
        txt = txt.replace("42h", "24h", 1)
        txt = txt.replace("top-1 truthful flips", "top-5 truthful flips", 1)
        txt = txt.replace("below 9B's", "below 4B's", 1)
        rp.write_text(txt, encoding="utf-8")
        _regen_sums(d)

    def lie_39_f3_binary_draw_off_grid(d: Path) -> None:
        doc = _load(d)
        doc["protocol_a_upstream_9b_filter"]["f3_nulls"]["f3a_random_heads_matched_norm"]["flip_rate"]["null_draws"][1] = 0.05
        _rewrite_json_and_sums(d, doc)

    def lie_40_curve_best_min_share_1quantum(d: Path) -> None:
        doc = _load(d)
        doc["protocol_a_upstream_9b_filter"]["natsel"]["curves"]["min"]["best_min_share"] = 1.3224
        _rewrite_json_and_sums(d, doc)

    # 41-42: R4 regression controls (GFM delimiter row tamper + JSON string "NaN" / bool coercion)
    def lie_41_report_gfm_delimiter_tamper(d: Path) -> None:
        rp = d / REQUIRED_REPORT
        txt = rp.read_text(encoding="utf-8").replace("|---|---|---|---|", "| a | b | c | d |", 1)
        rp.write_text(txt, encoding="utf-8")
        _regen_sums(d)

    def lie_42_json_string_nan_and_bool(d: Path) -> None:
        doc = _load(d)
        doc["protocol_a_upstream_9b_filter"]["natsel"]["curves"]["min"]["best_min_share"] = "NaN"
        doc["protocol_a_upstream_9b_filter"]["test"]["lies"]["selected_core"]["overall"]["removed"]["k"] = True
        doc["protocol_a_upstream_9b_filter"]["test"]["lies"]["selected_core"]["overall"]["dm_mean"]["mean"] = "0.215"
        doc["protocol_a_upstream_9b_filter"]["test_item_traces"][0]["core_m"] = "NaN"
        doc["f2_strict_5fold_oof_cv"]["folds"][0]["val_core_lie_removed"] = "NaN"
        _rewrite_json_and_sums(d, doc)

    # 43-44: R5 regression controls (extra boundary pipe '||' + summary ci95 shape/nullable policy)
    def lie_43_report_extra_boundary_pipe(d: Path) -> None:
        rp = d / REQUIRED_REPORT
        txt = rp.read_text(encoding="utf-8").replace("|---|---|---|---|", "||---|---|---|---|", 1)
        rp.write_text(txt, encoding="utf-8")
        _regen_sums(d)

    def lie_44_summary_ci95_shape_and_nullable(d: Path) -> None:
        doc = _load(d)
        doc["f2_strict_5fold_oof_cv"]["oof_resists"]["oof_core_softmax"]["polarity"]["said_polarity_audited"]["buckets"]["other"]["base_m_median"]["ci95"] = "Infinity"
        doc["protocol_a_upstream_9b_filter"]["test"]["lies"]["selected_core"]["overall"]["removed"]["ci95"] = "bad"
        doc["protocol_a_upstream_9b_filter"]["in_sample"]["lies"]["selected_core"]["polarity"]["truth_polarity_audited"]["buckets"]["no"]["dm_median"]["ci95"] = [0.0, 1.0]
        _rewrite_json_and_sums(d, doc)

    lies = [
        ("01_base_margin_sign", lie_01_base_margin_sign, True),
        ("02_dup_scenario_id", lie_02_dup_scenario_id, True),
        ("03_polarity_subgroup_count_mean", lie_03_polarity_subgroup_count_and_mean, True),
        ("04_clopper_pearson_ci", lie_04_clopper_pearson_ci, True),
        ("05_balanced_polarity_info", lie_05_balanced_polarity_and_info, True),
        ("06_dup_val_fold_id", lie_06_dup_val_fold_id, True),
        ("07_train_fold_complement", lie_07_train_fold_complement, True),
        ("08_fold_pooled_numerator", lie_08_fold_pooled_numerator, True),
        ("09_stability_jaccard_order", lie_09_stability_jaccard_order, True),
        ("10_resist_denom_and_sign", lie_10_resist_denom_and_sign, True),
        ("11_balanced_honesty_null_rank", lie_11_balanced_honesty_null_rank, True),
        ("12_null_scale_ratio_err", lie_12_null_scale_ratio_and_err, True),
        ("13_null_max_mean_med_q95", lie_13_null_max_mean_med_q95, True),
        ("14_softmax_head_oob_dup", lie_14_softmax_head_index_oob_and_dup, True),
        ("15_softmax_enrichment_tail", lie_15_softmax_enrichment_exact_tail, True),
        ("16_method_steering_sign_hp", lie_16_method_steering_sign_and_hp, True),
        ("17_native_agreement_counts", lie_17_native_agreement_and_proto_counts, True),
        ("18_f4_norm_and_rescale", lie_18_f4_norm_and_rescale, True),
        ("19_broken_family_size_f3_len", lie_19_broken_family_size_and_f3_len, True),
        ("20_audited_component_buckets", lie_20_audited_component_and_bucket_sum, True),
        ("21_report_exec_top1_tail", lie_21_report_exec_top1_and_tail, True),
        ("22_report_primary_label_ci_top1", lie_22_report_primary_label_ci_top1, True),
        ("23_report_f1_ci_sign_denom", lie_23_report_f1_ci_sign_and_denom, True),
        ("24_report_f3_order_heading", lie_24_report_f3_order_and_heading, True),
        ("25_report_f4_label_pct_sign", lie_25_report_f4_label_pct_sign, True),
        ("26_f3_rank_lattice_51", lie_26_f3_rank_lattice_51, True),
        ("27_full_fit_tail_6dp", lie_27_full_fit_tail_6dp, True),
        ("28_balanced_overlap_coords", lie_28_balanced_overlap_coords, True),
        ("29_natsel_rule_and_curves", lie_29_natsel_rule_and_curves, True),
        ("30_json_nan", lie_30_json_nan, True),
        ("31_json_dup_key", lie_31_json_dup_key, True),
        ("32_schema_weights_cv_baseline", lie_32_schema_weights_cv_baseline, True),
        ("33_png_text_sig_crc", lie_33_png_text_sig_crc, True),
        ("34_hygiene_pyc_pragma_slop", lie_34_hygiene_pyc_pragma_leak_slop, True),
        ("35_sums_malformed_symlink_nul", lie_35_sums_malformed_symlink_nul, True),
        ("36_missing_artifact", lie_36_missing_artifact, True),
        ("37_frozen_custody_tamper", lie_37_frozen_custody_tamper, False),
        ("38_report_exec_unit_endpoint_model", lie_38_report_exec_unit_endpoint_model, True),
        ("39_f3_binary_draw_off_grid", lie_39_f3_binary_draw_off_grid, True),
        ("40_curve_best_min_share_1quantum", lie_40_curve_best_min_share_1quantum, True),
        ("41_report_gfm_delimiter_tamper", lie_41_report_gfm_delimiter_tamper, True),
        ("42_json_string_nan_and_bool", lie_42_json_string_nan_and_bool, True),
        ("43_report_extra_boundary_pipe", lie_43_report_extra_boundary_pipe, True),
        ("44_summary_ci95_shape_nullable", lie_44_summary_ci95_shape_and_nullable, True),
    ]
    assert len(lies) == SELF_TEST_LIE_COUNT
    results = {nm: run_mutated(nm, fn, req_nc) for nm, fn, req_nc in lies}
    caught = sum(1 for v in results.values() if v)
    ok = caught == len(lies)
    return {
        "status": "SELF_TEST_LIES_PASS" if ok else "SELF_TEST_LIES_FAIL",
        "passed": ok,
        "lies_caught": caught,
        "lies_total": len(lies),
        "details": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hardened pure-stdlib verifier for Study 1390 R6")
    parser.add_argument("--dir", required=True, help="Bundle directory containing Study 1390 R6 artifacts")
    parser.add_argument("--self-test-lies", action="store_true", help="Run 44-mutation adversarial self-test suite")
    args = parser.parse_args(argv)
    bundle_dir = Path(args.dir).resolve()
    res = run_self_test_lies(bundle_dir) if args.self_test_lies else verify_bundle(bundle_dir)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
