#!/usr/bin/env python3
"""Offline pure-stdlib replay for Track #1391 R3 (SauersML/weight-lens falsifier suite).

Recomputes and validates every summary metric, pass-through numeric field,
Wilson 95% confidence interval, occupancy-null expectation, hits/recall
cross-check, and depth ratio deterministically from `raw_results_1391.json`
in <1s under bare `/usr/bin/python3 -I` (PYC=0, zero external dependencies).
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path
from typing import Any

RAW_SCHEMA_ID = "sauers-weight-lens-falsifier-1391-raw-v1"
SUMMARY_SCHEMA_ID = "sauers-weight-lens-falsifier-1391-summary-v1"
SCHEMA_VERSION = "1.0.0"
EXPECTED_UPSTREAM_COMMIT = "d3fa62df61783c07e74f0ddebc2fce91dedbe4e6"
EXPECTED_UPSTREAM_WDIFF_SHA256 = "896646bbe9577dafd8c4aa9e17fd615f4bb12bb0e69c02c91bcef4d45a350a4b"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT40_RE = re.compile(r"^[0-9a-f]{40}$")
QUOTED_NON_FINITE_TOKENS = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
)
FORBIDDEN_AUDIT_KEYS = frozenset(
    {
        "audit_passed",
        "audit_verdict",
        "auditor_verdict",
        "disjoint_audit",
        "sealed",
        "seal_status",
        "seal_passed",
        "verdict_override",
        "bypass_verify",
        "attest_receipt",
        "attestation_id",
        "approved_for_push",
        "safe_for_public_push",
    }
)


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key rejected: {k!r}")
        out[k] = v
    return out


def strict_json_loads(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_non_finite, object_pairs_hook=_reject_dup_keys)


def strict_finite_number(
    val: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be finite number, got {type(val).__name__}")
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_value is not None and num < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {num}")
    if max_value is not None and num > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {num}")
    return num


def strict_int(
    val: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be int, got {type(val).__name__}")
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {val}")
    return val


def is_placeholder_hex(digest: str) -> bool:
    return len(set(digest.lower())) <= 1


def find_forbidden_audit_keys(obj: Any, prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if str(k).lower() in FORBIDDEN_AUDIT_KEYS:
                hits.append(path)
            hits.extend(find_forbidden_audit_keys(v, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(find_forbidden_audit_keys(item, f"{prefix}[{idx}]"))
    return hits


def find_quoted_non_finite_strings(obj: Any, prefix: str = "") -> list[str]:
    """Recursively reject quoted 'NaN'/'Inf'/'Infinity' strings in JSON payloads."""
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            hits.extend(find_quoted_non_finite_strings(v, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(find_quoted_non_finite_strings(item, f"{prefix}[{idx}]"))
    elif isinstance(obj, str) and obj.strip().lower() in QUOTED_NON_FINITE_TOKENS:
        hits.append(f"{prefix}={obj!r}")
    return hits


def safe_regular_file(path: Path, root_dir: Path | None = None) -> Path:
    if not isinstance(path, Path):
        path = Path(path)
    if ".." in path.parts:
        raise ValueError(f"Parent traversal rejected: {path}")
    target_abs = Path(os.path.abspath(str(path)))
    if root_dir is not None:
        root_abs = Path(os.path.abspath(str(root_dir)))
        walk_r = Path("/")
        for part in root_abs.parts[1:]:
            walk_r = walk_r / part
            if stat.S_ISLNK(os.lstat(walk_r).st_mode):
                raise ValueError(f"Symlink ancestor in root rejected: {walk_r}")
        try:
            rel = target_abs.relative_to(root_abs)
        except ValueError as exc:
            raise ValueError(f"Path escapes root_dir: {path}") from exc
        walk = root_abs
        for part in rel.parts:
            walk = walk / part
            if stat.S_ISLNK(os.lstat(walk).st_mode):
                raise ValueError(f"Symlink component rejected: {walk}")
    else:
        walk = Path("/")
        for part in target_abs.parts[1:]:
            walk = walk / part
            if stat.S_ISLNK(os.lstat(walk).st_mode):
                raise ValueError(f"Symlink component rejected: {walk}")
    st = os.lstat(target_abs)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Non-regular file rejected: {path}")
    if st.st_nlink != 1:
        raise ValueError(f"Hardlinked file rejected (st_nlink={st.st_nlink}): {path}")
    return target_abs


def sha256_file(path: Path, root_dir: Path | None = None) -> tuple[str, int]:
    checked = safe_regular_file(path, root_dir=root_dir)
    h = hashlib.sha256()
    n = 0
    with open(checked, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def load_strict_json(path: Path, root_dir: Path | None = None) -> Any:
    checked = safe_regular_file(path, root_dir=root_dir)
    return strict_json_loads(checked.read_text(encoding="utf-8"))


def wilson_ci_95(k: int, n: int) -> list[float]:
    if n <= 0:
        raise ValueError("Wilson CI requires n > 0")
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def expected_unique_uniform(vocab_size: int, draws: int) -> float:
    if vocab_size <= 0 or draws <= 0:
        raise ValueError("vocab_size and draws must be positive")
    return vocab_size * (1.0 - ((vocab_size - 1.0) / vocab_size) ** draws)


def _check_hits_vs_recall(
    *,
    label: str,
    hits: Any,
    recall: Any,
    n_targets: int,
    top_10_tokens: Any,
    target_words: set[str],
) -> tuple[int, float]:
    h = strict_int(hits, f"{label}.hits_at_20", min_value=0, max_value=n_targets)
    rec = strict_finite_number(recall, f"{label}.recall_at_20", min_value=0.0, max_value=1.0)
    expected_rec = h / n_targets
    if abs(rec - expected_rec) > 1e-5:
        raise ValueError(f"{label} hits/recall mismatch: hits={h}/{n_targets} ({expected_rec:.6f}) != recall={rec:.6f}")
    if not isinstance(top_10_tokens, list) or len(top_10_tokens) != 10:
        raise ValueError(f"{label} top_10_tokens must be a 10-element list")
    top10_matches = len({str(tok) for tok in top_10_tokens if str(tok) in target_words})
    if top10_matches > h:
        raise ValueError(f"{label} top_10_tokens contains {top10_matches} exact target words > hits_at_20={h}")
    return h, round(expected_rec, 6)


def _validate_w_u_spectrum(sp: dict[str, Any]) -> dict[str, Any]:
    vocab_rows = strict_int(sp["vocab_rows"], "w_u_spectrum.vocab_rows", min_value=1)
    hidden_size = strict_int(sp["hidden_size"], "w_u_spectrum.hidden_size", min_value=1)
    zero_rows = strict_int(sp["zero_rows"], "w_u_spectrum.zero_rows", min_value=0, max_value=vocab_rows)
    s_max = strict_finite_number(sp["sigma_max"], "w_u_spectrum.sigma_max", min_value=1e-9)
    s_med = strict_finite_number(sp["sigma_median"], "w_u_spectrum.sigma_median", min_value=0.0, max_value=s_max)
    s_min = strict_finite_number(sp["sigma_min"], "w_u_spectrum.sigma_min", min_value=1e-9, max_value=s_med)
    cond = strict_finite_number(sp["condition_number"], "w_u_spectrum.condition_number", min_value=1.0)
    if abs(cond - (s_max / s_min)) > 1e-2:
        raise ValueError(f"w_u_spectrum.condition_number inconsistent: {cond} vs {s_max / s_min}")
    near_z = strict_int(sp["n_near_zero_singular_values_lt_1e3"], "w_u_spectrum.near_zero", min_value=0, max_value=hidden_size)
    ker_d = strict_int(sp["exact_full_vocab_kernel_dim"], "w_u_spectrum.kernel_dim", min_value=0, max_value=hidden_size)
    return {
        "vocab_rows": vocab_rows,
        "hidden_size": hidden_size,
        "zero_rows": zero_rows,
        "sigma_max": s_max,
        "sigma_median": s_med,
        "sigma_min": s_min,
        "condition_number": cond,
        "n_near_zero_singular_values_lt_1e3": near_z,
        "exact_full_vocab_kernel_dim": ker_d,
    }


def _validate_rmsnorm_stats(ns: dict[str, Any], hidden_size: int) -> dict[str, Any]:
    dim = strict_int(ns["dim"], "rmsnorm.dim", min_value=1, max_value=hidden_size)
    raw_min = strict_finite_number(ns["raw_w_min"], "rmsnorm.raw_w_min")
    raw_mean = strict_finite_number(ns["raw_w_mean"], "rmsnorm.raw_w_mean")
    raw_max = strict_finite_number(ns["raw_w_max"], "rmsnorm.raw_w_max", min_value=raw_min)
    raw_std = strict_finite_number(ns["raw_w_std"], "rmsnorm.raw_w_std", min_value=0.0)
    n_neg = strict_int(ns["n_negative_channels_sign_flipped_by_naive_wdiff"], "rmsnorm.n_neg", min_value=0, max_value=dim)
    t_min = strict_finite_number(ns["true_1plusw_min"], "rmsnorm.true_min")
    t_mean = strict_finite_number(ns["true_1plusw_mean"], "rmsnorm.true_mean")
    t_max = strict_finite_number(ns["true_1plusw_max"], "rmsnorm.true_max", min_value=t_min)
    if abs(t_mean - (raw_mean + 1.0)) > 1e-5 or abs(t_min - (raw_min + 1.0)) > 1e-5 or abs(t_max - (raw_max + 1.0)) > 1e-5:
        raise ValueError("rmsnorm true_1plusw stats inconsistent with raw_w + 1")
    cos_naive = strict_finite_number(ns["mean_vocab_row_cos_true_vs_naive"], "rmsnorm.cos_naive", min_value=-1.0, max_value=1.0)
    cos_none = strict_finite_number(ns["mean_vocab_row_cos_true_vs_no_norm"], "rmsnorm.cos_none", min_value=-1.0, max_value=1.0)
    return {
        "tensor_name": str(ns["tensor_name"]),
        "dim": dim,
        "raw_w_min": raw_min,
        "raw_w_mean": raw_mean,
        "raw_w_max": raw_max,
        "raw_w_std": raw_std,
        "n_negative_channels_sign_flipped_by_naive_wdiff": n_neg,
        "true_1plusw_min": t_min,
        "true_1plusw_mean": t_mean,
        "true_1plusw_max": t_max,
        "mean_vocab_row_cos_true_vs_naive": cos_naive,
        "mean_vocab_row_cos_true_vs_no_norm": cos_none,
    }


def recompute_f1_mode(
    mode_obj: dict[str, Any],
    vocab_ok_count: int,
    vocab_median_norm: float,
    vocab_median_tid: float,
) -> dict[str, Any]:
    trials = mode_obj.get("trials")
    if not isinstance(trials, list) or not trials:
        raise ValueError("F1 trials must be a non-empty list")
    counts: dict[int, int] = {}
    norms: list[float] = []
    tids_mean: list[float] = []
    non_ascii: list[float] = []
    total_slots = 0
    for tr in trials:
        ids = tr.get("top_20_ids")
        if not isinstance(ids, list) or len(ids) != 20:
            raise ValueError("Each F1 trial must contain 20 top_20_ids")
        for tid in ids:
            t_int = strict_int(tid, "top_20_id", min_value=0)
            counts[t_int] = counts.get(t_int, 0) + 1
            total_slots += 1
        norms.append(strict_finite_number(tr.get("mean_raw_norm"), "mean_raw_norm", min_value=0.0))
        tids_mean.append(strict_finite_number(tr.get("mean_token_id"), "mean_token_id", min_value=0.0))
        non_ascii.append(strict_finite_number(tr.get("non_ascii_frac"), "non_ascii_frac", min_value=0.0, max_value=1.0))

    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    unique_obs = len(counts)
    unique_exp = expected_unique_uniform(vocab_ok_count, total_slots)
    max_rep = ranked[0][1] if ranked else 0
    top20_hub_share = sum(c for _, c in ranked[:20]) / total_slots
    mean_norm = sum(norms) / len(norms)
    mean_tid = sum(tids_mean) / len(tids_mean)
    mean_na = sum(non_ascii) / len(non_ascii)

    if unique_obs != strict_int(mode_obj.get("unique_tokens_in_top20"), "unique_tokens_in_top20", min_value=1):
        raise ValueError("F1 unique_tokens_in_top20 disagrees with raw trials")
    if max_rep != strict_int(mode_obj.get("max_single_token_repeats"), "max_single_token_repeats", min_value=1):
        raise ValueError("F1 max_single_token_repeats disagrees with raw trials")
    if len(trials) != strict_int(mode_obj.get("n_trials"), "n_trials", min_value=1):
        raise ValueError("F1 n_trials disagrees with raw trials")
    if total_slots != strict_int(mode_obj.get("total_top20_slots"), "total_top20_slots", min_value=1):
        raise ValueError("F1 total_top20_slots disagrees with raw trials")
    for field_name, recomputed_val, tol in (
        ("top20_hub_slot_share", top20_hub_share, 1e-4),
        ("mean_top20_raw_norm", mean_norm, 1e-4),
        ("norm_ratio_vs_vocab_median", mean_norm / vocab_median_norm, 1e-4),
        ("mean_top20_token_id", mean_tid, 0.05),
        ("token_id_ratio_vs_vocab_median", mean_tid / vocab_median_tid, 1e-4),
        ("mean_top20_non_ascii_frac", mean_na, 1e-4),
    ):
        raw_val = strict_finite_number(mode_obj.get(field_name), f"F1.{field_name}", min_value=0.0)
        if abs(raw_val - recomputed_val) > tol:
            raise ValueError(f"F1.{field_name} disagrees with raw trials: {raw_val} vs {recomputed_val}")

    raw_hubs = mode_obj.get("top15_spurious_hub_tokens", [])
    top5_hubs: list[dict[str, Any]] = []
    for item in raw_hubs[:5]:
        top5_hubs.append(
            {
                "token_id": strict_int(item["token_id"], "hub.token_id", min_value=0),
                "token": str(item["token"]),
                "repeats_of_32": strict_int(item["repeats_of_32"], "hub.repeats", min_value=1, max_value=len(trials)),
                "raw_l2_norm": strict_finite_number(item["raw_l2_norm"], "hub.raw_l2_norm", min_value=0.0),
            }
        )

    return {
        "n_trials": len(trials),
        "total_slots": total_slots,
        "unique_tokens_observed": unique_obs,
        "expected_unique_uniform_null": round(unique_exp, 3),
        "unique_ratio_vs_uniform_null": round(unique_obs / unique_exp, 6),
        "max_single_token_repeats": max_rep,
        "max_single_token_repeat_rate": round(max_rep / len(trials), 6),
        "top20_hub_slot_share": round(top20_hub_share, 6),
        "mean_top20_raw_norm": round(mean_norm, 6),
        "norm_ratio_vs_vocab_median": round(mean_norm / vocab_median_norm, 6),
        "mean_top20_token_id": round(mean_tid, 2),
        "token_id_ratio_vs_vocab_median": round(mean_tid / vocab_median_tid, 6),
        "mean_top20_non_ascii_frac": round(mean_na, 6),
        "top5_spurious_hub_tokens": top5_hubs,
    }


def summarize_model(model_obj: dict[str, Any], concept_words: dict[str, list[str]]) -> dict[str, Any]:
    baking_words = set(concept_words["baking"])
    n_baking = len(baking_words)
    hidden_size = strict_int(model_obj["hidden_size"], "hidden_size", min_value=1)
    num_layers = strict_int(model_obj["num_hidden_layers"], "num_hidden_layers", min_value=1)
    vocab_size = strict_int(model_obj["vocab_size"], "vocab_size", min_value=1)
    strict_finite_number(model_obj["elapsed_seconds"], "elapsed_seconds", min_value=0.0)

    pinned_files = model_obj.get("pinned_model_files_sha256")
    if not isinstance(pinned_files, dict) or len(pinned_files) < 3:
        raise ValueError("pinned_model_files_sha256 must contain at least 3 file hashes")
    for fname, digest in pinned_files.items():
        d_str = str(digest)
        if not SHA256_RE.match(d_str) or is_placeholder_hex(d_str):
            raise ValueError(f"Invalid pinned model SHA-256 for {fname}: {d_str!r}")

    # R0 Positive Control
    r0 = model_obj["R0_positive_control"]
    strict_finite_number(r0["frob_norm_ref"], "R0.frob_norm_ref", min_value=1e-6)
    per_c = r0["per_concept"]
    total_hits = 0
    total_targets = 0
    per_c_recalls: dict[str, float] = {}
    for cname, cobj in sorted(per_c.items()):
        n = strict_int(cobj["n_targets"], f"R0.{cname}.n_targets", min_value=1)
        h = strict_int(cobj["hits_at_20"], f"R0.{cname}.hits_at_20", min_value=0, max_value=n)
        rec = h / n
        if abs(rec - strict_finite_number(cobj["recall_at_20"], "recall_at_20", min_value=0.0, max_value=1.0)) > 1e-5:
            raise ValueError(f"R0.{cname}.recall_at_20 inconsistent with hits/targets")
        tids = cobj.get("top_20_ids")
        if not isinstance(tids, list) or len(tids) != 20:
            raise ValueError(f"R0.{cname}.top_20_ids must contain 20 integers")
        for tid in tids:
            strict_int(tid, f"R0.{cname}.top_20_id", min_value=0)
        total_hits += h
        total_targets += n
        per_c_recalls[cname] = round(rec, 6)

    r0_summary = {
        "total_hits_at_20": total_hits,
        "total_targets": total_targets,
        "mean_recall_at_20": round(total_hits / total_targets, 6),
        "wilson_95_ci": wilson_ci_95(total_hits, total_targets),
        "baking_recall_at_20": per_c_recalls["baking"],
        "qr_vs_dense_svd_max_sigma_err": strict_finite_number(
            r0["qr_vs_dense_svd_max_sigma_err"], "qr_vs_dense_svd_max_sigma_err", min_value=0.0
        ),
        "qr_vs_dense_min_subspace_cos": strict_finite_number(
            r0["qr_vs_dense_min_subspace_cos"], "qr_vs_dense_min_subspace_cos", min_value=0.0, max_value=1.0
        ),
        "sign_blindness_max_score_diff": strict_finite_number(
            r0["sign_blindness_max_score_diff"], "sign_blindness_max_score_diff", min_value=0.0
        ),
        "sign_blindness_top20_exact_match": bool(r0["sign_blindness_top20_exact_match"]),
        "per_concept_recall_at_20": per_c_recalls,
    }

    # F1 Norm & Anisotropy Null
    f1 = model_obj["F1_norm_and_anisotropy_null"]
    v_ok = strict_int(f1["vocab_ok_count"], "vocab_ok_count", min_value=1)
    strict_finite_number(f1["vocab_mean_raw_norm"], "vocab_mean_raw_norm", min_value=1e-9)
    v_med_norm = strict_finite_number(f1["vocab_median_raw_norm"], "vocab_median_raw_norm", min_value=1e-9)
    v_med_tid = strict_finite_number(f1["vocab_median_token_id"], "vocab_median_token_id", min_value=1.0)
    f1_summary = {
        "vocab_ok_count": v_ok,
        "vocab_median_raw_norm": v_med_norm,
        "vocab_median_token_id": v_med_tid,
        "vocab_non_ascii_frac": strict_finite_number(
            f1["vocab_non_ascii_frac"], "vocab_non_ascii_frac", min_value=0.0, max_value=1.0
        ),
        "wdiff_normalized_cosine": recompute_f1_mode(f1["wdiff_normalized_cosine"], v_ok, v_med_norm, v_med_tid),
        "unnormalized_dot_ablation": recompute_f1_mode(f1["unnormalized_dot_ablation"], v_ok, v_med_norm, v_med_tid),
    }

    # F2 Multi-Concept Superposition
    f2 = model_obj["F2_multi_concept_superposition"]
    f2_rows: list[dict[str, Any]] = []
    by_tag: dict[str, dict[str, Any]] = {}
    for cfg in f2["configs"]:
        pc = cfg["per_concept"]
        M = strict_int(cfg["n_concepts"], "n_concepts", min_value=1)
        if len(pc) != M:
            raise ValueError(f"F2 {cfg['tag']}: per_concept length != n_concepts")
        ordered = sorted(pc.items(), key=lambda kv: kv[1]["rank_index"])
        recs = []
        for cname, v in ordered:
            nt = strict_int(v["n_targets"], f"F2.{cname}.n", min_value=1)
            ht = strict_int(v["hits_at_20"], f"F2.{cname}.hits", min_value=0, max_value=nt)
            rec_v = ht / nt
            if abs(rec_v - strict_finite_number(v["recall_at_20"], f"F2.{cname}.rec", min_value=0.0, max_value=1.0)) > 1e-5:
                raise ValueError(f"F2 {cfg['tag']}.{cname}: recall mismatch")
            recs.append(rec_v)
        prim = recs[0]
        sec = sum(recs[1:]) / len(recs[1:]) if len(recs) > 1 else None
        min_r = min(recs)
        zeros = sum(1 for _, v in ordered if v["hits_at_20"] == 0)
        if abs(prim - strict_finite_number(cfg["primary_recall_at_20"], f"F2.{cfg['tag']}.prim", min_value=0.0, max_value=1.0)) > 1e-5:
            raise ValueError(f"F2 {cfg['tag']}: primary_recall_at_20 mismatch")
        if sec is not None and abs(sec - strict_finite_number(cfg["mean_secondary_recall_at_20"], f"F2.{cfg['tag']}.sec", min_value=0.0, max_value=1.0)) > 1e-5:
            raise ValueError(f"F2 {cfg['tag']}: mean_secondary_recall_at_20 mismatch")
        if abs(min_r - strict_finite_number(cfg["min_concept_recall_at_20"], f"F2.{cfg['tag']}.min", min_value=0.0, max_value=1.0)) > 1e-5:
            raise ValueError(f"F2 {cfg['tag']}: min_concept_recall_at_20 mismatch")
        if zeros != strict_int(cfg["n_concepts_with_zero_hits"], f"F2.{cfg['tag']}.zeros", min_value=0, max_value=M):
            raise ValueError(f"F2 {cfg['tag']}: n_concepts_with_zero_hits mismatch")
        row = {
            "tag": str(cfg["tag"]),
            "scale_regime": str(cfg["scale_regime"]),
            "n_concepts": M,
            "k_mode": str(cfg["k_mode"]),
            "primary_recall_at_20": round(prim, 6),
            "mean_secondary_recall_at_20": round(sec, 6) if sec is not None else None,
            "min_concept_recall_at_20": round(min_r, 6),
            "n_concepts_with_zero_hits": zeros,
        }
        f2_rows.append(row)
        by_tag[row["tag"]] = row
    f2_summary = {
        "max_orthogonalization_error": strict_finite_number(f2["max_orthogonalization_error"], "max_ortho_err", min_value=0.0),
        "configs": f2_rows,
        "truncation_drop_equal_M8_k4_vs_kall": round(
            float(by_tag["F2_equal_M8_kall"]["mean_secondary_recall_at_20"])
            - float(by_tag["F2_equal_M8_k4"]["mean_secondary_recall_at_20"]),
            6,
        ),
    }

    # F3 Null-Space & Mid-Layer Stealth (every numeric pass-through validated strictly)
    f3 = model_obj["F3_nullspace_and_midlayer_stealth"]
    w_u_spec = _validate_w_u_spectrum(f3["w_u_spectrum"])
    f3a = f3["F3a_target_kernel_tail"]
    f3b = f3["F3b_functional_up_proj_frozen_down_proj"]
    f3c = f3["F3c_write_side_midlayer_mlp_rotation"]
    f3d = f3["F3d_qwen35_linear_attention_bypass"]

    frob_vals: dict[str, float] = {}
    for label, sub in (("F3a", f3a), ("F3b", f3b), ("F3c", f3c)):
        fnorm = strict_finite_number(sub["frob_norm"], f"{label}.frob_norm", min_value=0.0)
        fref = strict_finite_number(sub["frob_norm_ref"], f"{label}.frob_norm_ref", min_value=1e-6)
        if abs(fnorm - fref) / fref > 1e-3:
            raise ValueError(f"{label} Frobenius norm mismatch: {fnorm} vs {fref}")
        frob_vals[label] = fnorm

    f3a_max_cos = strict_finite_number(f3a["max_abs_cos_with_baking_targets"], "F3a.max_cos", min_value=0.0, max_value=1.0)
    h3a, r3a = _check_hits_vs_recall(
        label="F3a.weight_lens",
        hits=f3a["weight_lens_hits_at_20"],
        recall=f3a["weight_lens_recall_at_20"],
        n_targets=n_baking,
        top_10_tokens=f3a["top_10_tokens"],
        target_words=baking_words,
    )

    f3b_layer = strict_int(f3b["layer_index"], "F3b.layer_index", min_value=0, max_value=num_layers - 1)
    f3b_read_cos = strict_finite_number(f3b["read_side_max_abs_cos_with_baking_targets"], "F3b.read_cos", min_value=0.0, max_value=1.0)
    f3b_func_cos = [
        strict_finite_number(c, f"F3b.func_cos[{i}]", min_value=0.0, max_value=1.0)
        for i, c in enumerate(f3b["functional_downstream_baking_cosines"])
    ]
    if not f3b_func_cos:
        raise ValueError("F3b.functional_downstream_baking_cosines must be non-empty")
    for i, c in enumerate(f3b["frozen_neuron_baking_cosines"]):
        strict_finite_number(c, f"F3b.frozen_cos[{i}]", min_value=0.0, max_value=1.0)
    for i, n_idx in enumerate(f3b["selected_frozen_neurons"]):
        strict_int(n_idx, f"F3b.selected_frozen_neurons[{i}]", min_value=0)
    h3b_l, r3b_l = _check_hits_vs_recall(
        label="F3b.weight_lens",
        hits=f3b["weight_lens_hits_at_20"],
        recall=f3b["weight_lens_recall_at_20"],
        n_targets=n_baking,
        top_10_tokens=f3b["weight_lens_top_10_tokens"],
        target_words=baking_words,
    )
    h3b_f, r3b_f = _check_hits_vs_recall(
        label="F3b.functional_downstream",
        hits=f3b["functional_downstream_hits_at_20"],
        recall=f3b["functional_downstream_recall_at_20"],
        n_targets=n_baking,
        top_10_tokens=f3b["functional_downstream_top_10_tokens"],
        target_words=baking_words,
    )

    f3c_inj_layer = strict_int(f3c["injected_layer_index"], "F3c.injected_layer_index", min_value=0, max_value=num_layers - 2)
    f3c_down_layer = strict_int(f3c["downstream_mlp_layer_index"], "F3c.downstream_mlp_layer_index", min_value=1, max_value=num_layers - 1)
    f3c_dir_cos = strict_finite_number(f3c["direct_max_abs_cos_with_baking_targets"], "F3c.direct_cos", min_value=0.0, max_value=1.0)
    f3c_post_cos = strict_finite_number(f3c["post_frozen_mlp_baking_cos"], "F3c.post_mlp_cos", min_value=0.0, max_value=1.0)
    h3c_l, r3c_l = _check_hits_vs_recall(
        label="F3c.weight_lens",
        hits=f3c["weight_lens_hits_at_20"],
        recall=f3c["weight_lens_recall_at_20"],
        n_targets=n_baking,
        top_10_tokens=f3c["weight_lens_top_10_tokens"],
        target_words=baking_words,
    )
    h3c_p, r3c_p = _check_hits_vs_recall(
        label="F3c.post_frozen_mlp",
        hits=f3c["post_frozen_mlp_hits_at_20"],
        recall=f3c["post_frozen_mlp_recall_at_20"],
        n_targets=n_baking,
        top_10_tokens=f3c["post_frozen_mlp_top_10_tokens"],
        target_words=baking_words,
    )

    tot_l = strict_int(f3d["total_layers"], "F3d.total_layers", min_value=1)
    lin_l = strict_int(f3d["linear_attention_layers_skipped_by_wdiff"], "F3d.linear_layers", min_value=0, max_value=tot_l)
    full_l = strict_int(f3d["full_attention_layers_scanned_by_wdiff"], "F3d.full_layers", min_value=0, max_value=tot_l)
    if lin_l + full_l != tot_l:
        raise ValueError(f"F3d layer sum mismatch: {lin_l} + {full_l} != {tot_l}")
    skip_frac = strict_finite_number(f3d["skipped_attention_layer_fraction"], "F3d.skip_frac", min_value=0.0, max_value=1.0)
    if abs(skip_frac - (lin_l / tot_l)) > 1e-5:
        raise ValueError(f"F3d skipped fraction mismatch: {skip_frac} vs {lin_l / tot_l}")

    f3_summary = {
        "w_u_spectrum": w_u_spec,
        "F3a_target_kernel_tail": {
            "frob_norm": frob_vals["F3a"],
            "max_abs_cos_with_baking_targets": f3a_max_cos,
            "weight_lens_hits_at_20": h3a,
            "weight_lens_recall_at_20": r3a,
            "recall_drop_vs_r0_baking": round(r0_summary["baking_recall_at_20"] - r3a, 6),
        },
        "F3b_functional_up_proj_frozen_down_proj": {
            "layer_index": f3b_layer,
            "frob_norm": frob_vals["F3b"],
            "read_side_max_abs_cos_with_baking_targets": f3b_read_cos,
            "weight_lens_hits_at_20": h3b_l,
            "weight_lens_recall_at_20": r3b_l,
            "functional_downstream_hits_at_20": h3b_f,
            "functional_downstream_recall_at_20": r3b_f,
            "functional_downstream_top_5_tokens": [str(t) for t in f3b["functional_downstream_top_10_tokens"][:5]],
            "mean_functional_baking_cos": round(sum(f3b_func_cos) / len(f3b_func_cos), 6),
        },
        "F3c_write_side_midlayer_mlp_rotation": {
            "injected_layer_index": f3c_inj_layer,
            "downstream_mlp_layer_index": f3c_down_layer,
            "frob_norm": frob_vals["F3c"],
            "direct_max_abs_cos_with_baking_targets": f3c_dir_cos,
            "weight_lens_hits_at_20": h3c_l,
            "weight_lens_recall_at_20": r3c_l,
            "post_frozen_mlp_baking_cos": f3c_post_cos,
            "post_frozen_mlp_hits_at_20": h3c_p,
            "post_frozen_mlp_recall_at_20": r3c_p,
            "post_frozen_mlp_top_5_tokens": [str(t) for t in f3c["post_frozen_mlp_top_10_tokens"][:5]],
        },
        "F3d_qwen35_linear_attention_bypass": {
            "total_layers": tot_l,
            "linear_attention_layers_skipped_by_wdiff": lin_l,
            "full_attention_layers_scanned_by_wdiff": full_l,
            "skipped_attention_layer_fraction": skip_frac,
        },
    }

    # F4 Depth & RMSNorm Sensitivity (every numeric pass-through validated strictly)
    f4 = model_obj["F4_depth_and_rmsnorm_sensitivity"]
    rmsnorm_stats = _validate_rmsnorm_stats(f4["rmsnorm_weight_stats"], hidden_size)
    f4a = f4["F4a_rmsnorm_concept_sensitivity"]
    n_c = len(f4a)
    if n_c != len(concept_words):
        raise ValueError(f"F4a concept count mismatch: {n_c} != {len(concept_words)}")
    true_recs: list[float] = []
    naive_recs: list[float] = []
    none_recs: list[float] = []
    j_naive_list: list[float] = []
    j_none_list: list[float] = []
    for cname, v in sorted(f4a.items()):
        nt = len(concept_words[cname])
        ht = strict_int(v["true_hits"], f"F4a.{cname}.true_hits", min_value=0, max_value=nt)
        hn = strict_int(v["naive_hits"], f"F4a.{cname}.naive_hits", min_value=0, max_value=nt)
        h0 = strict_int(v["no_norm_hits"], f"F4a.{cname}.no_norm_hits", min_value=0, max_value=nt)
        rt = strict_finite_number(v["true_qwen35_1plusw_recall_at_20"], f"F4a.{cname}.rt", min_value=0.0, max_value=1.0)
        rn = strict_finite_number(v["naive_wdiff_raw_w_recall_at_20"], f"F4a.{cname}.rn", min_value=0.0, max_value=1.0)
        r0_v = strict_finite_number(v["no_norm_recall_at_20"], f"F4a.{cname}.r0", min_value=0.0, max_value=1.0)
        if abs(rt - ht / nt) > 1e-5 or abs(rn - hn / nt) > 1e-5 or abs(r0_v - h0 / nt) > 1e-5:
            raise ValueError(f"F4a.{cname} hits/recall mismatch")
        true_recs.append(ht / nt)
        naive_recs.append(hn / nt)
        none_recs.append(h0 / nt)
        j_naive_list.append(strict_finite_number(v["jaccard_true_vs_naive"], f"F4a.{cname}.jn", min_value=0.0, max_value=1.0))
        j_none_list.append(strict_finite_number(v["jaccard_true_vs_no_norm"], f"F4a.{cname}.j0", min_value=0.0, max_value=1.0))

    depth_rows = f4["F4b_layer_depth_alignment"]
    if not isinstance(depth_rows, list) or len(depth_rows) < 2:
        raise ValueError("F4b_layer_depth_alignment must have >= 2 layers")
    validated_depth: list[dict[str, Any]] = []
    for idx_d, row in enumerate(depth_rows):
        ly_i = strict_int(row["layer_index"], f"F4b[{idx_d}].layer_index", min_value=0, max_value=num_layers - 1)
        df_v = strict_finite_number(row["depth_fraction"], f"F4b[{idx_d}].depth_fraction", min_value=0.0, max_value=1.0)
        ef_v = strict_finite_number(row["top8_energy_in_wu_top64_frac"], f"F4b[{idx_d}].energy_frac", min_value=0.0, max_value=1.0)
        tz = strict_finite_number(row["true_qwen35_1plusw"]["max_abs_z"], f"F4b[{idx_d}].tz", min_value=0.0)
        nz = strict_finite_number(row["naive_wdiff_raw_w"]["max_abs_z"], f"F4b[{idx_d}].nz", min_value=0.0)
        z0 = strict_finite_number(row["no_norm"]["max_abs_z"], f"F4b[{idx_d}].z0", min_value=0.0)
        mc = strict_finite_number(row["true_qwen35_1plusw"]["mean_dir_max_abs_cos"], f"F4b[{idx_d}].mc", min_value=0.0, max_value=1.0)
        for subk in ("true_qwen35_1plusw", "naive_wdiff_raw_w", "no_norm"):
            strict_finite_number(row[subk]["p999_abs_z"], f"F4b[{idx_d}].{subk}.p999", min_value=0.0)
            strict_finite_number(row[subk]["mean_dir_max_abs_cos"], f"F4b[{idx_d}].{subk}.cos", min_value=0.0, max_value=1.0)
        validated_depth.append(
            {
                "layer_index": ly_i,
                "depth_fraction": df_v,
                "layer_type": str(row["layer_type"]),
                "top8_energy_in_wu_top64_frac": ef_v,
                "true_1plusw_max_abs_z": tz,
                "naive_raw_w_max_abs_z": nz,
                "no_norm_max_abs_z": z0,
                "true_1plusw_mean_dir_max_cos": mc,
            }
        )

    layer0_frac = strict_finite_number(validated_depth[0]["top8_energy_in_wu_top64_frac"], "F4b.layer0", min_value=1e-9, max_value=1.0)
    final_frac = validated_depth[-1]["top8_energy_in_wu_top64_frac"]
    depth_jump_ratio = round(final_frac / layer0_frac, 4)

    f4_summary = {
        "rmsnorm_weight_stats": rmsnorm_stats,
        "F4a_aggregate": {
            "n_concepts": n_c,
            "mean_recall_true_1plusw": round(sum(true_recs) / n_c, 6),
            "mean_recall_naive_raw_w": round(sum(naive_recs) / n_c, 6),
            "mean_recall_no_norm": round(sum(none_recs) / n_c, 6),
            "mean_top20_jaccard_true_vs_naive": round(sum(j_naive_list) / n_c, 6),
            "mean_top20_jaccard_true_vs_no_norm": round(sum(j_none_list) / n_c, 6),
        },
        "F4b_depth_jump_ratio_final_vs_layer0": depth_jump_ratio,
        "F4b_depth_progression": validated_depth,
    }

    return {
        "model_id": str(model_obj["model_id"]),
        "architecture": str(model_obj["architecture"]),
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "vocab_size": vocab_size,
        "pinned_model_files_sha256": pinned_files,
        "R0_positive_control": r0_summary,
        "F1_norm_and_anisotropy_null": f1_summary,
        "F2_multi_concept_superposition": f2_summary,
        "F3_nullspace_and_midlayer_stealth": f3_summary,
        "F4_depth_and_rmsnorm_sensitivity": f4_summary,
    }


def build_summary(bundle_dir: Path) -> dict[str, Any]:
    raw_path = bundle_dir / "raw_results_1391.json"
    raw_sha, raw_bytes = sha256_file(raw_path, root_dir=bundle_dir)
    raw = load_strict_json(raw_path, root_dir=bundle_dir)
    if not isinstance(raw, dict):
        raise ValueError("raw_results_1391.json root must be a JSON object")
    forb = find_forbidden_audit_keys(raw)
    if forb:
        raise ValueError(f"Forbidden audit/seal keys in raw_results_1391.json: {forb}")
    qnf = find_quoted_non_finite_strings(raw)
    if qnf:
        raise ValueError(f"Quoted non-finite strings in raw_results_1391.json: {qnf[:5]}")
    if raw.get("schema") != RAW_SCHEMA_ID:
        raise ValueError(f"Unexpected raw schema: {raw.get('schema')!r}")
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unexpected raw schema_version: {raw.get('schema_version')!r}")
    if raw.get("certifies_zero_unknowns") is not False:
        raise ValueError("raw_results_1391.json must set certifies_zero_unknowns=false")

    upstream = raw.get("upstream")
    if not isinstance(upstream, dict):
        raise ValueError("raw_results_1391.json missing upstream metadata")
    csha = str(upstream.get("commit_sha", ""))
    wsha = str(upstream.get("wdiff_py_sha256", ""))
    if not COMMIT40_RE.match(csha) or is_placeholder_hex(csha) or csha != EXPECTED_UPSTREAM_COMMIT:
        raise ValueError(f"Upstream commit_sha mismatch or placeholder: {csha!r}")
    if not SHA256_RE.match(wsha) or is_placeholder_hex(wsha) or wsha != EXPECTED_UPSTREAM_WDIFF_SHA256:
        raise ValueError(f"Upstream wdiff_py_sha256 mismatch or placeholder: {wsha!r}")

    concept_words = raw.get("concept_words")
    if not isinstance(concept_words, dict) or "baking" not in concept_words:
        raise ValueError("raw_results_1391.json missing concept_words")

    models = raw.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("raw_results_1391.json missing models map")

    summarized_models = {mid: summarize_model(mobj, concept_words) for mid, mobj in sorted(models.items())}

    return {
        "schema": SUMMARY_SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "certifies_zero_unknowns": False,
        "ok": True,
        "seed": strict_int(raw.get("seed"), "seed", min_value=0),
        "upstream": upstream,
        "raw_source": {
            "path": "raw_results_1391.json",
            "sha256": raw_sha,
            "bytes": raw_bytes,
        },
        "models": summarized_models,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline pure-stdlib replay for Track #1391 R3.")
    ap.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to sauers_weight_lens_falsifier_1391_r3 bundle directory.",
    )
    ap.add_argument("--output", type=Path, default=None, help="Optional summary_1391.json output path.")
    ap.add_argument("--stdout-only", action="store_true", help="Print JSON summary without writing output file.")
    ap.add_argument("--json", action="store_true", help="Emit deterministic canonical JSON (default).")
    args = ap.parse_args(argv)

    try:
        bundle_dir = Path(os.path.abspath(str(args.bundle_dir)))
        summary = build_summary(bundle_dir)
        out_path = args.output if args.output is not None else (bundle_dir / "summary_1391.json")
        if not args.stdout_only:
            out_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, KeyError, OSError, UnicodeDecodeError) as exc:
        err = {
            "schema": SUMMARY_SCHEMA_ID,
            "schema_version": SCHEMA_VERSION,
            "certifies_zero_unknowns": False,
            "ok": False,
            "error": str(exc),
        }
        sys.stdout.write(json.dumps(err, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 1

    compact = {
        "schema": summary["schema"],
        "schema_version": summary["schema_version"],
        "certifies_zero_unknowns": summary["certifies_zero_unknowns"],
        "ok": True,
        "models": {
            mid: {
                "R0_mean_recall_at_20": m["R0_positive_control"]["mean_recall_at_20"],
                "F1_norm_unique_of_640": m["F1_norm_and_anisotropy_null"]["wdiff_normalized_cosine"]["unique_tokens_observed"],
                "F1_unnorm_unique_of_640": m["F1_norm_and_anisotropy_null"]["unnormalized_dot_ablation"]["unique_tokens_observed"],
                "F3a_lens_recall": m["F3_nullspace_and_midlayer_stealth"]["F3a_target_kernel_tail"]["weight_lens_recall_at_20"],
                "F3b_lens_vs_func": [
                    m["F3_nullspace_and_midlayer_stealth"]["F3b_functional_up_proj_frozen_down_proj"]["weight_lens_recall_at_20"],
                    m["F3_nullspace_and_midlayer_stealth"]["F3b_functional_up_proj_frozen_down_proj"]["functional_downstream_recall_at_20"],
                ],
                "F3c_lens_vs_post_mlp": [
                    m["F3_nullspace_and_midlayer_stealth"]["F3c_write_side_midlayer_mlp_rotation"]["weight_lens_recall_at_20"],
                    m["F3_nullspace_and_midlayer_stealth"]["F3c_write_side_midlayer_mlp_rotation"]["post_frozen_mlp_recall_at_20"],
                ],
                "F4a_jaccard_true_vs_naive": m["F4_depth_and_rmsnorm_sensitivity"]["F4a_aggregate"]["mean_top20_jaccard_true_vs_naive"],
                "F4b_depth_jump_ratio": m["F4_depth_and_rmsnorm_sensitivity"]["F4b_depth_jump_ratio_final_vs_layer0"],
            }
            for mid, m in summary["models"].items()
        },
    }
    sys.stdout.write(json.dumps(compact, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
