#!/usr/bin/env python3
"""Pure-stdlib deterministic Monte Carlo CV5 permutation p-value computation for Study 1389 R3.

Reads the unmodified R1 GPU output JSON (sauers_3pc_scale_1389.json) and computes
2,000 fixed-seed Monte Carlo permutation draws with add-one correction for the
5-fold cross-validated OLS R^2 statistic (using the identical deterministic i % 5
folds) across all 21 non-degenerate (model, site) cells, separating CV5 permutation
p-values from the stored in-sample full-fit QR R^2 permutation p-values.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import math
import operator
import random
from pathlib import Path
from typing import Any

SEED = 20261206
N_PERM = 2000
PCA_SCOPE_NOTE = (
    "PCA basis fit globally across all 180 bare-role personas before 179-persona OLS tag regression "
    "(plain assistant excluded from OLS regression folds only; plotted Procrustes orientation uses all 180 personas)."
)
PERMUTATION_METHOD = "fixed_seed_monte_carlo_add_one"
EXPECTED_MODELS: tuple[str, ...] = (
    "qwen3_vl_8b_pure_softmax",
    "arete_27b_dense_hybrid",
    "qwen35_35b_a3b_moe_hybrid",
)
NON_DEG_SITES: tuple[str, ...] = (
    "L0_mean_prompt",
    "L50_last_token",
    "L50_mean_prompt",
    "L50_mean_prompt_no_bos",
    "L75_last_token",
    "L75_mean_prompt",
    "L75_mean_prompt_no_bos",
)


def _solve_4x4(a_in: list[list[float]], b_in: list[float]) -> list[float]:
    a = [row[:] + [b_in[i]] for i, row in enumerate(a_in)]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(a[r][col]))
        a[col], a[piv] = a[piv], a[col]
        if abs(a[col][col]) < 1e-14:
            a[col][col] = 1e-14
        for r in range(col + 1, 4):
            fac = a[r][col] / a[col][col]
            for c in range(col, 5):
                a[r][c] -= fac * a[col][c]
    x = [0.0] * 4
    for r in range(3, -1, -1):
        x[r] = (a[r][4] - sum(a[r][c] * x[c] for c in range(r + 1, 4))) / a[r][r]
    return x


def compute_site_cv5_permutation(
    scores3_180: list[list[float]],
    keep_idx: list[int],
    y_cols_centered: list[list[float]],
    ss_tots: list[float],
    n_perm: int = N_PERM,
    seed: int = SEED,
) -> dict[str, Any]:
    """Fixed-seed Monte Carlo permutation test of mean 3-axis 5-fold CV R^2 under identical i % 5 folds."""
    n = len(keep_idx)
    z = [scores3_180[i] for i in keep_idx]
    means = [sum(z[r][c] for r in range(n)) / n for c in range(3)]
    stds = [max(1e-12, math.sqrt(sum((z[r][c] - means[c]) ** 2 for r in range(n)) / n)) for c in range(3)]
    xs = [[1.0, (z[r][0] - means[0]) / stds[0], (z[r][1] - means[1]) / stds[1], (z[r][2] - means[2]) / stds[2]] for r in range(n)]

    # Precompute exact fold linear maps: W_f[row_in_va][col_in_tr] = X_va (X_tr^T X_tr)^{-1} X_tr^T
    # Using factored M_tr (4 x n_tr) and X_va (n_va x 4) keeps every draw algebraically exact and O(n).
    folds: list[tuple[list[int], list[int], list[list[float]], list[float], list[float], list[float]]] = []
    for f in range(5):
        tr = [i for i in range(n) if (i % 5) != f]
        va = [i for i in range(n) if (i % 5) == f]
        xtx = [[sum(xs[i][a] * xs[i][b] for i in tr) for b in range(4)] for a in range(4)]
        inv_cols = [_solve_4x4(xtx, [1.0 if a == col else 0.0 for a in range(4)]) for col in range(4)]
        inv_m = [[inv_cols[c][r] for c in range(4)] for r in range(4)]
        m_tr = [[sum(inv_m[a][b] * xs[i][b] for b in range(4)) for i in tr] for a in range(4)]
        xva1 = [xs[i][1] for i in va]
        xva2 = [xs[i][2] for i in va]
        xva3 = [xs[i][3] for i in va]
        folds.append((tr, va, m_tr, xva1, xva2, xva3))

    mul = operator.mul

    def eval_mean_cv5(perm: list[int]) -> float:
        r2_sum = 0.0
        for ax in range(3):
            yc = y_cols_centered[ax]
            ss_res = 0.0
            for tr, va, m_tr, xva1, xva2, xva3 in folds:
                y_tr = [yc[perm[i]] for i in tr]
                b0 = sum(map(mul, m_tr[0], y_tr))
                b1 = sum(map(mul, m_tr[1], y_tr))
                b2 = sum(map(mul, m_tr[2], y_tr))
                b3 = sum(map(mul, m_tr[3], y_tr))
                for k, idx_v in enumerate(va):
                    d = yc[perm[idx_v]] - (b0 + b1 * xva1[k] + b2 * xva2[k] + b3 * xva3[k])
                    ss_res += d * d
            r2_sum += 1.0 - ss_res / ss_tots[ax]
        return r2_sum / 3.0

    # Also compute exact observed full-fit OLS R^2 on all 179 rows
    xtx_all = [[sum(xs[i][a] * xs[i][b] for i in range(n)) for b in range(4)] for a in range(4)]
    full_r2s: list[float] = []
    for ax in range(3):
        yc = y_cols_centered[ax]
        xty = [sum(xs[i][a] * yc[i] for i in range(n)) for a in range(4)]
        beta = _solve_4x4(xtx_all, xty)
        ss_res_f = sum((yc[i] - (beta[0] + beta[1] * xs[i][1] + beta[2] * xs[i][2] + beta[3] * xs[i][3])) ** 2 for i in range(n))
        full_r2s.append(1.0 - ss_res_f / ss_tots[ax])

    id_perm = list(range(n))
    obs_cv5 = eval_mean_cv5(id_perm)
    rng = random.Random(seed)
    perm = id_perm[:]
    ge_count = 0
    for _ in range(n_perm):
        rng.shuffle(perm)
        if eval_mean_cv5(perm) >= obs_cv5 - 1e-12:
            ge_count += 1
    cv5_p = (1 + ge_count) / (1 + n_perm)
    return {
        "obs_cv5_r2": round(obs_cv5, 6),
        "obs_full_fit_r2": round(sum(full_r2s) / 3.0, 6),
        "ge_count": ge_count,
        "n_perm": n_perm,
        "seed": seed,
        "cv5_perm_p": round(cv5_p, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Compute fixed-seed Monte Carlo CV5 permutation p-values for Study 1389 R3.")
    ap.add_argument("--results-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    raw = args.results_json.read_bytes()
    src_sha = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    personas = data["design"]["personas"]
    keep_idx = [i for i, p in enumerate(personas) if p["id"] != "anchor_plain_assistant"]
    n = len(keep_idx)
    y_cols_centered: list[list[float]] = []
    ss_tots: list[float] = []
    for ax_key in ("warm_antag", "fiction_analytic", "everyday_solemn"):
        col = [float(personas[i][ax_key]) for i in keep_idx]
        ym = sum(col) / n
        yc = [v - ym for v in col]
        y_cols_centered.append(yc)
        ss_tots.append(sum(v * v for v in yc))

    models_out: dict[str, Any] = {}
    for mkey in EXPECTED_MODELS:
        sites_out: dict[str, Any] = {}
        for sk in NON_DEG_SITES:
            st = data["models"][mkey]["sites"][sk]
            res = compute_site_cv5_permutation(st["scores3_180"], keep_idx, y_cols_centered, ss_tots)
            res["stored_full_fit_qr_perm_p"] = float(st["tag_alignment"]["perm_p_subspace_r2"])
            sites_out[sk] = res
        models_out[mkey] = sites_out

    payload = {
        "schema_version": 1,
        "study_id": "sauers_3pc_scale_27b_35b_1389_r3",
        "source_results_file": "sauers_3pc_scale_1389.json",
        "source_results_sha256": src_sha,
        "folds_definition": "interleaved_mod_5",
        "pca_scope_note": PCA_SCOPE_NOTE,
        "permutation_method": PERMUTATION_METHOD,
        "n_perm": N_PERM,
        "seed": SEED,
        "models": models_out,
    }
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE_CV5_PERM_1389_R3: sites=21 sha={src_sha[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
