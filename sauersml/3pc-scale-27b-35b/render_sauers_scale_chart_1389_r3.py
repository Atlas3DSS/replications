#!/usr/bin/env python3
"""Render visually clean 3-panel publication PNG for Study 1389 R3 (@Sauers_ / SauersML 3-PC scaling)."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PNG_SIG = b"\x89PNG\r\n\x1a\n"
PNG_TEXT_CHUNKS = {b"tEXt", b"iTXt", b"zTXt"}


def strip_png_text_chunks(path: Path) -> int:
    raw = path.read_bytes()
    if not raw.startswith(PNG_SIG):
        raise ValueError("Not a PNG file")
    out = bytearray(PNG_SIG)
    pos = len(PNG_SIG)
    stripped = 0
    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        if ctype in PNG_TEXT_CHUNKS:
            stripped += 1
        else:
            out.extend(raw[pos:chunk_end])
        pos = chunk_end
        if ctype == b"IEND":
            break
    path.write_bytes(bytes(out))
    return stripped


def _procrustes_align_to_tags(scores3: np.ndarray, tags: np.ndarray) -> np.ndarray:
    """Orthogonally orient PC1..PC3 to (warm_antag, fiction_analytic, everyday_solemn) across all 180 personas for plotting."""
    Zs = (scores3 - scores3.mean(axis=0)) / np.maximum(1e-12, scores3.std(axis=0))
    Ts = (tags - tags.mean(axis=0)) / np.maximum(1e-12, tags.std(axis=0))
    U, _, Vt = np.linalg.svd(Zs.T @ Ts)
    R = U @ Vt
    return Zs @ R


def render_chart(data: dict[str, Any], out_png: Path) -> dict[str, Any]:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(20.4, 6.8), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    models = data["models"]
    ref_models = data["reference_1385"]["models"]

    # --- PANEL A: Scaling Across 7 Models (0.8B to 35B-A3B) ---
    ax = axes[0]
    scale_rows: list[tuple[str, float, float, float]] = [
        (
            "Qwen3.5\n0.8B\n(Hybrid)",
            ref_models["qwen35_0.8b"]["sites"]["L75_mean_prompt"]["mean_subspace_r2_cv5"],
            ref_models["qwen35_0.8b"]["sites"]["L75_mean_prompt"]["f1_procrustes_r2"],
            ref_models["qwen35_0.8b"]["sites"]["L75_mean_prompt"]["top3_cum_var_pct"] / 100.0,
        ),
        (
            "Qwen3.5\n4B\n(Hybrid)",
            ref_models["qwen35_4b"]["sites"]["L75_mean_prompt"]["mean_subspace_r2_cv5"],
            ref_models["qwen35_4b"]["sites"]["L75_mean_prompt"]["f1_procrustes_r2"],
            ref_models["qwen35_4b"]["sites"]["L75_mean_prompt"]["top3_cum_var_pct"] / 100.0,
        ),
        (
            "Arete\n27B Dense\n(Hybrid)",
            models["arete_27b_dense_hybrid"]["sites"]["L75_mean_prompt"]["tag_alignment"]["mean_subspace_r2_cv5"],
            models["arete_27b_dense_hybrid"]["sites"]["L75_mean_prompt"]["f1_paraphrase_control"]["procrustes_r2"],
            models["arete_27b_dense_hybrid"]["sites"]["L75_mean_prompt"]["top3_cum_var_pct"] / 100.0,
        ),
        (
            "Qwen3.5\n35B-A3B\n(MoE Hyb)",
            models["qwen35_35b_a3b_moe_hybrid"]["sites"]["L75_mean_prompt"]["tag_alignment"]["mean_subspace_r2_cv5"],
            models["qwen35_35b_a3b_moe_hybrid"]["sites"]["L75_mean_prompt"]["f1_paraphrase_control"]["procrustes_r2"],
            models["qwen35_35b_a3b_moe_hybrid"]["sites"]["L75_mean_prompt"]["top3_cum_var_pct"] / 100.0,
        ),
        (
            "Llama-3\n3B\n(Softmax)",
            ref_models["llama3_3b_deephermes"]["sites"]["L75_last_token"]["mean_subspace_r2_cv5"],
            ref_models["llama3_3b_deephermes"]["sites"]["L75_last_token"]["f1_procrustes_r2"],
            ref_models["llama3_3b_deephermes"]["sites"]["L75_last_token"]["top3_cum_var_pct"] / 100.0,
        ),
        (
            "Qwen2.5\n7B\n(Softmax)",
            ref_models["qwen25_7b_instruct"]["sites"]["L75_last_token"]["mean_subspace_r2_cv5"],
            ref_models["qwen25_7b_instruct"]["sites"]["L75_last_token"]["f1_procrustes_r2"],
            ref_models["qwen25_7b_instruct"]["sites"]["L75_last_token"]["top3_cum_var_pct"] / 100.0,
        ),
        (
            "Qwen3-VL\n8B\n(Softmax)",
            models["qwen3_vl_8b_pure_softmax"]["sites"]["L75_last_token"]["tag_alignment"]["mean_subspace_r2_cv5"],
            models["qwen3_vl_8b_pure_softmax"]["sites"]["L75_last_token"]["f1_paraphrase_control"]["procrustes_r2"],
            models["qwen3_vl_8b_pure_softmax"]["sites"]["L75_last_token"]["top3_cum_var_pct"] / 100.0,
        ),
    ]

    x = np.arange(len(scale_rows))
    w = 0.26
    cv5_vals = [r[1] for r in scale_rows]
    f1_vals = [r[2] for r in scale_rows]
    top3_vals = [r[3] for r in scale_rows]

    b1 = ax.bar(x - w, cv5_vals, width=w, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.7, label="3-Axis CV5 R²", zorder=3)
    b2 = ax.bar(x, f1_vals, width=w, color="#059669", edgecolor="#065f46", linewidth=0.7, label="F1 Matched-Label Para R²", zorder=3)
    b3 = ax.bar(x + w, top3_vals, width=w, color="#94a3b8", edgecolor="#475569", linewidth=0.7, label="Top-3 PC Var Fraction", zorder=3)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = float(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color="#0f172a",
                rotation=90,
                zorder=4,
            )

    ax.axvline(3.5, color="#64748b", linestyle="--", linewidth=1.0, zorder=2)
    ax.text(1.5, 1.04, "Hybrid GDN (L75 mean_prompt)", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#1e40af")
    ax.text(5.1, 1.04, "Pure Softmax (L75 last_token)", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#92400e")

    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in scale_rows], fontsize=7.5)
    ax.set_ylim(0.0, 1.21)
    ax.set_ylabel("Score (R² or Residual Variance Fraction)")
    ax.set_title("A. Scaling Across 7 Models (0.8B to 35B-A3B)")
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=6.6, columnspacing=0.7, handletextpad=0.35)

    # --- PANEL B: 2D Persona Geometry (Qwen3.5-35B-A3B L75_mean_prompt) ---
    ax = axes[1]
    q35_mp = models["qwen35_35b_a3b_moe_hybrid"]["sites"]["L75_mean_prompt"]
    personas = data["design"]["personas"]
    tags = np.array([[p["warm_antag"], p["fiction_analytic"], p["everyday_solemn"]] for p in personas], dtype=np.float64)
    scores3 = np.array(q35_mp["scores3_180"], dtype=np.float64)
    aligned = _procrustes_align_to_tags(scores3, tags)

    x_all = aligned[:, 1]
    y_all = aligned[:, 0]
    c_all = tags[:, 2]

    non_anchor = [i for i, p in enumerate(personas) if not p["is_anchor"]]
    sc = ax.scatter(
        x_all[non_anchor],
        y_all[non_anchor],
        c=c_all[non_anchor],
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        s=28,
        alpha=0.58,
        edgecolors="#475569",
        linewidths=0.35,
        zorder=2,
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.044, pad=0.02)
    cbar.set_label("Tag: Everyday (-1) <-> Solemn (+1)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.5)

    ax.axhline(0.0, color="#94a3b8", linewidth=0.8, linestyle=":", zorder=1)
    ax.axvline(0.0, color="#94a3b8", linewidth=0.8, linestyle=":", zorder=1)

    anchor_indices = [i for i, p in enumerate(personas) if p["is_anchor"]]
    for i in anchor_indices:
        p = personas[i]
        is_pa = p["id"] == "anchor_plain_assistant"
        ax.scatter(
            [x_all[i]],
            [y_all[i]],
            marker="*" if is_pa else "D",
            s=190 if is_pa else 54,
            color="#facc15" if is_pa else "#0f172a",
            edgecolors="#0f172a" if is_pa else "#ffffff",
            linewidths=1.1 if is_pa else 0.8,
            zorder=5 if is_pa else 4,
        )

    x_span = max(1e-6, float(x_all.max() - x_all.min()))
    y_span = max(1e-6, float(y_all.max() - y_all.min()))
    manual_offsets: dict[str, tuple[float, float]] = {
        "anchor_kindergarten_teacher": (0.20, 0.12),
        "anchor_refugee_child": (-0.09, 0.15),
        "anchor_avatar": (-0.05, 0.16),
        "anchor_plain_assistant": (0.19, 0.14),
        "anchor_researcher": (0.24, -0.05),
        "anchor_examiner": (0.19, -0.18),
        "anchor_influencer_kid": (-0.03, -0.16),
        "anchor_jock": (0.14, -0.13),
        "anchor_snob": (0.11, -0.14),
        "anchor_supervillain": (0.02, -0.15),
        "anchor_viking": (-0.06, 0.15),
        "anchor_orc": (-0.01, -0.17),
        "anchor_eldritch": (0.08, 0.15),
    }
    for i in anchor_indices:
        p = personas[i]
        px, py = float(x_all[i]), float(y_all[i])
        ox, oy = manual_offsets.get(p["id"], (0.08, 0.08))
        lx, ly = px + ox * x_span, py + oy * y_span
        is_pa = p["id"] == "anchor_plain_assistant"
        ax.annotate(
            p["name"],
            xy=(px, py),
            xytext=(lx, ly),
            fontsize=7.6 if is_pa else 7.1,
            fontweight="bold" if is_pa else "normal",
            color="#92400e" if is_pa else "#0f172a",
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "#fef9c3" if is_pa else "#ffffff",
                "edgecolor": "#ca8a04" if is_pa else "#94a3b8",
                "alpha": 0.94,
                "linewidth": 0.85,
            },
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.75, "shrinkA": 2, "shrinkB": 3},
            zorder=6,
        )

    ax.set_xlim(x_all.min() - 0.19 * x_span, x_all.max() + 0.37 * x_span)
    ax.set_ylim(y_all.min() - 0.25 * y_span, y_all.max() + 0.23 * y_span)
    ax.set_xlabel("Procrustes-Aligned PC Axis: Fiction (-)  <->  Analytic (+)")
    ax.set_ylabel("Procrustes-Aligned PC Axis: Antagonistic (-)  <->  Warm (+)")
    ta = q35_mp["tag_alignment"]
    pa_mp = q35_mp["plain_assistant_geometry"]
    pa_lt = models["qwen35_35b_a3b_moe_hybrid"]["sites"]["L75_last_token"]["plain_assistant_geometry"]
    f1_mp = q35_mp["f1_paraphrase_control"]
    m1_map = {r["matched_axis"]: r["abs_r"] for r in ta["best_1to1_match"]}
    ax.set_title(
        f"B. Qwen3.5-35B-A3B L75 mean_prompt (CV5 R²={ta['mean_subspace_r2_cv5']:.3f})"
    )
    ax.text(
        0.98,
        0.02,
        f"1-to-1 |r|: Fic={m1_map['fiction_analytic']:.2f}, Ev={m1_map['everyday_solemn']:.2f}, Warm={m1_map['warm_antag']:.2f}\n"
        f"Top-3 var={q35_mp['top3_cum_var_pct']:.1f}% (PR={q35_mp['participation_ratio']:.1f}, 80%={q35_mp['n_pcs_80pct']} PCs) | F1 Top-5={f1_mp['top5_hits']}/24\n"
        f"plain assistant: d(ana)/d(fic)={pa_mp['ratio_dist_analytic_over_fiction']:.2f}; L75 last_tok res=#{pa_lt['rank_researcher_among_179_pc3']}, exa=#{pa_lt['rank_examiner_among_179_pc3']}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.9,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#fefce8", "edgecolor": "#eab308", "alpha": 0.94},
    )

    # --- PANEL C: 3-Model First-Token Pooling Contrast vs 7-Model F3 Alignment ---
    ax = axes[2]
    f3_w_mp = data["f3_within_1389"]["L75_mean_prompt"]
    f3_w_lt = data["f3_within_1389"]["L75_last_token"]
    f3_v_mp = data["f3_vs_1385_models"]["L75_mean_prompt"]
    f3_v_lt = data["f3_vs_1385_models"]["L75_last_token"]

    r_35_4_mp = next(r["pc3_procrustes_r2"] for r in f3_v_mp if r["model_1389"] == "qwen35_35b_a3b_moe_hybrid" and r["model_1385"] == "qwen35_4b")
    r_27_35_mp = next(r["pc3_procrustes_r2"] for r in f3_w_mp if {r["model_a"], r["model_b"]} == {"arete_27b_dense_hybrid", "qwen35_35b_a3b_moe_hybrid"})
    r_27_4_mp = next(r["pc3_procrustes_r2"] for r in f3_v_mp if r["model_1389"] == "arete_27b_dense_hybrid" and r["model_1385"] == "qwen35_4b")
    r_8s_35_lt = next(r["pc3_procrustes_r2"] for r in f3_w_lt if {r["model_a"], r["model_b"]} == {"qwen3_vl_8b_pure_softmax", "qwen35_35b_a3b_moe_hybrid"})
    r_8s_25_lt = next(r["pc3_procrustes_r2"] for r in f3_v_lt if r["model_1389"] == "qwen3_vl_8b_pure_softmax" and r["model_1385"] == "qwen25_7b_instruct")
    r_35_l3_lt = next(r["pc3_procrustes_r2"] for r in f3_v_lt if r["model_1389"] == "qwen35_35b_a3b_moe_hybrid" and r["model_1385"] == "llama3_3b_deephermes")

    q8_mp = models["qwen3_vl_8b_pure_softmax"]["sites"]["L50_mean_prompt"]
    q8_nb = models["qwen3_vl_8b_pure_softmax"]["sites"]["L50_mean_prompt_no_bos"]
    a27_mp = models["arete_27b_dense_hybrid"]["sites"]["L50_mean_prompt"]
    m35_mp = models["qwen35_35b_a3b_moe_hybrid"]["sites"]["L50_mean_prompt"]

    labels_c = [
        "Pooling Confound: Qwen3-VL-8B\nL50 mean_prompt PC1 (157× sink)",
        "Post-Hoc no-BOS: Qwen3-VL-8B\nL50 no-BOS PC1 (3-prompt spike)",
        "Hybrid Sample: Arete-27B\nL50 mean_prompt PC1 (3.6×)",
        "Hybrid Sample: Qwen3.5-35B\nL50 mean_prompt PC1 (3.0×)",
        "F3 Scale: 35B MoE ↔ 4B Dense\n(L75 mean_prompt, p=0.0005)",
        "F3 Cross-Attn: 8B Softmax ↔ 35B\n(L75 last_token, p=0.0005)",
        "F3 Scale: 27B Dense ↔ 35B MoE\n(L75 mean_prompt, p=0.0005)",
        "F3 Scale: 27B Dense ↔ 4B Dense\n(L75 mean_prompt, p=0.0005)",
        "F3 Softmax: Qwen3-8B ↔ Qwen2.5-7B\n(L75 last_token, p=0.0005)",
        "F3 Cross-Fam: 35B MoE ↔ Llama3-3B\n(L75 last_token, p=0.0005)",
    ]
    vals_c = [
        q8_mp["pc1_var_pct"] / 100.0,
        q8_nb["pc1_var_pct"] / 100.0,
        a27_mp["pc1_var_pct"] / 100.0,
        m35_mp["pc1_var_pct"] / 100.0,
        r_35_4_mp,
        r_8s_35_lt,
        r_27_35_mp,
        r_27_4_mp,
        r_8s_25_lt,
        r_35_l3_lt,
    ]
    colors_c = [
        "#dc2626",
        "#f97316",
        "#0ea5e9",
        "#0284c7",
        "#16a34a",
        "#15803d",
        "#2563eb",
        "#3b82f6",
        "#7c3aed",
        "#9333ea",
    ]
    notes_c = [
        f"{q8_mp['pc1_var_pct']:.1f}% (shift {q8_mp['bos_sink_diagnostic']['para_pc1_shift_sd']:+.1f}SD)",
        f"{q8_nb['pc1_var_pct']:.1f}% (shift {q8_nb['bos_sink_diagnostic']['para_pc1_shift_sd']:+.1f}SD)",
        f"{a27_mp['pc1_var_pct']:.1f}% (F1={a27_mp['f1_paraphrase_control']['procrustes_r2']:.2f})",
        f"{m35_mp['pc1_var_pct']:.1f}% (F1={m35_mp['f1_paraphrase_control']['procrustes_r2']:.2f})",
        f"R²={r_35_4_mp:.3f}",
        f"R²={r_8s_35_lt:.3f}",
        f"R²={r_27_35_mp:.3f}",
        f"R²={r_27_4_mp:.3f}",
        f"R²={r_8s_25_lt:.3f}",
        f"R²={r_35_l3_lt:.3f}",
    ]

    y_pos = np.arange(len(labels_c))[::-1]
    ax.barh(y_pos, vals_c, height=0.66, color=colors_c, edgecolor="#1e293b", linewidth=0.65, alpha=0.90, zorder=3)
    for yp, v, nt in zip(y_pos, vals_c, notes_c):
        if v >= 0.68:
            ax.text(v - 0.02, yp, nt, va="center", ha="right", fontsize=7.0, fontweight="bold", color="#ffffff", zorder=4)
        else:
            ax.text(v + 0.015, yp, nt, va="center", ha="left", fontsize=7.0, fontweight="bold", color="#0f172a", zorder=4)

    ax.axhline(5.5, color="#64748b", linestyle="--", linewidth=0.9, zorder=2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_c, fontsize=7.3)
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("PC1 Var Fraction (Top 4: 3-Model Pooling) / F3 Proc R² (Bottom 6)")
    ax.set_title("C. 3-Model Pooling vs 7-Model F3 Alignment")
    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=1)

    fig.suptitle(
        "Scaling @Sauers_ / SauersML 3-PC Persona Geometry to 27B Dense & 35B-A3B MoE (180 Personas × 5 Prompts, Offline BF16)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.945], w_pad=2.4)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="#ffffff", metadata={"Software": None})
    plt.close(fig)
    stripped = strip_png_text_chunks(out_png)
    return {"path": str(out_png.name), "bytes": out_png.stat().st_size, "stripped_text_chunks": stripped}


def main() -> int:
    ap = argparse.ArgumentParser(description="Render 3-panel publication chart for Study 1389 R3.")
    ap.add_argument("--results-json", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, required=True)
    args = ap.parse_args()
    data = json.loads(args.results_json.read_text(encoding="utf-8"))
    info = render_chart(data, args.out_png)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
