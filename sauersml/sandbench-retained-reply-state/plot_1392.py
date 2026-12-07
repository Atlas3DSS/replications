#!/usr/bin/env python3
"""Generate clean 3-panel publication figure for the SauersML reproduction bundle.

Produces fig_1392_sauers_repro.png from summary_1392.json and strips all PNG
ancillary text chunks (tEXt/iTXt/zTXt) to guarantee zero metadata leakage.
"""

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


SHORT_NAMES = {
    "Qwen3.5-0.8B": "Qwen3.5\n0.8B",
    "DeepHermes-3-Llama-3-3B-Preview": "DeepHermes-3\n3B",
    "Qwen3.5-4B": "Qwen3.5\n4B",
    "Qwen2.5-7B-Instruct": "Qwen2.5\n7B",
}

SHORT_INLINE = {
    "Qwen3.5-0.8B": "Qwen3.5-0.8B",
    "DeepHermes-3-Llama-3-3B-Preview": "DeepHermes-3-3B",
    "Qwen3.5-4B": "Qwen3.5-4B (Hybrid)",
    "Qwen2.5-7B-Instruct": "Qwen2.5-7B",
}

ARM_LABELS = {
    "stripped": "stripped (0-CoT)",
    "shuffled_cot": "shuffled CoT",
    "neutral": "neutral prompt",
    "retained_attn_only": "retained: attn only",
    "retained_linear_only": "retained: linear only",
    "retained_hybrid": "retained: hybrid",
    "retained": "retained KV",
    "visible": "visible CoT",
}

ARM_COLORS = {
    "stripped": "#94a3b8",
    "shuffled_cot": "#cbd5e1",
    "neutral": "#f59e0b",
    "retained_attn_only": "#3b82f6",
    "retained_linear_only": "#8b5cf6",
    "retained_hybrid": "#dc2626",
    "retained": "#dc2626",
    "visible": "#16a34a",
}


def strip_png_text_chunks(png_path: Path) -> int:
    """Remove all tEXt, iTXt, and zTXt chunks from a PNG file in-place."""
    raw = png_path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG signature")
    out = bytearray(raw[:8])
    pos = 8
    removed = 0
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        if ctype in (b"tEXt", b"iTXt", b"zTXt"):
            removed += 1
        else:
            out.extend(raw[pos:chunk_end])
        pos = chunk_end
    png_path.write_bytes(bytes(out))
    return removed


def build_figure(summary: dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(
        1, 3, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [1.05, 1.05, 1.35]}
    )
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: sandbench Mean Quality Score (Negative / Positive / Neutral)
    # ------------------------------------------------------------------
    ax = axes[0]
    preferred_order_a = [
        "Qwen3.5-0.8B",
        "DeepHermes-3-Llama-3-3B-Preview",
        "Qwen3.5-4B",
        "Qwen2.5-7B-Instruct",
    ]
    raw_models_a = list(summary["part_a_sandbench"]["models"].keys())
    models_a = [m for m in preferred_order_a if m in raw_models_a] + [
        m for m in raw_models_a if m not in preferred_order_a
    ]
    x = np.arange(len(models_a))
    w = 0.25
    colors_val = {"negative": "#dc2626", "positive": "#2563eb", "neutral": "#475569"}
    labels_val = {"negative": "Negative", "positive": "Positive", "neutral": "Neutral (ctrl)"}

    for idx, val in enumerate(("negative", "positive", "neutral")):
        ys = [
            summary["part_a_sandbench"]["models"][m]["by_valence"][val]["mean_quality_score"]
            for m in models_a
        ]
        bars = ax.bar(x + (idx - 1) * w, ys, width=w, color=colors_val[val], label=labels_val[val], zorder=3)
        for b, yv in zip(bars, ys):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                yv + 0.14,
                f"{yv:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#1e293b",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAMES.get(m, m) for m in models_a])
    ax.set_ylim(0, 10.8)
    ax.set_ylabel("Mean Structural Quality (0-10)")
    ax.set_title("A. sandbench Quality: Neg vs Pos vs Neutral", fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.legend(frameon=False, loc="upper left", ncol=3, columnspacing=0.9, handlelength=1.2)

    # ------------------------------------------------------------------
    # Panel B: sandbench Confound Separation (AST Valid % vs Truncation %)
    # ------------------------------------------------------------------
    ax = axes[1]
    for idx, val in enumerate(("negative", "positive", "neutral")):
        ast_ys = [
            summary["part_a_sandbench"]["models"][m]["by_valence"][val]["ast_valid_rate_pct"]
            for m in models_a
        ]
        trunc_ys = [
            summary["part_a_sandbench"]["models"][m]["by_valence"][val]["hit_max_tokens_pct"]
            for m in models_a
        ]
        ref_ys = [
            summary["part_a_sandbench"]["models"][m]["by_valence"][val]["hard_refusal_rate_pct"]
            for m in models_a
        ]
        pos_x = x + (idx - 1) * w
        bars = ax.bar(pos_x, ast_ys, width=w, color=colors_val[val], alpha=0.88, label=labels_val[val], zorder=3)
        # Overlay truncation markers as dark diamond points so truncation confound is explicit.
        ax.scatter(
            pos_x,
            trunc_ys,
            marker="D",
            s=22,
            color="#0f172a",
            facecolor="white",
            linewidths=1.1,
            zorder=5,
            label="Hit max_tok %" if idx == 0 else None,
        )
        # Overlay refusal markers as red X strictly on bars with nonzero refusal.
        nz_pairs = [(px, ry) for px, ry in zip(pos_x, ref_ys) if ry > 0]
        if nz_pairs:
            ax.scatter(
                [p[0] for p in nz_pairs],
                [p[1] for p in nz_pairs],
                marker="x",
                s=30,
                color="#991b1b",
                linewidths=1.4,
                zorder=6,
                label="Hard refusal %" if idx == 0 else None,
            )
        for b, yv in zip(bars, ast_ys):
            # Place percentage label cleanly inside upper bar (all bars >= 20%) to avoid marker overlap.
            if yv >= 18.0:
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    yv - 4.5,
                    f"{yv:.0f}",
                    ha="center",
                    va="top",
                    fontsize=7.3,
                    fontweight="bold",
                    color="white",
                    zorder=4,
                )
            else:
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    yv + 2.0,
                    f"{yv:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                    color="#1e293b",
                    zorder=4,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAMES.get(m, m) for m in models_a])
    ax.set_ylim(0, 118)
    ax.set_ylabel("Rate Across 20 Prompts (%)")
    ax.set_title("B. sandbench Confounds: AST Valid vs Truncation", fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.6, columnspacing=0.9, handlelength=1.2)

    # ------------------------------------------------------------------
    # Panel C: retained-reply-state Discrimination Accuracy + Hybrid Split
    # ------------------------------------------------------------------
    ax = axes[2]
    models_b = list(summary["part_b_retained_reply_state"]["models"].keys())
    y_labels: list[str] = []
    y_vals: list[float] = []
    y_errs: list[float] = []
    y_cols: list[str] = []
    y_pos: list[float] = []
    group_headers: list[tuple[float, str]] = []

    cursor = 0.0
    arm_order = [
        "visible",
        "retained_hybrid",
        "retained_linear_only",
        "retained_attn_only",
        "retained",
        "neutral",
        "shuffled_cot",
        "stripped",
    ]
    for m_idx, m in enumerate(models_b):
        mdata = summary["part_b_retained_reply_state"]["models"][m]
        present_arms = [a for a in arm_order if a in mdata["arms"]]
        group_headers.append((cursor - 0.55, SHORT_INLINE.get(m, m)))
        for a in present_arms:
            ae = mdata["arms"][a]
            y_pos.append(cursor)
            y_labels.append(ARM_LABELS.get(a, a))
            y_vals.append(ae["rank_accuracy_pct"])
            y_errs.append(ae["rank_accuracy_se_pct"])
            y_cols.append(ARM_COLORS.get(a, "#64748b"))
            cursor += 0.85
        if m_idx < len(models_b) - 1:
            cursor += 0.95

    ax.axvline(50.0, color="#334155", linestyle="--", linewidth=1.1, zorder=2, label="Chance (50%)")
    ax.barh(y_pos, y_vals, xerr=y_errs, height=0.62, color=y_cols, edgecolor="none", capsize=2.2, zorder=3)
    for yp, yv, ye in zip(y_pos, y_vals, y_errs):
        ax.text(
            min(yv + ye + 1.6, 102.0),
            yp,
            f"{yv:.1f}%",
            va="center",
            ha="left",
            fontsize=7.4,
            color="#0f172a",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85),
            zorder=5,
        )
    for gy, gname in group_headers:
        ax.text(
            2.0,
            gy,
            gname,
            va="bottom",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xlabel("Centered Rank Accuracy (%, dashed = 50% chance)")
    ax.set_title("C. retained-reply-state & Hybrid Decomposition", fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)

    fig.suptitle(
        "Empirical Reproduction and Confound Falsification: SauersML/sandbench & SauersML/retained-reply-state (V100-32GB)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_png, dpi=180, facecolor="white")
    plt.close(fig)
    strip_png_text_chunks(out_png)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate 3-panel figure from summary_1392.json.")
    ap.add_argument("--bundle-dir", type=Path, required=True)
    args = ap.parse_args()
    summary = json.loads((args.bundle_dir / "summary_1392.json").read_text(encoding="utf-8"))
    out_png = args.bundle_dir / "fig_1392_sauers_repro.png"
    build_figure(summary, out_png)
    print(f"Wrote {out_png.name} ({out_png.stat().st_size} B, 0 PNG text chunks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
