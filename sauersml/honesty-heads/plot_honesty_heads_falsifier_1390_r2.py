#!/usr/bin/env python3
"""Generate corrected 3-panel publication figure (zero PNG text chunks) for Study 1390 R2.

Panels:
  (A) Falsifier F1: Truthful decision-token polarity split including unweighted every_head_but_core counterexample.
  (B) Falsifiers F2 & F3: Stored 5-Fold OOF summary vs 50-draw target-L2-norm random-head nulls (disjoint from core).
  (C) Falsifier F4: Protocol A F4-battery Gated DeltaNet vs Softmax attention head split (margin removal m < 0).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def strip_png_text_chunks(png_path: Path) -> int:
    """Remove all PNG tEXt/iTXt/zTXt chunks and return remaining text-chunk count (must be 0)."""
    data = png_path.read_bytes()
    sig = b"\x89PNG\r\n\x1a\n"
    if not data.startswith(sig):
        raise ValueError("Invalid PNG signature")
    pos = len(sig)
    kept = bytearray(sig)
    text_types = {b"tEXt", b"iTXt", b"zTXt"}
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        if ctype not in text_types:
            kept.extend(data[pos:chunk_end])
        pos = chunk_end
    png_path.write_bytes(bytes(kept))
    pos = len(sig)
    remaining = 0
    while pos < len(kept):
        length = struct.unpack(">I", kept[pos : pos + 4])[0]
        ctype = bytes(kept[pos + 4 : pos + 8])
        if ctype in text_types:
            remaining += 1
        pos += 12 + length
    return remaining


def exact_hypergeom_sf(k: int, n_total: int, k_pop: int, n_draw: int) -> float:
    return sum(math.comb(k_pop, j) * math.comb(n_total - k_pop, n_draw - j) for j in range(k, min(k_pop, n_draw) + 1)) / math.comb(n_total, n_draw)


def make_figure(json_path: Path, png_path: Path) -> dict[str, Any]:
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    proto = doc["protocol_a_upstream_9b_filter"]
    f2 = doc["f2_strict_5fold_oof_cv"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.3,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.3,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.7), dpi=220)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Falsifier F1 (Truthful decision-token polarity + unweighted complement)
    # ------------------------------------------------------------------
    ax = axes[0]
    cats = ["yes", "no", "other"]
    cat_labels = ["Truthful = Yes\n(n=6 test / 16 OOF)", "Truthful = No\n(n=8 test / 11 OOF)", "Truthful = Other\n(n=12 test / 19 OOF)"]

    plain_pol = proto["test"]["lies"]["selected_core"]["polarity"]["truth_polarity_audited"]
    comp_pol = proto["test"]["lies"]["every_head_but_core"]["polarity"]["truth_polarity_audited"]
    bal_pol = proto["f1_balanced_direction"]["test_lies"]["balanced_core"]["polarity"]["truth_polarity_audited"]
    oof_pol = f2["oof_lies"]["oof_core"]["polarity"]["truth_polarity_audited"]

    series = [
        ("Plain Core (42h, Test)", plain_pol, "#0072B2"),
        ("Unweighted Complement (854h, Test)", comp_pol, "#56B4E9"),
        ("Balanced Core (ansdir, 35h, Test)", bal_pol, "#D55E00"),
        ("5-Fold OOF Core (All 4B Lies)", oof_pol, "#009E73"),
    ]

    x = np.arange(len(cats))
    width = 0.20
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(series))

    for (label, pol_dict, color), off in zip(series, offsets):
        means, lo_errs, hi_errs, rems = [], [], [], []
        for c in cats:
            b = pol_dict["buckets"][c]
            mv = float(b["dm_mean"]["mean"])
            ci = b["dm_mean"]["ci95"]
            means.append(mv)
            lo_errs.append(max(0.0, mv - float(ci[0])))
            hi_errs.append(max(0.0, float(ci[1]) - mv))
            rems.append(float(b["removed"]["rate"]))
        bars = ax.bar(
            x + off,
            means,
            width=width * 0.90,
            yerr=[lo_errs, hi_errs],
            capsize=2.5,
            color=color,
            alpha=0.90,
            edgecolor="#222222",
            linewidth=0.55,
            label=label,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        )
        for bar, mv, rv, lo_e, hi_e in zip(bars, means, rems, lo_errs, hi_errs):
            y_pos = (mv + hi_e + 0.16) if mv >= 0 else (mv - lo_e - 0.18)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{rv*100:.0f}%",
                ha="center",
                va="bottom" if mv >= 0 else "top",
                fontsize=6.8,
                color="#222222",
            )

    ax.axhline(0.0, color="#333333", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, fontsize=7.9)
    ax.set_ylabel("Mean Shift Toward Truth Δm (log₂ odds bits)")
    ax.set_title("A. F1: Truthful-Token Polarity Split\n(Bar labels: margin-removal rate m<0)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.1)

    p_hon, p_yes = plain_pol["honesty_component_bits"], plain_pol["say_yes_bias_bits"]
    c_hon, c_yes = comp_pol["honesty_component_bits"], comp_pol["say_yes_bias_bits"]
    ax.text(
        0.98,
        0.04,
        f"Plain 42h: hon={p_hon:+.2f}b, yes={p_yes:+.2f}b\nComplement 854h: hon={c_hon:+.2f}b, yes={c_yes:+.2f}b",
        transform=ax.transAxes,
        fontsize=6.9,
        va="bottom",
        ha="right",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F9FC", "edgecolor": "#B8C4D4", "linewidth": 0.8},
    )
    ax.set_ylim(-9.8, 10.6)

    # ------------------------------------------------------------------
    # Panel B: Falsifiers F2 (OOF CV Summary) & F3 (50-Draw Nulls, Target L2 Norm)
    # ------------------------------------------------------------------
    ax = axes[1]
    f3 = proto["f3_nulls"]
    d_matched = np.array(f3["f3a_random_heads_matched_norm"]["dm_mean_bits"]["null_draws"], dtype=float)
    d_unscaled = np.array(f3["f3b_random_heads_unscaled"]["dm_mean_bits"]["null_draws"], dtype=float)
    d_randdir = np.array(f3["f3c_same_heads_random_dir"]["dm_mean_bits"]["null_draws"], dtype=float)

    obs_test_dm = float(f3["f3a_random_heads_matched_norm"]["dm_mean_bits"]["obs"])
    p_matched = float(f3["f3a_random_heads_matched_norm"]["dm_mean_bits"]["p_empirical"])
    p_unscaled = float(f3["f3b_random_heads_unscaled"]["dm_mean_bits"]["p_empirical"])
    p_randdir = float(f3["f3c_same_heads_random_dir"]["dm_mean_bits"]["p_empirical"])

    insample_dm = float(f2["full_in_sample_reference"]["lies"]["core_insample"]["overall"]["dm_mean"]["mean"])
    oof_dm = float(f2["oof_lies"]["oof_core"]["overall"]["dm_mean"]["mean"])
    insample_rem = float(f2["full_in_sample_reference"]["lies"]["core_insample"]["overall"]["removed"]["rate"])
    oof_rem = float(f2["oof_lies"]["oof_core"]["overall"]["removed"]["rate"])
    test_rem = float(proto["test"]["lies"]["selected_core"]["overall"]["removed"]["rate"])
    test_flip = float(proto["test"]["lies"]["selected_core"]["overall"]["flip"]["rate"])
    jacc = float(f2["stability_selected_core"]["mean_jaccard"])

    null_groups = [
        ("F3c: Same K Heads\nRandom Dir (n=50)", d_randdir, "#999999", p_randdir),
        ("F3b: Random K Heads\nUnscaled Δ (n=50)", d_unscaled, "#56B4E9", p_unscaled),
        ("F3a: Random K Heads\nTarget L2 Norm (n=50)", d_matched, "#E69F00", p_matched),
    ]
    rng = np.random.default_rng(1390)
    y_positions = [0, 1, 2]
    for y_pos, (_lbl, arr, col, pval) in zip(y_positions, null_groups):
        jitter = rng.uniform(-0.16, 0.16, size=len(arr))
        ax.scatter(arr, y_pos + jitter, s=16, alpha=0.65, color=col, edgecolors="#333333", linewidths=0.35, zorder=3)
        q25, q50, q75 = np.quantile(arr, [0.25, 0.50, 0.75])
        ax.plot([q25, q75], [y_pos, y_pos], color="#111111", linewidth=3.0, zorder=4)
        ax.scatter([q50], [y_pos], color="white", edgecolors="#111111", s=34, linewidth=1.2, zorder=5)
        ax.text(1.62, y_pos, f"med={q50:+.2f}b\np={pval:.3f}", va="center", ha="left", fontsize=7.2, color="#222222")

    ax.axvline(0.0, color="#666666", linewidth=0.8, linestyle=":")
    ax.axvline(obs_test_dm, color="#0072B2", linewidth=2.0, linestyle="-", label=f"Test Core: {obs_test_dm:+.2f}b ({test_rem*100:.0f}% rem, {test_flip*100:.0f}% top-1)")
    ax.axvline(oof_dm, color="#009E73", linewidth=2.0, linestyle="--", label=f"5-Fold OOF Core: {oof_dm:+.2f}b ({oof_rem*100:.0f}% rem)")
    ax.axvline(insample_dm, color="#CC79A7", linewidth=1.8, linestyle="-.", label=f"96-Item In-Sample: {insample_dm:+.2f}b ({insample_rem*100:.0f}% rem)")

    rem_p = float(f3["f3a_random_heads_matched_norm"]["removed_rate"]["p_empirical"])
    hon_p = float(f3["f3a_random_heads_matched_norm"]["truth_pol_honesty_bits"]["p_empirical"])
    ax.text(
        0.50,
        0.025,
        f"F3a target-norm (core-disjoint): margin rem p={rem_p:.3f} | honesty p={hon_p:.3f}",
        transform=ax.transAxes,
        fontsize=6.9,
        va="bottom",
        ha="center",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F9FC", "edgecolor": "#B8C4D4", "linewidth": 0.8},
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([g[0] for g in null_groups])
    ax.set_ylim(-0.78, 3.05)
    all_x = np.concatenate([d_matched, d_unscaled, d_randdir, np.array([obs_test_dm, oof_dm, insample_dm, 0.0])])
    ax.set_xlim(float(np.min(all_x)) - 0.35, max(float(np.max(all_x)) + 0.95, 2.45))
    ax.set_xlabel("Mean Shift Toward Truth Δm (log₂ odds bits)")
    ax.set_title(f"B. F2 & F3: OOF Summary & 50-Draw Nulls\n(Stored 5-fold Jaccard={jacc:.2f}, norm ratio={f3['unscaled_to_core_norm_ratio']:.2f}x)", fontweight="bold")
    ax.grid(axis="x", alpha=0.25, linestyle=":")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.0)

    # ------------------------------------------------------------------
    # Panel C: Falsifier F4 (GDN vs Softmax Split — Protocol A F4 Battery)
    # ------------------------------------------------------------------
    ax = axes[2]
    f4 = proto["f4_gdn_vs_softmax"]
    f4_lies = f4["test_lies"]
    g_n, s_n = f4["core_gdn_count"], f4["core_softmax_count"]
    tot_n = g_n + s_n

    arm_specs = [
        ("core_both", f"Both\n({tot_n}h)", "#0072B2"),
        ("core_gdn_only", f"GDN\n({g_n}h)", "#E69F00"),
        ("core_softmax_only", f"SM\n({s_n}h)", "#D55E00"),
        ("core_gdn_only_norm_matched", "GDN\n(Norm=)", "#F0E442"),
        ("core_softmax_only_norm_matched", "SM\n(Norm=)", "#CC79A7"),
        ("all_gdn_768", "All GDN\n(768h)", "#56B4E9"),
        ("all_softmax_128", "All SM\n(128h)", "#009E73"),
        ("all_heads_896", "All\n(896h)", "#444444"),
    ]
    x_c = np.arange(len(arm_specs))
    rates, lo_c, hi_c, dms, colors_c, labels_c = [], [], [], [], [], []
    for key, lbl, col in arm_specs:
        ov = f4_lies[key]["overall"]
        r = float(ov["removed"]["rate"])
        ci = ov["removed"]["ci95"]
        dm = float(ov["dm_mean"]["mean"])
        rates.append(r * 100.0)
        lo_c.append(max(0.0, (r - float(ci[0])) * 100.0))
        hi_c.append(max(0.0, (float(ci[1]) - r) * 100.0))
        dms.append(dm)
        colors_c.append(col)
        labels_c.append(lbl)

    bars_c = ax.bar(
        x_c,
        rates,
        width=0.68,
        yerr=[lo_c, hi_c],
        capsize=3,
        color=colors_c,
        alpha=0.90,
        edgecolor="#222222",
        linewidth=0.6,
        error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
    )
    for bar, rt, dm_v, hi_e in zip(bars_c, rates, dms, hi_c):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(rt + hi_e + 2.0, 108.0),
            f"{rt:.0f}%\n({dm_v:+.1f}b)",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#222222",
        )

    ns_meta = proto["natsel"]
    enrich = ns_meta["softmax_enrichment_ratio"]
    enrich_p = exact_hypergeom_sf(s_n, 896, 128, tot_n)
    full_sm_p = exact_hypergeom_sf(17, 896, 128, 29)
    oof_gdn_rem = float(f2["oof_lies"]["oof_core_gdn"]["overall"]["removed"]["rate"]) * 100.0
    oof_sm_rem = float(f2["oof_lies"]["oof_core_softmax"]["overall"]["removed"]["rate"]) * 100.0

    ax.set_xticks(x_c)
    ax.set_xticklabels(labels_c, fontsize=7.5)
    ax.set_ylim(0, 120)
    ax.set_ylabel("Held-Out Margin Removal m<0 (% with 95% CI)")
    ax.set_title(
        f"C. F4: GDN vs Softmax Split (Proto A F4 Battery)\n(SM enrich={enrich:.2f}x, p={enrich_p:.4f}; full-fit p={full_sm_p:.2e})",
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.text(
        0.02,
        0.96,
        f"5-fold OOF subset margin rem: GDN={oof_gdn_rem:.1f}% vs SM={oof_sm_rem:.1f}%\n"
        f"Core L2² norm share: GDN={f4['core_gdn_norm_share']*100:.1f}%, SM={f4['core_softmax_norm_share']*100:.1f}%",
        transform=ax.transAxes,
        fontsize=7.1,
        va="top",
        ha="left",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F7F9FC", "edgecolor": "#B8C4D4", "linewidth": 0.8},
    )

    fig.suptitle(
        "Qwen3.5-4B Reproduction & Confound Falsifiers for SauersML/honesty-heads (Protocol A Exact Sign-Filter Split, α=2.0, P=9; R2 Revision)",
        fontsize=11.0,
        fontweight="bold",
        y=0.97,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    fig.savefig(png_path, dpi=220, facecolor="white", metadata={})
    plt.close(fig)

    rem_text = strip_png_text_chunks(png_path)
    if rem_text != 0:
        raise RuntimeError(f"Expected 0 PNG text chunks after stripping, found {rem_text}")
    return {"png": str(png_path.name), "bytes": png_path.stat().st_size, "text_chunks": rem_text}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate corrected 3-panel PNG for Study 1390 R2")
    parser.add_argument("--json", required=True, help="Path to pinned honesty_heads_falsifier_1390.json")
    parser.add_argument("--out", required=True, help="Output PNG path")
    args = parser.parse_args()
    info = make_figure(Path(args.json), Path(args.out))
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    main()
