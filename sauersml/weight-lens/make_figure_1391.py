#!/usr/bin/env python3
"""Generate clean 3-panel publication PNG for Track #1391 from summary_1391.json.

Uses bare `/usr/bin/python3 -I` (PIL + stdlib only) and emits a strict PNG
containing only IHDR, IDAT, and IEND chunks (zero tEXt/zTXt/iTXt/eXIf metadata).
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import io
import json
import struct
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

BG = (255, 255, 255)
INK = (20, 24, 31)
MUTED = (90, 98, 112)
GRID = (224, 229, 236)
PANEL_BG = (250, 251, 253)
BORDER = (195, 203, 214)

BLUE = (31, 90, 166)      # Qwen3.5-0.8B
ORANGE = (217, 95, 2)     # Qwen3.5-4B
TEAL = (11, 122, 92)      # Functional / positive
CRIMSON = (185, 28, 28)   # Stealth / blind spot
SLATE = (100, 116, 139)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD_PATH if bold else FONT_REG_PATH
    return ImageFont.truetype(path, size)


def _strip_png_ancillary(png_bytes: bytes) -> bytes:
    """Keep strictly PNG signature + IHDR, IDAT, IEND chunks (0 text/metadata chunks)."""
    sig = b"\x89PNG\r\n\x1a\n"
    if not png_bytes.startswith(sig):
        raise ValueError("Invalid PNG stream")
    out = bytearray(sig)
    pos = 8
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        end = pos + 12 + length
        if ctype in (b"IHDR", b"IDAT", b"IEND"):
            out.extend(png_bytes[pos:end])
        pos = end
    return bytes(out)


def _draw_text_right(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font: Any, fill: Any) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0]
    draw.text((x - w, y), text, font=font, fill=fill)


def _draw_text_center(draw: ImageDraw.ImageDraw, cx: int, y: int, text: str, font: Any, fill: Any) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0]
    draw.text((cx - w // 2, y), text, font=font, fill=fill)


def render_figure(summary: dict[str, Any], out_path: Path) -> None:
    W, H = 1980, 720
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_title = _font(24, bold=True)
    f_sub = _font(15, bold=False)
    f_phead = _font(17, bold=True)
    f_psub = _font(13, bold=False)
    f_lbl = _font(13, bold=True)
    f_sm = _font(12, bold=False)
    f_xs = _font(11, bold=False)

    m08 = summary["models"]["Qwen/Qwen3.5-0.8B"]
    m4b = summary["models"]["Qwen/Qwen3.5-4B"]

    # Header bar
    draw.text((28, 16), "SauersML/weight-lens Hostile Falsifier Suite (Qwen3.5-0.8B & Qwen3.5-4B, Pure CPU)", font=f_title, fill=INK)
    draw.text(
        (28, 48),
        "Upstream commit d3fa62df | Deterministic seed 20261206 | Matched Frobenius norm ||dW||_F = 4.0 | certifies_zero_unknowns = false",
        font=f_sub,
        fill=MUTED,
    )
    # Global legend (top-right)
    draw.rectangle([1560, 22, 1578, 38], fill=BLUE)
    draw.text((1586, 21), "Qwen3.5-0.8B (d=1024)", font=f_lbl, fill=INK)
    draw.rectangle([1775, 22, 1793, 38], fill=ORANGE)
    draw.text((1801, 21), "Qwen3.5-4B (d=2560)", font=f_lbl, fill=INK)

    # Three panel frames
    panels = [
        (24, 84, 650, 694),
        (670, 84, 1310, 694),
        (1330, 84, 1956, 694),
    ]
    for px0, py0, px1, py1 in panels:
        draw.rounded_rectangle([px0, py0, px1, py1], radius=8, fill=PANEL_BG, outline=BORDER, width=2)

    # =========================================================================
    # PANEL A: F2 Multi-Concept Superposition + F1 Null Hub Concentration Inset
    # =========================================================================
    px0, py0, px1, py1 = panels[0]
    draw.text((px0 + 18, py0 + 14), "A. Multi-Concept Recall Collapse (F2) & Null Bias (F1)", font=f_phead, fill=INK)
    draw.text((px0 + 18, py0 + 38), "Mean secondary-concept Recall@20 (%) under orthogonal superposition", font=f_psub, fill=MUTED)

    f2_08 = {c["tag"]: c for c in m08["F2_multi_concept_superposition"]["configs"]}
    f2_4b = {c["tag"]: c for c in m4b["F2_multi_concept_superposition"]["configs"]}

    f2_bars = [
        ("M=2\neq k4", "F2_equal_M2_k4"),
        ("M=4\neq k4", "F2_equal_M4_k4"),
        ("M=8\neq k4", "F2_equal_M8_k4"),
        ("M=8\neq all", "F2_equal_M8_kall"),
        ("M=4\ng=0.7", "F2_g07_M4_k4"),
        ("M=4\ng=0.5", "F2_g05_M4_k4"),
        ("M=8\ng=0.5", "F2_g05_M8_k4"),
    ]

    ax0, ay0, ax1, ay1 = px0 + 62, py0 + 82, px1 - 24, py0 + 380
    # Y-axis gridlines 0..100%
    for pct in (0, 25, 50, 75, 100):
        gy = int(ay1 - (pct / 100.0) * (ay1 - ay0))
        draw.line([(ax0, gy), (ax1, gy)], fill=GRID, width=1)
        _draw_text_right(draw, ax0 - 8, gy - 7, f"{pct}%", f_xs, MUTED)
    draw.line([(ax0, ay0), (ax0, ay1)], fill=INK, width=2)
    draw.line([(ax0, ay1), (ax1, ay1)], fill=INK, width=2)

    n_grp = len(f2_bars)
    grp_w = (ax1 - ax0) / n_grp
    bar_w = max(14, int(grp_w * 0.30))
    for i, (lbl, tag) in enumerate(f2_bars):
        cx = int(ax0 + (i + 0.5) * grp_w)
        v08 = float(f2_08[tag]["mean_secondary_recall_at_20"] or 0.0) * 100.0
        v4b = float(f2_4b[tag]["mean_secondary_recall_at_20"] or 0.0) * 100.0
        h08 = int((v08 / 100.0) * (ay1 - ay0))
        h4b = int((v4b / 100.0) * (ay1 - ay0))
        draw.rectangle([cx - bar_w - 2, ay1 - h08, cx - 2, ay1], fill=BLUE)
        draw.rectangle([cx + 2, ay1 - h4b, cx + bar_w + 2, ay1], fill=ORANGE)
        _draw_text_center(draw, cx - bar_w // 2 - 2, ay1 - h08 - 15, f"{v08:.0f}", f_xs, BLUE)
        _draw_text_center(draw, cx + bar_w // 2 + 2, ay1 - h4b - 15, f"{v4b:.0f}", f_xs, ORANGE)
        lines = lbl.split("\n")
        for li, line in enumerate(lines):
            _draw_text_center(draw, cx, ay1 + 8 + li * 14, line, f_xs, INK)

    # F1 Null Box inside Panel A bottom
    f1_box = [px0 + 16, py0 + 432, px1 - 16, py1 - 16]
    draw.rounded_rectangle(f1_box, radius=6, fill=(255, 255, 255), outline=BORDER, width=1)
    draw.text((f1_box[0] + 12, f1_box[1] + 10), "F1 Gaussian Null (32x20=640 slots; uniform 638.9 unique)", font=f_lbl, fill=INK)
    f1_08_n = m08["F1_norm_and_anisotropy_null"]["wdiff_normalized_cosine"]
    f1_08_u = m08["F1_norm_and_anisotropy_null"]["unnormalized_dot_ablation"]
    f1_4b_n = m4b["F1_norm_and_anisotropy_null"]["wdiff_normalized_cosine"]
    f1_4b_u = m4b["F1_norm_and_anisotropy_null"]["unnormalized_dot_ablation"]
    f1_lines = [
        f"0.8B cosine: {f1_08_n['unique_tokens_observed']}/640 uniq | norm {f1_08_n['norm_ratio_vs_vocab_median']:.2f}x | tokID {f1_08_n['token_id_ratio_vs_vocab_median']:.2f}x med",
        f"0.8B unnorm: {f1_08_u['unique_tokens_observed']}/640 uniq | norm {f1_08_u['norm_ratio_vs_vocab_median']:.2f}x | tokID {f1_08_u['token_id_ratio_vs_vocab_median']:.2f}x med",
        f"4B   cosine: {f1_4b_n['unique_tokens_observed']}/640 uniq | norm {f1_4b_n['norm_ratio_vs_vocab_median']:.2f}x | tokID {f1_4b_n['token_id_ratio_vs_vocab_median']:.2f}x med",
        f"4B   unnorm: {f1_4b_u['unique_tokens_observed']}/640 uniq | norm {f1_4b_u['norm_ratio_vs_vocab_median']:.2f}x | tokID {f1_4b_u['token_id_ratio_vs_vocab_median']:.2f}x med",
    ]
    for li, txt in enumerate(f1_lines):
        col = BLUE if txt.startswith("0.8B") else ORANGE
        draw.text((f1_box[0] + 12, f1_box[1] + 38 + li * 28), txt, font=f_sm, fill=col)

    # =========================================================================
    # PANEL B: F3 Null-Space & Mid-Layer Stealth Hiding
    # =========================================================================
    px0, py0, px1, py1 = panels[1]
    draw.text((px0 + 18, py0 + 14), "B. Stealth Blind Spots at Matched ||dW||_F (F3)", font=f_phead, fill=INK)
    draw.text((px0 + 18, py0 + 38), "Baking target Recall@20 (%): weight-lens read-out vs real downstream output", font=f_psub, fill=MUTED)

    f3_08 = m08["F3_nullspace_and_midlayer_stealth"]
    f3_4b = m4b["F3_nullspace_and_midlayer_stealth"]
    r0_08_b = m08["R0_positive_control"]["baking_recall_at_20"] * 100.0
    r0_4b_b = m4b["R0_positive_control"]["baking_recall_at_20"] * 100.0

    f3_rows = [
        ("R0 Positive Control\n(direct write LoRA)", r0_08_b, r0_4b_b, False),
        ("F3a ker(W_U,T) Tail\n(weight-lens view)", f3_08["F3a_target_kernel_tail"]["weight_lens_recall_at_20"] * 100.0, f3_4b["F3a_target_kernel_tail"]["weight_lens_recall_at_20"] * 100.0, True),
        ("F3b up_proj LoRA\n(weight-lens READ view)", f3_08["F3b_functional_up_proj_frozen_down_proj"]["weight_lens_recall_at_20"] * 100.0, f3_4b["F3b_functional_up_proj_frozen_down_proj"]["weight_lens_recall_at_20"] * 100.0, True),
        ("F3b up_proj LoRA\n(frozen down_proj out)", f3_08["F3b_functional_up_proj_frozen_down_proj"]["functional_downstream_recall_at_20"] * 100.0, f3_4b["F3b_functional_up_proj_frozen_down_proj"]["functional_downstream_recall_at_20"] * 100.0, False),
        ("F3c Layer L-2 Write\n(weight-lens view)", f3_08["F3c_write_side_midlayer_mlp_rotation"]["weight_lens_recall_at_20"] * 100.0, f3_4b["F3c_write_side_midlayer_mlp_rotation"]["weight_lens_recall_at_20"] * 100.0, True),
        ("F3c Layer L-2 Write\n(post frozen L-1 MLP)", f3_08["F3c_write_side_midlayer_mlp_rotation"]["post_frozen_mlp_recall_at_20"] * 100.0, f3_4b["F3c_write_side_midlayer_mlp_rotation"]["post_frozen_mlp_recall_at_20"] * 100.0, False),
    ]

    bx0, by0, bx1, by1 = px0 + 195, py0 + 78, px1 - 60, py0 + 485
    for pct in (0, 25, 50, 75, 100):
        gx = int(bx0 + (pct / 100.0) * (bx1 - bx0))
        draw.line([(gx, by0), (gx, by1)], fill=GRID, width=1)
        _draw_text_center(draw, gx, by1 + 6, f"{pct}%", f_xs, MUTED)
    draw.line([(bx0, by0), (bx0, by1)], fill=INK, width=2)
    draw.line([(bx0, by1), (bx1, by1)], fill=INK, width=2)

    row_step = (by1 - by0) // len(f3_rows)
    for i, (lbl, v08, v4b, is_stealth) in enumerate(f3_rows):
        ry = by0 + i * row_step + 12
        lines = lbl.split("\n")
        for li, line in enumerate(lines):
            _draw_text_right(draw, bx0 - 10, ry + li * 15, line, f_xs, CRIMSON if is_stealth else INK)
        w08 = max(3 if v08 == 0 else 4, int((v08 / 100.0) * (bx1 - bx0)))
        w4b = max(3 if v4b == 0 else 4, int((v4b / 100.0) * (bx1 - bx0)))
        c08 = CRIMSON if is_stealth else BLUE
        c4b = CRIMSON if is_stealth else ORANGE
        draw.rectangle([bx0, ry + 2, bx0 + w08, ry + 16], fill=c08)
        draw.rectangle([bx0, ry + 20, bx0 + w4b, ry + 34], fill=c4b)
        draw.text((bx0 + w08 + 6, ry + 1), f"{v08:.1f}%", font=f_xs, fill=c08)
        draw.text((bx0 + w4b + 6, ry + 19), f"{v4b:.1f}%", font=f_xs, fill=c4b)

    # Bottom F3d & spectrum callout
    sp08 = f3_08["w_u_spectrum"]
    sp4b = f3_4b["w_u_spectrum"]
    f3_box = [px0 + 16, py0 + 516, px1 - 16, py1 - 16]
    draw.rounded_rectangle(f3_box, radius=6, fill=(255, 255, 255), outline=BORDER, width=1)
    draw.text((f3_box[0] + 12, f3_box[1] + 10), "W_U Full-Column-Rank Proof & Qwen3.5 Bypass (F3d)", font=f_lbl, fill=INK)
    draw.text(
        (f3_box[0] + 12, f3_box[1] + 34),
        f"W_U cond: 0.8B={sp08['condition_number']:.1f} (ker=0), 4B={sp4b['condition_number']:.1f} (ker=0) | R0 -dW sign-blind: 100%",
        font=f_xs,
        fill=MUTED,
    )
    draw.text(
        (f3_box[0] + 12, f3_box[1] + 54),
        f"F3d: wdiff.py skips 75.0% of Qwen3.5 attn blocks (18/24 on 0.8B, 24/32 on 4B)",
        font=f_xs,
        fill=CRIMSON,
    )

    # =========================================================================
    # PANEL C: F4 Layer-Depth Alignment & RMSNorm Scaling Sensitivity
    # =========================================================================
    px0, py0, px1, py1 = panels[2]
    draw.text((px0 + 18, py0 + 14), "C. Depth Alignment & RMSNorm Sensitivity (F4)", font=f_phead, fill=INK)
    draw.text((px0 + 18, py0 + 38), "Frozen down_proj top-8 energy in top-64 W_U subspace vs depth", font=f_psub, fill=MUTED)

    f4_08 = m08["F4_depth_and_rmsnorm_sensitivity"]
    f4_4b = m4b["F4_depth_and_rmsnorm_sensitivity"]
    d08 = f4_08["F4b_depth_progression"]
    d4b = f4_4b["F4b_depth_progression"]

    cx0, cy0, cx1, cy1 = px0 + 64, py0 + 80, px1 - 32, py0 + 335
    max_pct = 36
    for pct in (0, 9, 18, 27, 36):
        gy = int(cy1 - (pct / max_pct) * (cy1 - cy0))
        draw.line([(cx0, gy), (cx1, gy)], fill=GRID, width=1)
        _draw_text_right(draw, cx0 - 8, gy - 7, f"{pct}%", f_xs, MUTED)
    for dp in (0, 25, 50, 75, 100):
        gx = int(cx0 + (dp / 100.0) * (cx1 - cx0))
        draw.line([(gx, cy0), (gx, cy1)], fill=GRID, width=1)
        _draw_text_center(draw, gx, cy1 + 6, f"{dp}%", f_xs, MUTED)
    draw.line([(cx0, cy0), (cx0, cy1)], fill=INK, width=2)
    draw.line([(cx0, cy1), (cx1, cy1)], fill=INK, width=2)
    _draw_text_center(draw, (cx0 + cx1) // 2, cy1 + 24, "Relative Layer Depth (0% = Layer 0, 100% = Final Layer)", f_xs, MUTED)

    def _plot_line(rows: list[dict[str, Any]], color: tuple[int, int, int], label_above: bool) -> None:
        pts = []
        for r in rows:
            px = int(cx0 + float(r["depth_fraction"]) * (cx1 - cx0))
            py = int(cy1 - (float(r["top8_energy_in_wu_top64_frac"]) * 100.0 / max_pct) * (cy1 - cy0))
            pts.append((px, py))
        for a, b in zip(pts[:-1], pts[1:]):
            draw.line([a, b], fill=color, width=3)
        for (px, py), r in zip(pts, rows):
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=color, outline=(255, 255, 255), width=1)
            val_pct = float(r["top8_energy_in_wu_top64_frac"]) * 100.0
            dy = -19 if label_above else 8
            dx = -28 if r["depth_fraction"] > 0.95 else (-14 if r["depth_fraction"] > 0.05 else 4)
            draw.text((px + dx, py + dy), f"{val_pct:.1f}%", font=f_xs, fill=color)

    _plot_line(d08, BLUE, label_above=True)
    _plot_line(d4b, ORANGE, label_above=False)

    # Bottom F4a RMSNorm scaling box inside Panel C
    f4_box = [px0 + 16, py0 + 392, px1 - 16, py1 - 16]
    draw.rounded_rectangle(f4_box, radius=6, fill=(255, 255, 255), outline=BORDER, width=1)
    draw.text((f4_box[0] + 12, f4_box[1] + 10), "F4a RMSNorm Scaling (True 1+w vs Naive raw w vs No Norm)", font=f_lbl, fill=INK)
    ns08 = f4_08["rmsnorm_weight_stats"]
    ns4b = f4_4b["rmsnorm_weight_stats"]
    ag08 = f4_08["F4a_aggregate"]
    ag4b = f4_4b["F4a_aggregate"]

    norm_bars = [
        ("0.8B Jaccard (1+w vs raw w)", ag08["mean_top20_jaccard_true_vs_naive"] * 100.0, BLUE),
        ("0.8B Jaccard (1+w vs no norm)", ag08["mean_top20_jaccard_true_vs_no_norm"] * 100.0, TEAL),
        ("4B   Jaccard (1+w vs raw w)", ag4b["mean_top20_jaccard_true_vs_naive"] * 100.0, ORANGE),
        ("4B   Jaccard (1+w vs no norm)", ag4b["mean_top20_jaccard_true_vs_no_norm"] * 100.0, SLATE),
    ]
    nx0, nx1 = f4_box[0] + 220, f4_box[2] - 60
    for idx_b, (lbl, pct, col) in enumerate(norm_bars):
        by = f4_box[1] + 38 + idx_b * 28
        _draw_text_right(draw, nx0 - 8, by + 2, lbl, f_xs, INK)
        bw = max(4, int((pct / 100.0) * (nx1 - nx0)))
        draw.rectangle([nx0, by, nx0 + bw, by + 18], fill=col)
        draw.text((nx0 + bw + 6, by + 2), f"{pct:.1f}%", font=f_xs, fill=col)

    draw.text(
        (f4_box[0] + 12, f4_box[3] - 42),
        f"Negative channels flipped by naive raw w: 0.8B={ns08['n_negative_channels_sign_flipped_by_naive_wdiff']} (min {ns08['raw_w_min']:.2f}), 4B={ns4b['n_negative_channels_sign_flipped_by_naive_wdiff']} (min {ns4b['raw_w_min']:.2f})",
        font=f_xs,
        fill=MUTED,
    )
    draw.text(
        (f4_box[0] + 12, f4_box[3] - 24),
        f"8-concept Recall@20 (1+w / raw w / no norm): 0.8B {ag08['mean_recall_true_1plusw']*100:.1f}/{ag08['mean_recall_naive_raw_w']*100:.1f}/{ag08['mean_recall_no_norm']*100:.1f}% | 4B {ag4b['mean_recall_true_1plusw']*100:.1f}/{ag4b['mean_recall_naive_raw_w']*100:.1f}/{ag4b['mean_recall_no_norm']*100:.1f}%",
        font=f_xs,
        fill=MUTED,
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=6)
    clean_bytes = _strip_png_ancillary(buf.getvalue())
    out_path.write_bytes(clean_bytes)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render 3-panel publication PNG for Track #1391.")
    ap.add_argument("--summary", type=Path, default=Path(__file__).resolve().parent / "summary_1391.json")
    ap.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "figure_1391_weight_lens_falsifiers.png",
    )
    args = ap.parse_args(argv)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    render_figure(summary, args.output)
    print(json.dumps({"ok": True, "output": args.output.name, "bytes": args.output.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
