"""Generate RoALT-Style Obsidian Dark Executive PowerPoint Presentation (16:9, 12 Slides).

Reads:
- report_config.json (Nama Kelompok, Anggota, NIM, Kelas, Prodi)
- outputs/metrics_summary.json (5-Fold CV metrics, 8-model comparison, co-cluster matrix, case studies)
- outputs/screenshots/*.png (live RoALT-style UI screenshots)

Generates:
- outputs/charts/slides/*.png (dark-theme 300-DPI charts seamlessly matching #141416 slide cards)
- presentation/Presentasi_SPR_Soft_CoClustering.pptx (editable 12-slide 16:9 deck with speaker notes)

Run with:
    python generate_ppt.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "report_config.json"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "metrics_summary.json"
SLIDE_CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts" / "slides"
SCREENSHOTS_DIR = PROJECT_ROOT / "outputs" / "screenshots"
OUT_DIR = PROJECT_ROOT / "presentation"
OUT_PPTX = OUT_DIR / "Presentasi_SPR_Soft_CoClustering.pptx"

GITHUB_REPO_URL = "https://github.com/Tedyy1/tugas-spr-coclustering"

# ==============================================================================
# RoALT Obsidian Design Tokens
# ==============================================================================
C_GROUND = RGBColor(0x0A, 0x0A, 0x0A)     # #0A0A0A canvas
C_CARD = RGBColor(0x14, 0x14, 0x16)       # #141416 elevated surface
C_WELL = RGBColor(0x1D, 0x1D, 0x21)       # #1D1D21 inset surface
C_BORDER = RGBColor(0x2A, 0x2A, 0x30)     # subtle hairline border
C_BORDER_HI = RGBColor(0x45, 0x45, 0x50)  # highlight border
C_WHITE = RGBColor(0xF5, 0xF5, 0xF5)      # pure RoALT active accent
C_FG = RGBColor(0xED, 0xED, 0xED)         # primary text
C_FG2 = RGBColor(0xB0, 0xB0, 0xB8)        # secondary text
C_FG3 = RGBColor(0x82, 0x82, 0x8D)        # muted caption text
C_DARK = RGBColor(0x0A, 0x0A, 0x0A)       # text on white pill

C_OK = RGBColor(0x4A, 0xDE, 0x80)         # emerald #4ADE80
C_OK_BG = RGBColor(0x12, 0x2B, 0x1E)      # tinted emerald pill bg
C_INFO = RGBColor(0x60, 0xA5, 0xFA)       # sky #60A5FA
C_INFO_BG = RGBColor(0x13, 0x22, 0x36)    # tinted sky pill bg
C_AMBER = RGBColor(0xFB, 0x92, 0x3C)      # amber #FB923C
C_AMBER_BG = RGBColor(0x2E, 0x1C, 0x11)   # tinted amber pill bg
C_VIOLET = RGBColor(0xC0, 0x84, 0xFC)     # violet #C084FC
C_ROSE = RGBColor(0xF8, 0x71, 0x71)       # coral/rose #F87171

FONT_UI = "Segoe UI"
FONT_MONO = "Consolas"

# Hex equivalents for Matplotlib dark slide charts
HEX_CARD = "#141416"
HEX_FG = "#EDEDED"
HEX_FG2 = "#A1A1AA"
HEX_GRID = "#27272C"
HEX_OK = "#4ADE80"
HEX_INFO = "#60A5FA"
HEX_AMBER = "#FB923C"
HEX_VIOLET = "#C084FC"
HEX_ROSE = "#F87171"
HEX_MUTED = "#52525B"


# ==============================================================================
# STEP 1: DARK-THEME 300-DPI CHARTS MATCHING SLIDE CARDS
# ==============================================================================
def setup_dark_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.facecolor": HEX_CARD,
            "axes.facecolor": HEX_CARD,
            "axes.edgecolor": "#323238",
            "axes.labelcolor": HEX_FG,
            "text.color": HEX_FG,
            "xtick.color": HEX_FG2,
            "ytick.color": HEX_FG2,
            "grid.color": HEX_GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )


def generate_dark_slide_charts(data: dict[str, Any]) -> None:
    SLIDE_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    setup_dark_mpl()

    ds = data["dataset_stats"]
    best = data["best_model"]
    exps = data["experiments"]
    cs = best["cluster_summary"]

    # ------------------------------------------------------------------
    # Chart 1: Dark 2-Panel EDA (Rating Distribution + Top 10 Genres)
    # ------------------------------------------------------------------
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.8), dpi=300)
    ax = axes[0]
    r_keys = [float(k) for k in ds["rating_distribution"].keys()]
    r_vals = list(ds["rating_distribution"].values())
    cols = [HEX_MUTED if k < 3.5 else HEX_OK for k in r_keys]
    bars = ax.bar([f"{k:.1f}" for k in r_keys], r_vals, color=cols, width=0.68, edgecolor="none")
    ax.set_title("Distribusi Rating Pengguna (100.836 Ratings)", fontsize=11.5, fontweight="bold", color=HEX_FG, pad=10)
    ax.set_xlabel("Skala Rating (0.5 – 5.0)", fontsize=9.5, color=HEX_FG2)
    ax.set_ylabel("Jumlah Rating", fontsize=9.5, color=HEX_FG2)
    ax.grid(axis="y", alpha=0.65)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bars, r_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 520, f"{v/1000:.1f}k" if v >= 1000 else str(v), ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=HEX_FG)
    ax.set_ylim(0, max(r_vals) * 1.18)
    ax.legend(
        handles=[Patch(facecolor=HEX_OK, label="Relevan (≥ 3.5)"), Patch(facecolor=HEX_MUTED, label="Kurang Relevan (< 3.5)")],
        frameon=True, facecolor="#1D1D21", edgecolor="#323238", fontsize=8.5, loc="upper left", labelcolor=HEX_FG,
    )

    ax2 = axes[1]
    top_g = list(ds["top_genres"].items())[:10][::-1]
    gn = [g[0] for g in top_g]
    gc = [g[1] for g in top_g]
    y_pos = np.arange(len(gn))
    bar_cols = [HEX_INFO if i >= 7 else "#3B82F6" if i >= 4 else "#3F3F46" for i in range(len(gn))]
    bars2 = ax2.barh(y_pos, gc, color=bar_cols, height=0.68)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(gn, fontsize=9, color=HEX_FG)
    ax2.set_title("10 Genre Terbanyak di Katalog MovieLens", fontsize=11.5, fontweight="bold", color=HEX_FG, pad=10)
    ax2.set_xlabel("Jumlah Film", fontsize=9.5, color=HEX_FG2)
    ax2.grid(axis="x", alpha=0.65)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for b, v in zip(bars2, gc):
        ax2.text(v + 65, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", ha="left", fontsize=8.2, fontweight="bold", color=HEX_FG)
    ax2.set_xlim(0, max(gc) * 1.17)

    plt.tight_layout(pad=1.6)
    plt.savefig(SLIDE_CHARTS_DIR / "slide_01_eda.png", dpi=300, facecolor=HEX_CARD)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 2: Dark Convergence Curve (Compact for Slide 5)
    # ------------------------------------------------------------------
    hist = cs["training_rmse_history"]
    ep = list(range(len(hist)))
    fig, ax = plt.subplots(figsize=(6.4, 2.75), dpi=300)
    ax.axvline(2.5, color=HEX_AMBER, linestyle=":", linewidth=1.3)
    ax.text(2.85, min(hist) + 0.002, "Warm-Start → Soft EM (β=0.6)", fontsize=7.8, color=HEX_AMBER, fontweight="bold")
    ax.plot(ep, hist, marker="o", markersize=4.2, linewidth=2.1, color=HEX_OK, markerfacecolor=HEX_CARD, markeredgewidth=1.6)
    ax.fill_between(ep, hist, min(hist) - 0.005, color=HEX_OK, alpha=0.10)
    ax.annotate(f"Ep 0: {hist[0]:.4f}", xy=(0, hist[0]), xytext=(3.2, hist[0] - 0.004), fontsize=8, fontweight="bold", color=HEX_AMBER, arrowprops=dict(arrowstyle="->", color=HEX_AMBER, lw=1.0))
    ax.annotate(f"Ep 25: {hist[-1]:.4f}", xy=(ep[-1], hist[-1]), xytext=(16.2, hist[-1] + 0.017), fontsize=8.2, fontweight="bold", color=HEX_OK, arrowprops=dict(arrowstyle="->", color=HEX_OK, lw=1.0))
    ax.set_title("Kurva Konvergensi Training RMSE (25 Epoch)", fontsize=10.5, fontweight="bold", color=HEX_FG, pad=7)
    ax.set_xlabel("Iterasi / Epoch", fontsize=8.8, color=HEX_FG2)
    ax.set_ylabel("Training RMSE", fontsize=8.8, color=HEX_FG2)
    ax.grid(True, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=1.0)
    plt.savefig(SLIDE_CHARTS_DIR / "slide_02_convergence.png", dpi=300, facecolor=HEX_CARD)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 3: Dark 5-Fold CV Stability Lines (for Slide 7)
    # ------------------------------------------------------------------
    folds = best["cv"]["folds"]
    flbl = [f"Fold {f['fold']}" for f in folds]
    fig, ax = plt.subplots(figsize=(5.7, 3.6), dpi=300)
    series = [
        ("rmse", "RMSE", HEX_AMBER, "o"),
        ("ndcg_at_10", "NDCG@10", HEX_OK, "s"),
        ("precision_at_10", "Precision@10", HEX_INFO, "^"),
        ("mae", "MAE", HEX_VIOLET, "D"),
        ("recall_at_10", "Recall@10", HEX_ROSE, "v"),
    ]
    for key, lbl, col, mk in series:
        vals = [f[key] for f in folds]
        ax.plot(flbl, vals, marker=mk, linewidth=2.1, markersize=5.8, color=col, label=f"{lbl} ({np.mean(vals):.4f})")
        for i, v in enumerate(vals):
            off = 7 if key in ("rmse", "ndcg_at_10", "mae") else -12
            if key == "precision_at_10":
                off = -12
            ax.annotate(f"{v:.3f}", (flbl[i], v), textcoords="offset points", xytext=(0, off), ha="center", fontsize=7.0, fontweight="bold", color=col)
    ax.set_ylim(0.46, 0.94)
    ax.set_title("Stabilitas 5-Fold Cross-Validation Antar Fold", fontsize=10.8, fontweight="bold", color=HEX_FG, pad=8)
    ax.set_ylabel("Nilai Metrik", fontsize=9, color=HEX_FG2)
    ax.grid(True, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#1D1D21", edgecolor="#323238", fontsize=7.4, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, labelcolor=HEX_FG)
    plt.tight_layout(pad=1.0)
    plt.savefig(SLIDE_CHARTS_DIR / "slide_03_cv_folds.png", dpi=300, facecolor=HEX_CARD, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 4: Dark 8-Model Comparison (RMSE + Precision@10, for Slide 8)
    # ------------------------------------------------------------------
    labels = [e["short_label"] for e in exps]
    rmses = [e["summary"]["rmse_mean"] for e in exps]
    precs = [e["summary"]["precision_at_10_mean"] for e in exps]
    y_pos = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.7), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})
    ax = axes[0]
    bcols = [HEX_OK if e["label"] == best["label"] else (HEX_ROSE if e["type"] == "baseline" else (HEX_AMBER if e["type"] == "hard_coclustering" else HEX_INFO)) for e in exps]
    bars = ax.barh(y_pos, rmses, height=0.62, color=bcols)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.4, color=HEX_FG)
    ax.invert_yaxis()
    ax.set_xlim(0.78, 1.09)
    ax.set_title("RMSE (Lebih Rendah = Baik)", fontsize=10.2, fontweight="bold", color=HEX_FG, pad=8)
    ax.grid(axis="x", alpha=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bars, rmses):
        ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.0, fontweight="bold", color=HEX_FG)

    ax2 = axes[1]
    pcols = [HEX_OK if e["label"] == best["label"] else "#3B82F6" for e in exps]
    bars2 = ax2.barh(y_pos, precs, height=0.62, color=pcols)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(labels))
    ax2.invert_yaxis()
    ax2.set_xlim(0.48, 0.84)
    ax2.set_title("Precision@10 (Lebih Tinggi = Baik)", fontsize=10.2, fontweight="bold", color=HEX_FG, pad=8)
    ax2.grid(axis="x", alpha=0.55)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for b, v in zip(bars2, precs):
        ax2.text(v + 0.006, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.0, fontweight="bold", color=HEX_FG)

    plt.tight_layout(pad=1.2)
    plt.savefig(SLIDE_CHARTS_DIR / "slide_04_model_comp.png", dpi=300, facecolor=HEX_CARD)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 5: Dark 8x8 Co-Cluster Affinity Heatmap (for Slide 9)
    # ------------------------------------------------------------------
    delta = np.array(cs["cocluster_delta"])
    u_sizes = cs["user_cluster_sizes"]
    i_sizes = cs["item_cluster_sizes"]
    rlbl = [f"U-Cl.{c+1} ({u_sizes[c]})" for c in range(cs["n_cltr_u"])]
    clbl = [f"I-Cl.{c+1}\n({i_sizes[c]})" for c in range(cs["n_cltr_i"])]

    cmap = sns.diverging_palette(10, 145, s=75, l=48, center="dark", as_cmap=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.75), dpi=300)
    hm = sns.heatmap(
        delta,
        annot=True,
        fmt="+.2f",
        cmap=cmap,
        center=0.0,
        vmin=-1.05,
        vmax=0.65,
        xticklabels=clbl,
        yticklabels=rlbl,
        linewidths=1.0,
        linecolor=HEX_CARD,
        cbar_kws={"label": "Afinitas Interaksi Δ"},
        annot_kws={"size": 8.4, "weight": "bold", "color": "#FFFFFF"},
        ax=ax,
    )
    ax.set_title("Matriks Afinitas Co-Cluster Δ (8 User × 8 Item Clusters)", fontsize=10.8, fontweight="bold", color=HEX_FG, pad=10)
    cbar = hm.collections[0].colorbar
    cbar.ax.yaxis.label.set_color(HEX_FG2)
    cbar.ax.tick_params(colors=HEX_FG2, labelsize=8)
    plt.yticks(rotation=0, fontsize=8.2, color=HEX_FG)
    plt.xticks(rotation=0, fontsize=7.8, color=HEX_FG)
    plt.tight_layout(pad=1.0)
    plt.savefig(SLIDE_CHARTS_DIR / "slide_05_heatmap.png", dpi=300, facecolor=HEX_CARD)
    plt.close(fig)


# ==============================================================================
# STEP 2: PPTX PRIMITIVES & LAYOUT HELPERS
# ==============================================================================
def set_slide_bg(slide, color: RGBColor = C_GROUND) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor = C_CARD,
    border_color: RGBColor | None = C_BORDER,
    border_pt: float = 1.0,
    shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
    radius: float | None = None,
):
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    if border_color is not None:
        sh.line.color.rgb = border_color
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    if radius is not None and len(sh.adjustments) > 0:
        sh.adjustments[0] = radius
    return sh


def add_text(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    font_size: float = 13,
    color: RGBColor = C_FG,
    bold: bool = False,
    italic: bool = False,
    font_name: str = FONT_UI,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    line_spacing: float = 1.18,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def add_pill(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    bg: RGBColor = C_WELL,
    fg: RGBColor = C_FG,
    border: RGBColor | None = C_BORDER,
    font_size: float = 10.5,
    bold: bool = True,
    font_name: str = FONT_UI,
):
    sh = add_rect(slide, x, y, w, h, fill_color=bg, border_color=border, border_pt=0.9, radius=0.49)
    tf = sh.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0)
    tf.margin_bottom = Inches(0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = fg
    return sh


def add_bullets(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list[tuple[str, str]],
    font_size: float = 12,
    bullet_color: RGBColor = C_OK,
    space_after: float = 7,
):
    """Add crisp bold-lead bullet items."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.22

        r_dot = p.add_run()
        r_dot.text = "●  "
        r_dot.font.name = FONT_UI
        r_dot.font.size = Pt(max(8.5, font_size - 3))
        r_dot.font.color.rgb = bullet_color

        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT_UI
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = C_FG

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT_UI
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = C_FG2
    return tb


def add_image_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float):
    """Place an image centered inside (x, y, max_w, max_h) preserving exact aspect ratio."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = max_w / max_h
    if ratio > box_ratio:
        w = max_w
        h = max_w / ratio
    else:
        h = max_h
        w = max_h * ratio
    px = x + (max_w - w) / 2.0
    py = y + (max_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))


def add_notes(slide, notes_text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = notes_text.strip()


def add_header_chrome(slide, slide_num: int, total_slides: int, section_tag: str, title: str, subtitle: str) -> None:
    """Add RoALT Dynamic-Island-inspired minimal header bar + crisp slide title."""
    # Top micro-island bar
    add_pill(slide, 0.55, 0.28, 1.25, 0.30, "SPR·Rec", bg=C_WHITE, fg=C_DARK, border=None, font_size=9.5, bold=True)
    add_pill(slide, 1.90, 0.28, 2.75, 0.30, section_tag, bg=C_CARD, fg=C_FG2, border=C_BORDER, font_size=9.5, bold=False)
    add_pill(slide, 11.68, 0.28, 1.10, 0.30, f"{slide_num:02d} / {total_slides:02d}", bg=C_CARD, fg=C_FG2, border=C_BORDER, font_size=9.5, bold=True, font_name=FONT_MONO)

    # Slide title & subtitle
    add_text(slide, 0.55, 0.72, 12.2, 0.45, title, font_size=22, color=C_WHITE, bold=True)
    add_text(slide, 0.55, 1.16, 12.2, 0.30, subtitle, font_size=11.5, color=C_FG2)


def style_table_cell(cell, text: str, font_size: float = 10.5, bold: bool = False, color: RGBColor = C_FG, bg: RGBColor = C_CARD, align=PP_ALIGN.LEFT, font_name: str = FONT_UI):
    from pptx.oxml.xmlchemy import OxmlElement

    cell.fill.solid()
    cell.fill.fore_color.rgb = bg
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.04)
    cell.margin_bottom = Inches(0.04)

    # Apply crisp obsidian hairline borders (#2A2A30) instead of bright white default PowerPoint gridlines
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for old in tcPr.findall(f"{{{tcPr.nsmap['a']}}}{tag.split(':')[1]}"):
            tcPr.remove(old)
        ln = OxmlElement(tag)
        ln.set("w", "9525")  # 0.75 pt
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        sf = OxmlElement("a:solidFill")
        clr = OxmlElement("a:srgbClr")
        clr.set("val", "2A2A30")
        sf.append(clr)
        ln.append(sf)
        tcPr.append(ln)

    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font_name
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color


# ==============================================================================
# STEP 3: BUILD ALL 12 SLIDES
# ==============================================================================
def build_presentation(cfg: dict[str, Any], data: dict[str, Any]) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    ds = data["dataset_stats"]
    best = data["best_model"]
    bs = best["cv"]["summary"]
    folds = best["cv"]["folds"]
    sys_m = data["system_metrics_non_cv"]
    cs414 = next(c for c in data["case_studies"] if c["user_id"] == 414)
    total_slides = 12

    # ==========================================================================
    # SLIDE 1: COVER SLIDE
    # ==========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1)

    # Subtle top island bar on cover
    add_rect(s1, 0.65, 0.52, 6.25, 0.44, fill_color=C_CARD, border_color=C_BORDER, radius=0.48)
    add_pill(s1, 0.72, 0.58, 1.35, 0.32, "SPR·Rec", bg=C_WHITE, fg=C_DARK, border=None, font_size=10, bold=True)
    add_text(s1, 2.20, 0.61, 4.6, 0.28, "TUGAS KELOMPOK  ·  SISTEM PEMBERI REKOMENDASI", font_size=10, color=C_FG2, bold=True)
    add_pill(s1, 10.65, 0.58, 2.05, 0.32, "●  Non-Matrix Factorization", bg=C_OK_BG, fg=C_OK, border=C_BORDER, font_size=9.5, bold=True)

    # Hero Title
    add_text(
        s1, 0.65, 1.32, 12.0, 1.35,
        "Sistem Rekomendasi Film Berbasis\nProbabilistic Soft Co-Clustering",
        font_size=38, color=C_WHITE, bold=True, line_spacing=1.12,
    )
    add_text(
        s1, 0.65, 2.72, 11.5, 0.65,
        "Model-Based Collaborative Filtering pada Dataset MovieLens ml-latest-small (100.836 Ratings)\nEvaluasi 5-Fold Cross-Validation (6 Metrik) & Antarmuka Web Modern Bergaya RoALT",
        font_size=14.5, color=C_FG2, line_spacing=1.32,
    )

    # Badges strip
    badges = [
        ("Soft Co-Clustering 8×8", C_WELL, C_FG),
        ("RMSE 0.8617 ± 0.0079", C_OK_BG, C_OK),
        ("Precision@10  76.28%", C_INFO_BG, C_INFO),
        ("NDCG@10  0.8057", C_WELL, C_FG),
        ("RoALT-Style Web UI", C_WELL, C_FG),
    ]
    bx = 0.65
    for btxt, bbg, bfg in badges:
        bw = 0.22 + len(btxt) * 0.095
        add_pill(s1, bx, 3.55, bw, 0.36, btxt, bg=bbg, fg=bfg, border=C_BORDER, font_size=10, bold=True, font_name=FONT_MONO if "0." in btxt or "%" in btxt else FONT_UI)
        bx += bw + 0.14

    # Bottom 2 cards: Group Identity (editable!) & Project Metadata
    add_rect(s1, 0.65, 4.22, 6.75, 2.75, fill_color=C_CARD, border_color=C_BORDER, radius=0.06)
    add_text(s1, 0.90, 4.38, 6.2, 0.30, f"IDENTITAS KELOMPOK  —  {cfg['nama_kelompok']}", font_size=11, color=C_OK, bold=True)
    member_lines = "\n".join(f"{i+1}.  {m['nama']}   ({m['nim']})" for i, m in enumerate(cfg["anggota"]))
    add_text(s1, 0.90, 4.78, 6.25, 1.55, member_lines, font_size=12.5, color=C_FG, line_spacing=1.38)
    add_text(s1, 0.90, 6.45, 6.25, 0.35, f"{cfg['kelas']}  ·  {cfg['program_studi']}", font_size=10.5, color=C_FG3)

    add_rect(s1, 7.65, 4.22, 5.05, 2.75, fill_color=C_CARD, border_color=C_BORDER, radius=0.06)
    add_text(s1, 7.90, 4.38, 4.5, 0.30, "INFORMASI PROYEK & REPOSITORY", font_size=11, color=C_INFO, bold=True)
    meta_items = [
        ("Dosen Pengampu:", f"{cfg['dosen_pengampu']} ({cfg['email_dosen']})"),
        ("Institusi:", cfg["institusi"]),
        ("Metode Utama:", "Probabilistic Soft Co-Clustering (Non-MF)"),
        ("Source Code:", GITHUB_REPO_URL),
    ]
    add_bullets(s1, 7.88, 4.78, 4.65, 2.05, meta_items, font_size=10.8, bullet_color=C_INFO, space_after=7)

    add_notes(
        s1,
        "Selamat pagi/siang Ibu Yesy Diah Rosita dan rekan-rekan sekalian. Kami dari kelompok [Nama Kelompok] akan mempresentasikan tugas Sistem Pemberi Rekomendasi: Implementasi Model-Based Collaborative Filtering non-Matrix Factorization menggunakan metode Probabilistic Soft Co-Clustering pada dataset MovieLens ml-latest-small. Presentasi mencakup latar belakang, eksplorasi dataset, formulasi metode, arsitektur program, hasil pengujian 5-Fold Cross-Validation, analisis, dan demo antarmuka web bergaya RoALT."
    )

    # ==========================================================================
    # SLIDE 2: LATAR BELAKANG & TUJUAN APLIKASI
    # ==========================================================================
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2)
    add_header_chrome(
        s2, 2, total_slides, "01 · Pendahuluan",
        "Latar Belakang, Tantangan & Tujuan Aplikasi",
        "Mengapa memilih Model-Based Collaborative Filtering (Soft Co-Clustering) dibanding Memory-Based maupun Matrix Factorization?",
    )

    # Left: 2 problem/solution cards
    add_rect(s2, 0.55, 1.65, 6.65, 2.55, fill_color=C_CARD, border_color=C_BORDER, radius=0.06)
    add_pill(s2, 0.80, 1.85, 2.15, 0.30, "●  Tantangan Utama", bg=C_AMBER_BG, fg=C_AMBER, border=C_BORDER, font_size=9.5)
    add_bullets(
        s2, 0.80, 2.28, 6.15, 1.80,
        [
            ("Information Overload:", "Katalog ribuan film menyulitkan pengguna menemukan tontonan yang relevan."),
            ("Extreme Sparsity (98,30%):", "Hanya 1,70% sel matriks user-item yang terisi; median film hanya memiliki 3 rating."),
            ("Skalabilitas Memory-Based:", "KNN harus menghitung kemiripan antar-user/item setiap kali prediksi dilakukan."),
        ],
        font_size=12, bullet_color=C_AMBER, space_after=8,
    )

    add_rect(s2, 0.55, 4.40, 6.65, 2.65, fill_color=C_CARD, border_color=C_BORDER, radius=0.06)
    add_pill(s2, 0.80, 4.60, 2.35, 0.30, "●  Solusi & Ruang Lingkup", bg=C_OK_BG, fg=C_OK, border=C_BORDER, font_size=9.5)
    add_bullets(
        s2, 0.80, 5.02, 6.15, 1.90,
        [
            ("Model-Based Non-MF:", "Probabilistic Soft Co-Clustering (George & Merugu 2005; Banerjee et al. 2007) — tanpa SVD/NMF/ALS."),
            ("Validasi Ketat (5-Fold CV):", "Diukur menggunakan 6 metrik CV (RMSE, MAE, P@10, R@10, F1@10, NDCG@10) + Coverage Non-CV."),
            ("Antarmuka Web Interaktif:", "UI responsif bergaya RoALT untuk input Active User ID (1–610) & menampilkan Top-N rekomendasi."),
        ],
        font_size=12, bullet_color=C_OK, space_after=8,
    )

    # Right: 2x2 Big KPI Hero Cards
    kpis = [
        ("100.836", "Total Interaksi Rating", "Skala 0.5 – 5.0 bintang (1996–2018)", C_WHITE),
        ("610 / 9.742", "Users & Katalog Film", "9.724 film memiliki ≥ 1 rating", C_INFO),
        ("0.8617", "RMSE (5-Fold CV)", "Turun 17,34% vs Baseline Global Mean", C_OK),
        ("76.28%", "Precision@10", "NDCG@10 = 0.8057 · MAE = 0.6620", C_OK),
    ]
    positions = [(7.48, 1.65), (10.23, 1.65), (7.48, 4.40), (10.23, 4.40)]
    for (val, lbl, sub, col), (kx, ky) in zip(kpis, positions):
        add_rect(s2, kx, ky, 2.55, 2.55, fill_color=C_CARD, border_color=C_BORDER, radius=0.08)
        add_text(s2, kx + 0.22, ky + 0.32, 2.15, 0.32, lbl.upper(), font_size=9.5, color=C_FG3, bold=True)
        add_text(s2, kx + 0.22, ky + 0.85, 2.15, 0.72, val, font_size=30 if len(val) <= 7 else 24, color=col, bold=True, font_name=FONT_MONO)
        add_text(s2, kx + 0.22, ky + 1.78, 2.15, 0.58, sub, font_size=10.5, color=C_FG2)

    add_notes(
        s2,
        "Slide ini menjelaskan latar belakang masalah: katalog film memiliki hampir 10 ribu judul dengan sparsity matriks mencapai 98,30%. Sesuai instruksi tugas, kami memilih metode Model-Based Collaborative Filtering selain Matrix Factorization, yaitu Probabilistic Soft Co-Clustering, yang diuji dengan 5-Fold Cross-Validation dan dilengkapi UI interaktif untuk input active user ID."
    )

    # ==========================================================================
    # SLIDE 3: EKSPLORASI DATASET MOVIELENS
    # ==========================================================================
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3)
    add_header_chrome(
        s3, 3, total_slides, "02 · Eksplorasi Data",
        "Karakteristik Dataset MovieLens (ml-latest-small)",
        "Analisis distribusi rating, dominasi genre, dan pola aktivitas pengguna sebagai dasar perancangan model",
    )

    # Top stat strip (4 compact wells)
    eda_pills = [
        ("SKALA & RATA-RATA", f"0.5–5.0 · μ = {ds['rating_mean']:.4f} (±{ds['rating_std']:.2f})"),
        ("AKTIVITAS USER", f"Min {ds['user_ratings_min']} · Med {ds['user_ratings_median']:.1f} · Max {ds['user_ratings_max']:,}"),
        ("DUKUNGAN FILM", f"Min {ds['movie_ratings_min']} · Med {ds['movie_ratings_median']:.1f} · Max {ds['movie_ratings_max']}"),
        ("SPARSITY MATRIKS", f"{ds['sparsity_rated_pct']:.2f}% kosong (610 × 9.724)"),
    ]
    for i, (lbl, val) in enumerate(eda_pills):
        px = 0.55 + i * 3.10
        add_rect(s3, px, 1.58, 2.95, 0.74, fill_color=C_CARD, border_color=C_BORDER, radius=0.14)
        add_text(s3, px + 0.14, 1.66, 2.70, 0.22, lbl, font_size=8.6, color=C_FG3, bold=True)
        add_text(s3, px + 0.14, 1.92, 2.70, 0.30, val, font_size=10.2, color=C_WHITE, bold=True, font_name=FONT_MONO)

    # Main Dark EDA Chart Card
    add_rect(s3, 0.55, 2.48, 12.23, 3.82, fill_color=C_CARD, border_color=C_BORDER, radius=0.04)
    add_image_fit(s3, SLIDE_CHARTS_DIR / "slide_01_eda.png", 0.68, 2.54, 11.98, 3.70)

    # Bottom 3 insight strips
    eda_takeaways = [
        ("Positivity Bias:", "61,2% rating bernilai ≥ 3.5; modus pada bintang 4.0 (26.818 rating).", C_OK),
        ("Genre Dominan:", "Drama (4.361) & Comedy (3.756) mendominasi katalog multi-genre.", C_INFO),
        ("Efek Long-Tail:", "Median hanya 3 rating/film → perlu Bayesian shrinkage agar tidak overfit.", C_AMBER),
    ]
    for i, (lead, body, col) in enumerate(eda_takeaways):
        tx = 0.55 + i * 4.13
        add_rect(s3, tx, 6.44, 3.96, 0.72, fill_color=C_WELL, border_color=C_BORDER, radius=0.14)
        add_bullets(s3, tx + 0.12, 6.52, 3.72, 0.56, [(lead, body)], font_size=10, bullet_color=col, space_after=0)

    add_notes(
        s3,
        "Dataset MovieLens ml-latest-small memuat 100.836 rating dari 610 pengguna terhadap 9.724 film yang dirating (dari total 9.742 film di katalog). Rata-rata rating adalah 3,50 dengan modus di 4,0. Perhatikan poin kanan bawah: median jumlah rating per film hanya 3 rating. Fakta long-tail ini sangat penting karena menjelaskan mengapa klasterisasi keras (Hard Co-Clustering) mudah overfitting dan membutuhkan regularisasi probabilistik."
    )

    # ==========================================================================
    # SLIDE 4: METODE — PROBABILISTIC SOFT CO-CLUSTERING (NON-MF)
    # ==========================================================================
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4)
    add_header_chrome(
        s4, 4, total_slides, "03 · Metode Model-Based CF",
        "Probabilistic Soft Co-Clustering (Non-Matrix Factorization)",
        "Pengembangan simultan User-Item Co-Clustering (George & Merugu, 2005; Banerjee et al., 2007) tanpa SVD/NMF/ALS",
    )

    # 3 Stage Cards
    stages = [
        (
            "TAHAP 1", "Dekomposisi Bias Teregularisasi", C_INFO, C_INFO_BG,
            "Memisahkan rata-rata global (μ), kemurahan hati user (b_u), dan kualitas film (b_i) secara iteratif bergantian (λ_u=5, λ_i=10).",
            "Residual e_ui = r_ui − (μ + b_u + b_i) bebas double-counting bias.",
        ),
        (
            "TAHAP 2", "Soft EM Klaster Probabilistik", C_OK, C_OK_BG,
            "Setiap user dipetakan ke distribusi P(c_u|u) (k=8) dan film ke P(c_i|i) (l=8) via softmax atas ekspektasi SSE (β = 0.6).",
            "Film langka tetap halus (tidak overfit), film populer berkeyakinan tajam.",
        ),
        (
            "TAHAP 3", "Matriks Afinitas Co-Cluster (Δ)", C_VIOLET, C_WELL,
            "Mengestimasi matriks interaksi blok 8×8 Δ[c_u, c_i] dengan Bayesian shrinkage (λ_c=35) untuk menangkap pola selera komunitas.",
            "Afinitas positif/negatif antar-klaster mudah diinterpretasikan.",
        ),
    ]
    for idx, (num, stitle, col, bg, desc, note) in enumerate(stages):
        sx = 0.55 + idx * 4.14
        add_rect(s4, sx, 1.62, 3.94, 2.75, fill_color=C_CARD, border_color=C_BORDER, radius=0.06)
        add_pill(s4, sx + 0.22, 1.82, 1.05, 0.28, num, bg=bg, fg=col, border=C_BORDER, font_size=9, bold=True, font_name=FONT_MONO)
        add_text(s4, sx + 0.22, 2.20, 3.50, 0.36, stitle, font_size=14, color=C_WHITE, bold=True)
        add_text(s4, sx + 0.22, 2.60, 3.50, 1.00, desc, font_size=11.2, color=C_FG2, line_spacing=1.28)
        add_rect(s4, sx + 0.20, 3.66, 3.54, 0.54, fill_color=C_WELL, border_color=C_BORDER, radius=0.14)
        add_text(s4, sx + 0.30, 3.74, 3.34, 0.40, note, font_size=9.8, color=col, bold=True)

    # Prominent Prediction Formula Card
    add_rect(s4, 0.55, 4.58, 12.23, 1.15, fill_color=C_WELL, border_color=C_BORDER_HI, border_pt=1.2, radius=0.10)
    add_text(s4, 0.80, 4.68, 6.0, 0.26, "PERSAMAAN PREDIKSI RATING AKHIR (SOFT CO-CLUSTERING)", font_size=9.5, color=C_OK, bold=True)
    add_text(
        s4, 0.72, 5.02, 11.88, 0.54,
        "r̂(u,i) = clip[0.5, 5.0] ( μ + b_u + b_i + Σ_{c_u=1..8} Σ_{c_i=1..8} P(c_u|u) · Δ[c_u, c_i] · P(c_i|i) )",
        font_size=13.5, color=C_WHITE, bold=True, font_name=FONT_MONO, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    # Bottom contrast bar: Why NOT Matrix Factorization & Hard vs Soft
    add_rect(s4, 0.55, 5.92, 6.00, 1.18, fill_color=C_CARD, border_color=C_BORDER, radius=0.08)
    add_text(s4, 0.78, 6.02, 5.55, 0.26, "MENGAPA BUKAN MATRIX FACTORIZATION?", font_size=9.5, color=C_INFO, bold=True)
    add_text(s4, 0.78, 6.30, 5.55, 0.70, "Tidak memfaktorkan matriks R ≈ U·Vᵀ ke vektor laten kontinu sembarang, melainkan mempartisi distribusi probabilitas klaster diskrit (Σ P = 1, P ≥ 0) yang terhubung matriks blok Δ.", font_size=10.5, color=C_FG2)

    add_rect(s4, 6.78, 5.92, 6.00, 1.18, fill_color=C_CARD, border_color=C_BORDER, radius=0.08)
    add_text(s4, 7.00, 6.02, 5.55, 0.26, "PERBAIKAN ATAS HARD CO-CLUSTERING KLASIK", font_size=9.5, color=C_OK, bold=True)
    add_text(s4, 7.00, 6.30, 5.55, 0.70, "Hard Co-Clustering klasik (RMSE 0.9142) rentan overfitting pada film ber-rating sedikit. Dekomposisi bias + Soft EM memangkas RMSE sebesar 5,75% menjadi 0.8617.", font_size=10.5, color=C_FG2)

    add_notes(
        s4,
        "Bagian inti metode kami adalah Probabilistic Soft Co-Clustering. Pertama, kami tegaskan metode ini bukan Matrix Factorization karena tidak mencari faktorisasi U kali V transpose, melainkan mempartisi pengguna ke 8 klaster probabilistik dan film ke 8 klaster probabilistik melalui algoritma Soft EM bergantian. Dengan memisahkan bias user/item terlebih dahulu dan menerapkan Bayesian shrinkage pada matriks afinitas Delta, masalah overfitting dari Hard Co-Clustering klasik berhasil diatasi secara signifikan."
    )

    # ==========================================================================
    # SLIDE 5: ARSITEKTUR & TAHAPAN PROGRAM + KONVERGENSI
    # ==========================================================================
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5)
    add_header_chrome(
        s5, 5, total_slides, "04 · Implementasi Program",
        "Arsitektur Modular & Tahapan Eksekusi Program",
        "Pemisahan alur pelatihan offline (tervektorisasi NumPy ~1,6 dtk/fold) dan inferensi online (< 20 ms/user)",
    )

    # 5-box horizontal pipeline
    pipe_steps = [
        ("1. Data Loader", "src/data_loader.py", "Baca CSV, bersihkan tipe data, ekstrak tahun & genre", C_INFO),
        ("2. Model CF", "src/coclustering.py", "Estimasi bias + Soft EM vektorisasi (k=8, l=8)", C_OK),
        ("3. Evaluasi CV", "src/evaluate.py", "5-Fold CV 6 metrik + komparasi 8 model", C_AMBER),
        ("4. Artefak", "outputs/", "Simpan model .pkl, JSON ringkasan & grafik", C_VIOLET),
        ("5. RoALT UI", "app.py + ui/", "API Starlette/Uvicorn & UI Dynamic Island", C_WHITE),
    ]
    for i, (ptitle, pfile, pdesc, pcol) in enumerate(pipe_steps):
        px = 0.55 + i * 2.50
        add_rect(s5, px, 1.65, 2.25, 1.68, fill_color=C_CARD, border_color=C_BORDER_HI if i in (1, 4) else C_BORDER, radius=0.08)
        add_text(s5, px + 0.14, 1.78, 1.98, 0.30, ptitle, font_size=12.5, color=pcol, bold=True)
        add_text(s5, px + 0.14, 2.08, 1.98, 0.24, pfile, font_size=9.5, color=C_FG3, font_name=FONT_MONO)
        add_text(s5, px + 0.14, 2.38, 1.98, 0.85, pdesc, font_size=10, color=C_FG2, line_spacing=1.22)
        if i < 4:
            add_text(s5, px + 2.24, 2.25, 0.26, 0.35, "→", font_size=16, color=C_FG3, bold=True, align=PP_ALIGN.CENTER)

    # Offline / Online zone pills
    add_pill(s5, 0.55, 3.44, 7.25, 0.30, "TAHAP OFFLINE — Pra-pemrosesan, Pelatihan Model & 5-Fold Cross-Validation", bg=C_WELL, fg=C_FG2, border=C_BORDER, font_size=9.5)
    add_pill(s5, 8.05, 3.44, 4.73, 0.30, "TAHAP ONLINE — Model Persistence & RoALT Web UI", bg=C_OK_BG, fg=C_OK, border=C_BORDER, font_size=9.5)

    # Bottom Left: Vectorization & Key Implementation Highlights
    add_rect(s5, 0.55, 3.92, 5.65, 3.22, fill_color=C_CARD, border_color=C_BORDER, radius=0.06)
    add_text(s5, 0.80, 4.08, 5.15, 0.30, "OPTIMASI IMPLEMENTASI & EFISIENSI KOMPUTASI", font_size=10.5, color=C_INFO, bold=True)
    add_bullets(
        s5, 0.80, 4.46, 5.15, 2.55,
        [
            ("Pure NumPy Vectorization:", "Pembaruan SSE klaster dan matriks Δ memakai operasi matriks BLAS & np.add.at tanpa loop Python lambat."),
            ("Warm-Start Pemecah Simetri:", "2 epoch awal memakai β=5.0 untuk memecah titik pelana simetris, lalu beralih ke Soft EM β=0.6."),
            ("Waktu Latih Cepat:", "Total 5-Fold Cross-Validation (5×80.669 rating) selesai dalam 8,00 detik (~1,60 detik per fold)."),
            ("Inferensi Instan:", "Prediksi seluruh 9.724 film kandidat untuk 1 active user dieksekusi dalam < 20 milidetik."),
        ],
        font_size=11, bullet_color=C_OK, space_after=7,
    )

    # Bottom Right: Dark Convergence Chart
    add_rect(s5, 6.42, 3.92, 6.36, 3.22, fill_color=C_CARD, border_color=C_BORDER, radius=0.06)
    add_image_fit(s5, SLIDE_CHARTS_DIR / "slide_02_convergence.png", 6.52, 4.00, 6.16, 3.06)

    add_notes(
        s5,
        "Program kami dibangun secara modular dalam 5 komponen utama dari data_loader hingga antarmuka web app.py dan folder ui/. Karena seluruh pembaruan Soft EM divektorisasi penuh dengan NumPy, pelatihan 5-Fold Cross-Validation hanya memakan waktu total 8 detik. Grafik di kanan menunjukkan kurva konvergensi Training RMSE: 2 epoch pertama merupakan warm-start untuk memecah simetri, lalu dari epoch 3 hingga 25 Training RMSE turun mulus dan konvergen di 0,7889."
    )

    # ==========================================================================
    # SLIDE 6: DESAIN PENGUJIAN — 5-FOLD CV & 6+ METRIKS
    # ==========================================================================
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6)
    add_header_chrome(
        s6, 6, total_slides, "05 · Metodologi Pengujian",
        "Skema 5-Fold Cross-Validation & Metrik Evaluasi",
        "Menggunakan 6 metrik berbasis Cross-Validation (melampaui syarat minimal 3 metrik) + metrik sistem Non-CV",
    )

    # Left Card: Visual 5-Fold Diagram
    add_rect(s6, 0.55, 1.62, 4.35, 5.45, fill_color=C_CARD, border_color=C_BORDER, radius=0.06)
    add_text(s6, 0.78, 1.80, 3.90, 0.30, "SKEMA 5-FOLD CROSS-VALIDATION", font_size=10.5, color=C_WHITE, bold=True)
    add_text(s6, 0.78, 2.10, 3.90, 0.42, "KFold(n_splits=5, shuffle=True, random_state=42)\nSetiap fold: 80% Latih (~80.669) · 20% Uji (~20.167)", font_size=9.8, color=C_FG2)

    for f_i in range(5):
        fy = 2.74 + f_i * 0.58
        add_text(s6, 0.78, fy + 0.06, 0.65, 0.30, f"Fold {f_i+1}", font_size=9.8, color=C_FG2, bold=True, font_name=FONT_MONO)
        for seg_i in range(5):
            sx = 1.48 + seg_i * 0.63
            is_test = seg_i == f_i
            add_rect(
                s6, sx, fy, 0.57, 0.36,
                fill_color=C_OK if is_test else C_WELL,
                border_color=None if is_test else C_BORDER,
                radius=0.20,
            )
            add_text(
                s6, sx, fy + 0.05, 0.57, 0.25,
                "Test" if is_test else "Train",
                font_size=8.2, color=C_DARK if is_test else C_FG3, bold=is_test, align=PP_ALIGN.CENTER,
            )

    add_rect(s6, 0.78, 5.74, 3.88, 1.12, fill_color=C_WELL, border_color=C_BORDER, radius=0.10)
    add_text(s6, 0.94, 5.84, 3.56, 0.24, "PROTOKOL EVALUASI TOP-N", font_size=9, color=C_INFO, bold=True)
    add_text(s6, 0.94, 6.10, 3.56, 0.68, "• Panjang daftar ranking: K = 10\n• Batas item relevan: rating aktual r ≥ 3.5\n• 8 konfigurasi diuji pada partisi fold identik", font_size=9.8, color=C_FG2, line_spacing=1.28)

    # Right 2x3 Grid: 6 CV Metrics
    metric_cards = [
        ("RMSE", "Rating Prediction · CV", "Akar rata-rata kuadrat galat prediksi; sensitif terhadap error besar.", "√( (1/N) Σ (r − r̂)² )", C_AMBER),
        ("MAE", "Rating Prediction · CV", "Rata-rata selisih absolut dalam skala bintang (mudah diinterpretasi).", "(1/N) Σ |r − r̂|", C_VIOLET),
        ("Precision@10", "Top-N Relevance · CV", "Proporsi film pada Top-10 rekomendasi (r̂ ≥ 3.5) yang benar disukai.", "|Rec@10 ∩ Rel| / |Rec@10|", C_OK),
        ("Recall@10", "Top-N Completeness · CV", "Proporsi seluruh film relevan milik user yang tertangkap di Top-10.", "|Rec@10 ∩ Rel| / |Rel|", C_INFO),
        ("F1-Score@10", "Harmonic Balance · CV", "Rata-rata harmonik menyeimbangkan ketepatan & kelengkapan Top-10.", "2·P·R / (P + R)", C_WHITE),
        ("NDCG@10", "Ranking Quality · CV", "Kualitas urutan ranking berbobot logaritmik memakai rating bertingkat.", "DCG@10 / IDCG@10", C_OK),
    ]
    for idx, (mname, mcat, mdesc, mform, mcol) in enumerate(metric_cards):
        col_i = idx % 2
        row_i = idx // 2
        mx = 5.15 + col_i * 3.88
        my = 1.62 + row_i * 1.48
        add_rect(s6, mx, my, 3.72, 1.34, fill_color=C_CARD, border_color=C_BORDER, radius=0.08)
        add_text(s6, mx + 0.18, my + 0.12, 1.80, 0.30, mname, font_size=13.5, color=mcol, bold=True)
        add_text(s6, mx + 1.90, my + 0.15, 1.65, 0.24, mcat, font_size=8.8, color=C_FG3, align=PP_ALIGN.RIGHT)
        add_text(s6, mx + 0.18, my + 0.44, 3.36, 0.46, mdesc, font_size=9.8, color=C_FG2)
        add_text(s6, mx + 0.18, my + 0.96, 3.36, 0.26, mform, font_size=9.5, color=C_FG, font_name=FONT_MONO)

    # Bottom Non-CV bar
    add_rect(s6, 5.15, 6.08, 7.60, 0.99, fill_color=C_INFO_BG, border_color=C_BORDER_HI, radius=0.10)
    add_text(s6, 5.36, 6.18, 7.18, 0.26, "METRIK SISTEM NON-CROSS-VALIDATION (MODEL FINAL TOP-10)", font_size=9.5, color=C_INFO, bold=True)
    add_text(
        s6, 5.36, 6.46, 7.18, 0.50,
        "Catalog Coverage@10 (% film unik yang direkomendasikan lintas seluruh 610 active users) & Intra-List Genre Diversity (rata-rata genre unik per daftar Top-10).",
        font_size=10.2, color=C_FG,
    )

    add_notes(
        s6,
        "Untuk menjawab persyaratan minimal 3 metrik pengujian dengan cross-validation, kami mengevaluasi 6 metrik sekaligus di setiap fold 5-Fold Cross-Validation: dua metrik prediksi rating (RMSE dan MAE) dan empat metrik kualitas ranking (Precision@10, Recall@10, F1-Score@10, dan NDCG@10). Selain itu, kami juga mengukur Catalog Coverage dan Genre Diversity sebagai metrik sistem non-cross-validation pada model final."
    )

    # ==========================================================================
    # SLIDE 7: HASIL PENGUJIAN 5-FOLD CV (MODEL TERBAIK 8x8)
    # ==========================================================================
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7)
    add_header_chrome(
        s7, 7, total_slides, "06 · Hasil Pengujian",
        "Hasil 5-Fold Cross-Validation — Soft Co-Clustering (8×8)",
        "Performa konsisten dengan standar deviasi sangat rendah lintas seluruh 5 fold",
    )

    # Top 6 KPI Pills
    top6 = [
        ("RMSE", f"{bs['rmse_mean']:.4f}", f"± {bs['rmse_std']:.4f}", C_OK),
        ("MAE", f"{bs['mae_mean']:.4f}", f"± {bs['mae_std']:.4f}", C_WHITE),
        ("PRECISION@10", f"{bs['precision_at_10_mean']:.4f}", f"± {bs['precision_at_10_std']:.4f}", C_OK),
        ("RECALL@10", f"{bs['recall_at_10_mean']:.4f}", f"± {bs['recall_at_10_std']:.4f}", C_INFO),
        ("F1-SCORE@10", f"{bs['f1_at_10_mean']:.4f}", f"± {bs['f1_at_10_std']:.4f}", C_WHITE),
        ("NDCG@10", f"{bs['ndcg_at_10_mean']:.4f}", f"± {bs['ndcg_at_10_std']:.4f}", C_OK),
    ]
    for i, (lbl, val, std, col) in enumerate(top6):
        kx = 0.55 + i * 2.06
        add_rect(s7, kx, 1.56, 1.94, 0.92, fill_color=C_CARD, border_color=C_BORDER, radius=0.12)
        add_text(s7, kx + 0.12, 1.63, 1.70, 0.20, lbl, font_size=8.5, color=C_FG3, bold=True)
        add_text(s7, kx + 0.12, 1.84, 1.70, 0.36, val, font_size=18.5, color=col, bold=True, font_name=FONT_MONO)
        add_text(s7, kx + 0.12, 2.22, 1.70, 0.20, std, font_size=9.2, color=C_FG2, font_name=FONT_MONO)

    # Left: Native Editable 5-Fold Table
    add_rect(s7, 0.55, 2.66, 6.50, 4.45, fill_color=C_CARD, border_color=C_BORDER, radius=0.05)
    add_text(s7, 0.78, 2.80, 6.0, 0.28, "DETAIL HASIL PER FOLD (5-FOLD CROSS-VALIDATION)", font_size=10, color=C_FG2, bold=True)

    tbl_shape = s7.shapes.add_table(8, 7, Inches(0.75), Inches(3.16), Inches(6.10), Inches(3.72))
    tbl = tbl_shape.table
    col_widths = [0.88, 0.86, 0.84, 0.90, 0.86, 0.84, 0.92]
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    headers = ["Fold", "RMSE", "MAE", "P@10", "R@10", "F1@10", "NDCG@10"]
    for ci, htxt in enumerate(headers):
        style_table_cell(tbl.cell(0, ci), htxt, font_size=9.5, bold=True, color=C_WHITE, bg=C_WELL, align=PP_ALIGN.RIGHT if ci > 0 else PP_ALIGN.LEFT)

    for ri, f in enumerate(folds, start=1):
        row_bg = C_CARD if ri % 2 == 1 else RGBColor(0x18, 0x18, 0x1B)
        vals = [f"Fold {f['fold']}", f"{f['rmse']:.4f}", f"{f['mae']:.4f}", f"{f['precision_at_10']:.4f}", f"{f['recall_at_10']:.4f}", f"{f['f1_at_10']:.4f}", f"{f['ndcg_at_10']:.4f}"]
        for ci, vtxt in enumerate(vals):
            style_table_cell(tbl.cell(ri, ci), vtxt, font_size=9.8, bold=(ci == 0), color=C_FG, bg=row_bg, align=PP_ALIGN.RIGHT if ci > 0 else PP_ALIGN.LEFT, font_name=FONT_MONO if ci > 0 else FONT_UI)

    # Mean & Std rows
    mean_vals = ["Mean", f"{bs['rmse_mean']:.4f}", f"{bs['mae_mean']:.4f}", f"{bs['precision_at_10_mean']:.4f}", f"{bs['recall_at_10_mean']:.4f}", f"{bs['f1_at_10_mean']:.4f}", f"{bs['ndcg_at_10_mean']:.4f}"]
    for ci, vtxt in enumerate(mean_vals):
        style_table_cell(tbl.cell(6, ci), vtxt, font_size=9.8, bold=True, color=C_OK, bg=C_OK_BG, align=PP_ALIGN.RIGHT if ci > 0 else PP_ALIGN.LEFT, font_name=FONT_MONO if ci > 0 else FONT_UI)

    std_vals = ["Std (±)", f"{bs['rmse_std']:.4f}", f"{bs['mae_std']:.4f}", f"{bs['precision_at_10_std']:.4f}", f"{bs['recall_at_10_std']:.4f}", f"{bs['f1_at_10_std']:.4f}", f"{bs['ndcg_at_10_std']:.4f}"]
    for ci, vtxt in enumerate(std_vals):
        style_table_cell(tbl.cell(7, ci), vtxt, font_size=9.2, bold=False, color=C_FG2, bg=C_WELL, align=PP_ALIGN.RIGHT if ci > 0 else PP_ALIGN.LEFT, font_name=FONT_MONO if ci > 0 else FONT_UI)

    # Right: Dark Stability Chart + Key Insights
    add_rect(s7, 7.25, 2.66, 5.53, 3.30, fill_color=C_CARD, border_color=C_BORDER, radius=0.05)
    add_image_fit(s7, SLIDE_CHARTS_DIR / "slide_03_cv_folds.png", 7.35, 2.74, 5.33, 3.14)

    add_rect(s7, 7.25, 6.08, 5.53, 1.03, fill_color=C_WELL, border_color=C_BORDER, radius=0.08)
    add_bullets(
        s7, 7.42, 6.18, 5.20, 0.85,
        [
            ("Generalisasi Stabil:", "Std RMSE hanya ±0,0079 dan MAE ±0,0049 (~0,66 bintang)."),
            ("Ranking Akurat:", "76,28% Top-10 benar disukai user dengan urutan NDCG 0,8057."),
        ],
        font_size=10.5, bullet_color=C_OK, space_after=5,
    )

    add_notes(
        s7,
        "Slide ini menampilkan rincian hasil pengujian 5-Fold Cross-Validation pada model terbaik kami, yaitu Soft Co-Clustering 8×8. Rata-rata RMSE mencapai 0,8617 dengan standar deviasi hanya 0,0079, dan MAE sebesar 0,6620 bintang. Pada metrik ranking, Precision@10 sebesar 76,28% dan NDCG@10 sebesar 0,8057 menunjukkan bahwa film yang direkomendasikan di posisi teratas konsisten relevan dengan selera pengguna."
    )

    # ==========================================================================
    # SLIDE 8: ANALISA PERBANDINGAN MODEL & SENSITIVITAS KLASTER
    # ==========================================================================
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8)
    add_header_chrome(
        s8, 8, total_slides, "07 · Analisis Komparatif",
        "Perbandingan 8 Konfigurasi Model & Trade-off Klaster (k, l)",
        "Soft Co-Clustering (8×8) mengungguli Baseline Global Mean, User-Item Bias, dan Hard Co-Clustering klasik di seluruh metrik",
    )

    # Left: Dark Model Comparison Chart
    add_rect(s8, 0.55, 1.62, 7.28, 5.48, fill_color=C_CARD, border_color=C_BORDER, radius=0.05)
    add_image_fit(s8, SLIDE_CHARTS_DIR / "slide_04_model_comp.png", 0.65, 1.72, 7.08, 5.28)

    # Right: 3 Crisp Analytical Cards
    analysis_cards = [
        (
            "01  ·  KEUNGGULAN ATAS BASELINE", C_OK, C_OK_BG,
            "RMSE Turun −17,34% vs Global Mean",
            "Menang konsisten di semua 6 metrik bahkan terhadap User-Item Bias (RMSE 0.8617 vs 0.8719; P@10 +1,64 poin persentase; R@10 +1,09 poin; F1@10 +1,25 poin).",
        ),
        (
            "02  ·  HARD vs SOFT CO-CLUSTERING", C_AMBER, C_AMBER_BG,
            "RMSE Turun −5,75% vs Hard Klasik",
            "Hard Co-Clustering (0.9142) memaksa film ber-rating sedikit (median 3 votes) masuk 1 klaster keras → overfitting. Soft EM (β=0.6) menghaluskan probabilitas secara alami.",
        ),
        (
            "03  ·  BIAS-VARIANCE TRADE-OFF", C_INFO, C_INFO_BG,
            "Titik Optimal di Klaster 8 × 8",
            "Dari 4×4 (0.8641) → 8×8 (0.8617) model makin tajam menangkap sub-komunitas selera. Di 10×10, sel makin jarang sehingga variansi & RMSE naik kembali (0.8649).",
        ),
    ]
    for idx, (tag, col, bg, head, desc) in enumerate(analysis_cards):
        cy = 1.62 + idx * 1.88
        add_rect(s8, 8.02, cy, 4.76, 1.72, fill_color=C_CARD, border_color=C_BORDER, radius=0.07)
        add_pill(s8, 8.22, cy + 0.16, 2.75, 0.26, tag, bg=bg, fg=col, border=C_BORDER, font_size=8.6, bold=True, font_name=FONT_MONO)
        add_text(s8, 8.22, cy + 0.50, 4.36, 0.32, head, font_size=13.5, color=C_WHITE, bold=True)
        add_text(s8, 8.22, cy + 0.84, 4.36, 0.80, desc, font_size=10.3, color=C_FG2, line_spacing=1.24)

    add_notes(
        s8,
        "Slide ini menunjukkan bukti eksperimental mengapa Soft Co-Clustering 8×8 terpilih sebagai model terbaik. Pertama, dibanding Global Mean RMSE turun 17,34%, dan dibanding Hard Co-Clustering klasik RMSE turun 5,75%. Kedua, kami menemukan fenomena penting bahwa Hard Co-Clustering mengalami overfitting pada film-film dengan sedikit rating. Ketiga, eksperimen dari 4×4 hingga 10×10 memperlihatkan kurva-U bias-variance yang jelas dengan titik optimum pada 8×8."
    )

    # ==========================================================================
    # SLIDE 9: HEATMAP CO-CLUSTER 8x8 & STUDI KASUS USER #414
    # ==========================================================================
    s9 = prs.slides.add_slide(blank)
    set_slide_bg(s9)
    add_header_chrome(
        s9, 9, total_slides, "08 · Interpretasi & Studi Kasus",
        "Pola Afinitas Co-Cluster 8×8 & Studi Kasus Active User",
        "Segmentasi selera penonton yang kontras menghasilkan rekomendasi personal yang relevan secara kualitatif",
    )

    # Left: Dark Heatmap Card
    add_rect(s9, 0.55, 1.62, 7.05, 5.48, fill_color=C_CARD, border_color=C_BORDER, radius=0.05)
    add_image_fit(s9, SLIDE_CHARTS_DIR / "slide_05_heatmap.png", 0.65, 1.70, 6.85, 4.72)
    add_text(
        s9, 0.78, 6.46, 6.60, 0.54,
        "Kontras polarisasi selera: User Cl. 3 menyukai Item Cl. 4 (Δ = +0,59) & menolak Item Cl. 6 (−0,89), berkebalikan tajam dengan User Cl. 8 pada Item Cl. 4 (Δ = −1,09).",
        font_size=9.8, color=C_FG2,
    )

    # Right Top: Case Study User #414
    add_rect(s9, 7.82, 1.62, 4.96, 3.88, fill_color=C_CARD, border_color=C_BORDER, radius=0.06)
    add_pill(s9, 8.02, 1.80, 2.95, 0.28, "●  Studi Kasus: Active User #414", bg=C_OK_BG, fg=C_OK, border=C_BORDER, font_size=9.5)
    add_text(
        s9, 8.02, 2.16, 4.56, 0.55,
        f"User Cluster {cs414['user_cluster']} (100%)  ·  {cs414['n_rated']:,} ratings  ·  Avg ★ {cs414['avg_rating']:.2f}\nRiwayat ★ 5.0: Seven Samurai (1954), Band of Brothers, The Revenant",
        font_size=10.2, color=C_FG2, line_spacing=1.28,
    )

    # Top picks mini-list inside card
    picks_414 = [
        ("#1", "Life Is Beautiful (1997)", "4.28", "+0.28"),
        ("#2", "12 Angry Men (1957)", "4.26", "+0.29"),
        ("#3", "Psycho (1960)", "4.15", "+0.21"),
        ("#5", "The Third Man (1949)", "4.11", "+0.25"),
        ("#8", "Yojimbo (1961) — Kurosawa!", "4.06", "+0.17"),
    ]
    for i, (rk, ttl, pr, dl) in enumerate(picks_414):
        ry = 2.82 + i * 0.41
        add_rect(s9, 8.02, ry, 4.56, 0.35, fill_color=C_WELL, border_color=C_BORDER, radius=0.16)
        add_text(s9, 8.12, ry + 0.04, 0.45, 0.26, rk, font_size=9.5, color=C_OK if i < 2 else C_FG2, bold=True, font_name=FONT_MONO)
        add_text(s9, 8.55, ry + 0.04, 2.75, 0.26, ttl, font_size=9.8, color=C_FG, bold=(i == 4))
        add_text(s9, 11.25, ry + 0.04, 1.25, 0.26, f"★{pr}  Δ{dl}", font_size=9.2, color=C_OK, bold=True, font_name=FONT_MONO, align=PP_ALIGN.RIGHT)

    add_text(
        s9, 8.02, 4.92, 4.56, 0.50,
        "Tanpa metadata sutradara, pola kolaboratif U-Cl.5 × I-Cl.7 otomatis merekomendasikan Yojimbo (sutradara sama dengan Seven Samurai!).",
        font_size=9.5, color=C_INFO, italic=True,
    )

    # Right Bottom: Non-CV System Metrics Card
    add_rect(s9, 7.82, 5.66, 4.96, 1.44, fill_color=C_CARD, border_color=C_BORDER, radius=0.06)
    add_text(s9, 8.02, 5.78, 4.56, 0.24, "METRIK SISTEM NON-CROSS-VALIDATION (MODEL FINAL)", font_size=9, color=C_FG3, bold=True)
    ncv = [
        (f"{sys_m['unique_recommended_items']} Film", f"Coverage {sys_m['eligible_coverage_pct']:.2f}%", C_INFO),
        (f"★ {sys_m['mean_top_n_predicted_rating']:.3f}", "Mean Pred Top-10", C_OK),
        (f"{sys_m['mean_genre_diversity']:.2f}", "Genre Unik/User", C_AMBER),
    ]
    for i, (nv, nl, nc) in enumerate(ncv):
        nx = 8.00 + i * 1.56
        add_rect(s9, nx, 6.10, 1.48, 0.84, fill_color=C_WELL, border_color=C_BORDER, radius=0.14)
        add_text(s9, nx + 0.08, 6.17, 1.32, 0.34, nv, font_size=14, color=nc, bold=True, font_name=FONT_MONO, align=PP_ALIGN.CENTER)
        add_text(s9, nx + 0.08, 6.55, 1.32, 0.26, nl, font_size=8.8, color=C_FG2, align=PP_ALIGN.CENTER)

    add_notes(
        s9,
        "Heatmap 8×8 di kiri memperlihatkan bahwa model benar-benar menemukan komunitas selera yang terpolarisasi tajam, misalnya User Cluster 3 dan User Cluster 8 memiliki afinitas berlawanan (+0,59 vs -1,09) terhadap Item Cluster 4. Secara kualitatif pada User #414 yang menyukai Seven Samurai karya Akira Kurosawa, model otomatis merekomendasikan film-film klasik besar hingga Yojimbo (karya sutradara yang sama!) murni dari interaksi kolaboratif tanpa fitur konten. Di kanan bawah terlihat metrik Non-CV: 108 film unik tercakup dengan keragaman rata-rata 10,61 genre per user."
    )

    # ==========================================================================
    # SLIDE 10: DEMO UI BERGAYA RoALT — HALAMAN RECOMMEND
    # ==========================================================================
    s10 = prs.slides.add_slide(blank)
    set_slide_bg(s10)
    add_header_chrome(
        s10, 10, total_slides, "09 · Antarmuka Pengguna (UI)",
        "User Interface Bergaya RoALT — Halaman Recommend",
        "Antarmuka web modern (Starlette + Uvicorn) dengan Floating Dynamic Island, input Active User ID & Formula Breakdown",
    )

    # Main Screenshot Frame (Left 68%)
    add_rect(s10, 0.55, 1.60, 8.65, 5.52, fill_color=C_CARD, border_color=C_BORDER_HI, border_pt=1.2, radius=0.04)
    add_image_fit(s10, SCREENSHOTS_DIR / "01_ui_rekomendasi_user1.png", 0.63, 1.68, 8.49, 5.36)

    # Right Feature Highlights (4 stacked compact cards)
    ui_feats = [
        ("Dynamic Island & Telemetry", "Navigasi kapsul mengambang + strip metrik live (RMSE, MAE, P@10, NDCG@10) + tombol Dark/Light Mode.", C_WHITE),
        ("Input Active User ID (1–610)", "Input langsung dengan stepper −/+, tombol Random User, serta chip filter genre ber-titik warna & Ctrl+F.", C_OK),
        ("Prediksi Rating Breakdown", "Klik film rekomendasi mana saja untuk melihat uraian transparan: μ + b_u + b_i + Δ = r̂(u, i).", C_INFO),
        ("Active User Inspector", "Panel kanan menampilkan klaster primer, quick-switch user, riwayat favorit, dan probabilitas 8 klaster.", C_VIOLET),
    ]
    for i, (ftitle, fdesc, fcol) in enumerate(ui_feats):
        fy = 1.60 + i * 1.40
        add_rect(s10, 9.40, fy, 3.38, 1.28, fill_color=C_CARD, border_color=C_BORDER, radius=0.08)
        add_text(s10, 9.58, fy + 0.14, 3.04, 0.28, ftitle, font_size=12, color=fcol, bold=True)
        add_text(s10, 9.58, fy + 0.45, 3.04, 0.75, fdesc, font_size=9.8, color=C_FG2, line_spacing=1.24)

    add_notes(
        s10,
        "Slide ini menampilkan halaman utama aplikasi web yang kami desain bergaya RoALT (tema gelap monokrom modern). Pengguna cukup memasukkan Active User ID antara 1 sampai 610 di kotak input kiri, memilih jumlah Top-N atau filter genre, dan sistem langsung menampilkan daftar rekomendasi lengkap dengan prediksi bintang, skor afinitas Delta, serta uraian rumus prediksi di bagian bawah daftar. Panel kanan berfungsi sebagai Active User Inspector untuk membandingkan rekomendasi dengan riwayat film favorit pengguna tersebut."
    )

    # ==========================================================================
    # SLIDE 11: EKSPLORASI 4 HALAMAN UI (2x2 SHOWCASE)
    # ==========================================================================
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11)
    add_header_chrome(
        s11, 11, total_slides, "10 · Fitur Lengkap UI",
        "Eksplorasi Personalisasi, Direktori Users, Evaluasi & Klaster",
        "Empat halaman terintegrasi dalam satu aplikasi web yang responsif tanpa reload",
    )

    quad = [
        ("Personalisasi Active User #414 (Cluster 5)", SCREENSHOTS_DIR / "02_ui_rekomendasi_user414.png", C_OK),
        ("Direktori 610 Active Users & Filter 8 Klaster", SCREENSHOTS_DIR / "05_ui_users_directory.png", C_INFO),
        ("Dasbor Evaluasi 5-Fold Cross-Validation", SCREENSHOTS_DIR / "03_ui_tab_evaluasi.png", C_AMBER),
        ("Matriks Afinitas 8×8 & Block Inspector Interaktif", SCREENSHOTS_DIR / "04_ui_tab_eda_cocluster.png", C_VIOLET),
    ]
    for idx, (cap, imgp, col) in enumerate(quad):
        col_i = idx % 2
        row_i = idx // 2
        qx = 0.55 + col_i * 6.22
        qy = 1.58 + row_i * 2.82
        add_rect(s11, qx, qy, 6.02, 2.68, fill_color=C_CARD, border_color=C_BORDER, radius=0.05)
        add_text(s11, qx + 0.16, qy + 0.08, 5.70, 0.24, f"●  {cap}", font_size=10.2, color=col, bold=True)
        add_image_fit(s11, imgp, qx + 0.12, qy + 0.34, 5.78, 2.26)

    add_notes(
        s11,
        "Selain halaman Recommend untuk User #1, UI kami menyediakan pengujian personalisasi instan seperti pada User #414 di kiri atas, direktori seluruh 610 active users yang dapat difilter berdasarkan 8 klaster pengguna di kanan atas, dasbor metrik dan grafik 5-Fold Cross-Validation di kiri bawah, serta matriks afinitas 8×8 interaktif di kanan bawah di mana klik pada sel mana saja akan menampilkan film representatif dari klaster item tersebut."
    )

    # ==========================================================================
    # SLIDE 12: KESIMPULAN, KETERBATASAN & AKSES SOURCE CODE (PENUTUP)
    # ==========================================================================
    s12 = prs.slides.add_slide(blank)
    set_slide_bg(s12)
    add_header_chrome(
        s12, 12, total_slides, "11 · Penutup",
        "Kesimpulan, Keterbatasan & Akses Source Code",
        "Ringkasan capaian proyek dan tautan repositori GitHub siap verifikasi",
    )

    # 3 Top Summary Cards
    closing_cards = [
        (
            "Kesimpulan Utama", C_OK, C_OK_BG,
            [
                ("Non-MF Terbukti Unggul:", "Soft Co-Clustering (8×8, β=0.6) melampaui seluruh baseline & Hard Co-Clustering klasik."),
                ("Performa 5-Fold CV:", "RMSE 0.8617 ± 0.0079 · MAE 0.6620 ± 0.0049 · P@10 76.28% · NDCG@10 0.8057."),
                ("End-to-End Siap Pakai:", "Dilengkapi antarmuka web modern bergaya RoALT dengan respon < 20 ms."),
            ],
        ),
        (
            "Keterbatasan & Pengembangan", C_AMBER, C_AMBER_BG,
            [
                ("Cold-Start Problem:", "Pengguna/film baru tanpa rating jatuh kembali ke bias global/item."),
                ("Popularity Concentration:", "Catalog coverage 4,76% fokus pada film berperingkat tinggi."),
                ("Pengembangan Lanjutan:", "Integrasi hybrid dengan genre & tags.csv serta re-ranking diversifikasi."),
            ],
        ),
        (
            "Cara Menjalankan Demo", C_INFO, C_INFO_BG,
            [
                ("1. Instalasi:", "pip install -r requirements.txt"),
                ("2. Evaluasi 5-Fold CV:", "python src/evaluate.py"),
                ("3. Jalankan Web UI:", "python app.py  →  http://127.0.0.1:8501"),
            ],
        ),
    ]
    for i, (ctitle, ccol, cbg, citems) in enumerate(closing_cards):
        cx = 0.55 + i * 4.14
        add_rect(s12, cx, 1.65, 3.94, 3.05, fill_color=C_CARD, border_color=C_BORDER, radius=0.06)
        add_pill(s12, cx + 0.20, 1.85, 2.55, 0.30, f"●  {ctitle}", bg=cbg, fg=ccol, border=C_BORDER, font_size=9.5)
        add_bullets(s12, cx + 0.20, 2.30, 3.54, 2.28, citems, font_size=10.8, bullet_color=ccol, space_after=8)

    # Prominent Bottom Repository & Closing Banner
    add_rect(s12, 0.55, 4.94, 12.23, 2.08, fill_color=C_WELL, border_color=C_BORDER_HI, border_pt=1.2, radius=0.08)
    add_pill(s12, 0.82, 5.16, 2.35, 0.30, "SOURCE CODE & AKSES", bg=C_WHITE, fg=C_DARK, border=None, font_size=9.5, bold=True)
    add_text(s12, 0.82, 5.58, 7.6, 0.40, GITHUB_REPO_URL, font_size=16, color=C_OK, bold=True, font_name=FONT_MONO)
    add_text(s12, 0.82, 6.02, 7.6, 0.35, f"Akses diberikan ke email dosen:  {cfg['email_dosen']}", font_size=12, color=C_FG)
    add_text(s12, 0.82, 6.40, 7.6, 0.35, "Referensi: George & Merugu (ICDM 2005) · Banerjee et al. (JMLR 2007) · Harper & Konstan (MovieLens 2015)", font_size=9.5, color=C_FG3)

    add_rect(s12, 8.75, 5.18, 3.76, 1.60, fill_color=C_CARD, border_color=C_BORDER, radius=0.10)
    add_text(s12, 8.95, 5.42, 3.36, 0.50, "Terima Kasih", font_size=26, color=C_WHITE, bold=True, align=PP_ALIGN.CENTER)
    add_text(s12, 8.95, 6.02, 3.36, 0.45, "Diskusi & Sesi Tanya Jawab", font_size=12, color=C_FG2, align=PP_ALIGN.CENTER)

    add_notes(
        s12,
        "Sebagai kesimpulan, sistem rekomendasi film berbasis Model-Based Collaborative Filtering non-Matrix Factorization dengan Probabilistic Soft Co-Clustering (8×8) berhasil mencapai RMSE 0,8617, MAE 0,6620, Precision@10 76,28%, dan NDCG@10 0,8057 pada 5-Fold Cross-Validation, serta dilengkapi UI interaktif bergaya RoALT. Seluruh source code tersedia di GitHub pada tautan di layar dan dapat dijalankan dengan satu perintah python app.py. Terima kasih atas perhatiannya, kami persilakan bila ada pertanyaan."
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Generated PowerPoint presentation -> {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB, {len(prs.slides)} slides)")


def main() -> None:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("[1/2] Generating dark-theme 300-DPI charts for presentation slides...")
    generate_dark_slide_charts(data)

    print("[2/2] Building 12-slide RoALT-style Obsidian presentation (.pptx)...")
    build_presentation(cfg, data)


if __name__ == "__main__":
    main()
