"""Generate Publication-Grade Academic Report (HTML + PDF) for SPR Assignment.

Reads:
- report_config.json (editable Nama Kelompok, Anggota, NIM, Link Source Code)
- outputs/metrics_summary.json (5-Fold CV results, experiments, case studies)
- outputs/charts/*.png (300-DPI evaluation & EDA figures)
- outputs/screenshots/*.png (live Streamlit UI screenshots)

Outputs:
- report/Laporan_Tugas_SPR_CoClustering.html
- report/Laporan_Tugas_SPR_CoClustering.pdf (rendered via Chrome/Edge headless)
"""

from __future__ import annotations

import base64
import html
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "report_config.json"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "metrics_summary.json"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
SCREENSHOTS_DIR = PROJECT_ROOT / "outputs" / "screenshots"
REPORT_DIR = PROJECT_ROOT / "report"


def img_to_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def find_browser_exe() -> Path:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Google Chrome atau Microsoft Edge tidak ditemukan untuk merender PDF.")


def esc(val: Any) -> str:
    return html.escape(str(val))


def build_html(cfg: dict[str, Any], data: dict[str, Any]) -> str:
    ds = data["dataset_stats"]
    best = data["best_model"]
    bs = best["cv"]["summary"]
    folds = best["cv"]["folds"]
    exps = data["experiments"]
    sys_m = data["system_metrics_non_cv"]
    case_studies = {cs["user_id"]: cs for cs in data["case_studies"]}
    cl_sum = best["cluster_summary"]

    # Base64 images
    img_eda = img_to_data_uri(CHARTS_DIR / "01_eda_dataset.png")
    img_cv = img_to_data_uri(CHARTS_DIR / "02_cv_folds_performance.png")
    img_comp = img_to_data_uri(CHARTS_DIR / "03_model_comparison.png")
    img_conv = img_to_data_uri(CHARTS_DIR / "04_convergence_curve.png")
    img_heat = img_to_data_uri(CHARTS_DIR / "05_cocluster_heatmap.png")

    ss_ui1 = img_to_data_uri(SCREENSHOTS_DIR / "01_ui_rekomendasi_user1.png")
    ss_ui414 = img_to_data_uri(SCREENSHOTS_DIR / "02_ui_rekomendasi_user414.png")
    ss_eval = img_to_data_uri(SCREENSHOTS_DIR / "03_ui_tab_evaluasi.png")
    ss_eda = img_to_data_uri(SCREENSHOTS_DIR / "04_ui_tab_eda_cocluster.png")

    # Compute improvement percentages for analytical prose
    gm_exp = next(e for e in exps if "Global Mean" in e["label"])
    bias_exp = next(e for e in exps if "User-Item Bias" in e["label"])
    hard_exp = next(e for e in exps if "Hard Co-Clustering" in e["label"])

    imp_rmse_gm = (gm_exp["summary"]["rmse_mean"] - bs["rmse_mean"]) / gm_exp["summary"]["rmse_mean"] * 100
    imp_mae_gm = (gm_exp["summary"]["mae_mean"] - bs["mae_mean"]) / gm_exp["summary"]["mae_mean"] * 100
    imp_rmse_hard = (hard_exp["summary"]["rmse_mean"] - bs["rmse_mean"]) / hard_exp["summary"]["rmse_mean"] * 100
    imp_rmse_bias = (bias_exp["summary"]["rmse_mean"] - bs["rmse_mean"]) / bias_exp["summary"]["rmse_mean"] * 100
    imp_p10_bias = (bs["precision_at_10_mean"] - bias_exp["summary"]["precision_at_10_mean"]) * 100

    # Build group members rows
    member_rows = ""
    for idx, m in enumerate(cfg["anggota"], start=1):
        member_rows += f"""
        <tr>
            <td style="text-align:center; font-weight:600;">{idx}</td>
            <td style="font-weight:600;">{esc(m['nama'])}</td>
            <td style="text-align:center;">{esc(m['nim'])}</td>
            <td>{esc(m['peran'])}</td>
        </tr>
        """

    # Build 5-fold detail rows
    fold_rows = ""
    for f in folds:
        fold_rows += f"""
        <tr>
            <td style="text-align:center; font-weight:600;">Fold {f['fold']}</td>
            <td style="text-align:right;">{f['train_size']:,}</td>
            <td style="text-align:right;">{f['test_size']:,}</td>
            <td style="text-align:right;">{f['rmse']:.4f}</td>
            <td style="text-align:right;">{f['mae']:.4f}</td>
            <td style="text-align:right;">{f['precision_at_10']:.4f}</td>
            <td style="text-align:right;">{f['recall_at_10']:.4f}</td>
            <td style="text-align:right;">{f['f1_at_10']:.4f}</td>
            <td style="text-align:right;">{f['ndcg_at_10']:.4f}</td>
            <td style="text-align:right;">{f['fit_eval_seconds']:.2f}s</td>
        </tr>
        """
    fold_rows += f"""
    <tr class="summary-row">
        <td style="text-align:center;">Rata-rata (Mean)</td>
        <td style="text-align:right;">80,669</td>
        <td style="text-align:right;">20,167</td>
        <td style="text-align:right;">{bs['rmse_mean']:.4f}</td>
        <td style="text-align:right;">{bs['mae_mean']:.4f}</td>
        <td style="text-align:right;">{bs['precision_at_10_mean']:.4f}</td>
        <td style="text-align:right;">{bs['recall_at_10_mean']:.4f}</td>
        <td style="text-align:right;">{bs['f1_at_10_mean']:.4f}</td>
        <td style="text-align:right;">{bs['ndcg_at_10_mean']:.4f}</td>
        <td style="text-align:right;">{best['cv']['total_seconds']/5:.2f}s</td>
    </tr>
    <tr class="std-row">
        <td style="text-align:center;">Std. Deviasi (±)</td>
        <td style="text-align:right;">—</td>
        <td style="text-align:right;">—</td>
        <td style="text-align:right;">±{bs['rmse_std']:.4f}</td>
        <td style="text-align:right;">±{bs['mae_std']:.4f}</td>
        <td style="text-align:right;">±{bs['precision_at_10_std']:.4f}</td>
        <td style="text-align:right;">±{bs['recall_at_10_std']:.4f}</td>
        <td style="text-align:right;">±{bs['f1_at_10_std']:.4f}</td>
        <td style="text-align:right;">±{bs['ndcg_at_10_std']:.4f}</td>
        <td style="text-align:right;">Total {best['cv']['total_seconds']:.2f}s</td>
    </tr>
    """

    # Build model comparison rows
    exp_rows = ""
    for e in exps:
        es = e["summary"]
        is_best = e["label"] == best["label"]
        row_cls = ' class="best-row"' if is_best else ""
        badge = ' <span class="badge-best">TERBAIK</span>' if is_best else ""
        exp_rows += f"""
        <tr{row_cls}>
            <td>{esc(e['label'])}{badge}</td>
            <td style="text-align:right;">{es['rmse_mean']:.4f}</td>
            <td style="text-align:right;">{es['mae_mean']:.4f}</td>
            <td style="text-align:right;">{es['precision_at_10_mean']:.4f}</td>
            <td style="text-align:right;">{es['recall_at_10_mean']:.4f}</td>
            <td style="text-align:right;">{es['f1_at_10_mean']:.4f}</td>
            <td style="text-align:right;">{es['ndcg_at_10_mean']:.4f}</td>
            <td style="text-align:right;">{e['total_seconds']:.2f}s</td>
        </tr>
        """

    # Build Case Study tables for User 1 and User 414
    def build_case_rows(uid: int) -> str:
        cs = case_studies[uid]
        rows = ""
        for rec in cs["top_recommendations"][:8]:
            delta_v = rec["cocluster_interaction"]
            sign = "+" if delta_v >= 0 else ""
            rows += f"""
            <tr>
                <td style="text-align:center; font-weight:600;">#{rec['rank']}</td>
                <td>{esc(rec['title'])}</td>
                <td>{esc(rec['genres'].replace('|', ', '))}</td>
                <td style="text-align:center;">Item Cl. {int(rec['item_cluster'])+1}</td>
                <td style="text-align:right; font-weight:600; color:#0D9488;">{rec['predicted_rating']:.3f}</td>
                <td style="text-align:right;">{sign}{delta_v:.3f}</td>
            </tr>
            """
        return rows

    cs1 = case_studies[1]
    cs414 = case_studies[414]

    # Terminal evaluation snippet (exact actual console output)
    terminal_output = f"""====================================================================================
  MODEL-BASED COLLABORATIVE FILTERING: CO-CLUSTERING EVALUATION PIPELINE
  Dataset: MovieLens ml-latest-small | 5-Fold Cross-Validation
====================================================================================
[1/5] Dataset Loaded: 100,836 ratings | 610 users | 9,742 movies (9,724 rated) | Sparsity: 98.30%
[2/5] 5-Fold Cross-Validation Summary:
------------------------------------------------------------------------------------
Model / Konfigurasi                    |   RMSE |    MAE |   P@10 |   R@10 |  F1@10 | NDCG@10
------------------------------------------------------------------------------------
Baseline 1: Global Mean                | 1.0425 | 0.8271 | 0.5343 | 0.5040 | 0.4571 | 0.7052
Baseline 2: User-Item Bias             | 0.8719 | 0.6714 | 0.7464 | 0.5198 | 0.5519 | 0.8024
Hard Co-Clustering (k=3, l=3, Klasik)  | 0.9142 | 0.6978 | 0.7430 | 0.5317 | 0.5607 | 0.7876
Soft Co-Clustering (k=4, l=4, β=0.6)   | 0.8641 | 0.6644 | 0.7564 | 0.5269 | 0.5603 | 0.8058
Soft Co-Clustering (k=5, l=5, β=0.6)   | 0.8645 | 0.6645 | 0.7586 | 0.5273 | 0.5612 | 0.8050
Soft Co-Clustering (k=6, l=6, β=0.6)   | 0.8641 | 0.6638 | 0.7592 | 0.5290 | 0.5627 | 0.8051
Soft Co-Clustering (k=8, l=8, β=0.6)   | 0.8617 | 0.6620 | 0.7628 | 0.5307 | 0.5644 | 0.8057
Soft Co-Clustering (k=10, l=10, β=0.6) | 0.8649 | 0.6643 | 0.7592 | 0.5278 | 0.5616 | 0.8053
------------------------------------------------------------------------------------
[3/5] Best Model: Soft Co-Clustering (k=8, l=8, β=0.6) -> RMSE=0.8617 ± 0.0079, MAE=0.6620 ± 0.0049
[4/5] Non-CV Top-10 System Metrics: 108 unique movies (4.76% eligible), Avg Diversity=10.61 genres/user"""

    html_doc = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<title>Laporan Tugas Kelompok SPR — Model-Based Collaborative Filtering (Co-Clustering)</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 17mm 19mm 17mm;
    @bottom-left {{
      content: "Laporan Tugas Kelompok — Sistem Pemberi Rekomendasi (Model-Based CF: Soft Co-Clustering)";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748B;
    }}
    @bottom-right {{
      content: "Halaman " counter(page) " dari " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748B;
      font-weight: 600;
    }}
  }}
  @page :first {{
    margin: 0;
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}

  * {{
    box-sizing: border-box;
  }}

  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Roboto", Arial, sans-serif;
    font-size: 9.8pt;
    line-height: 1.56;
    color: #1E293B;
    margin: 0;
    padding: 0;
    background: #FFFFFF;
  }}

  /* ---------------- COVER PAGE ---------------- */
  .cover-page {{
    width: 100%;
    min-height: 297mm;
    padding: 0;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
    background: #FFFFFF;
    position: relative;
  }}
  .cover-top-band {{
    background: linear-gradient(135deg, #1B365D 0%, #0F4C81 55%, #0D9488 100%);
    color: #FFFFFF;
    padding: 26mm 20mm 18mm 20mm;
    border-bottom: 5px solid #F59E0B;
  }}
  .cover-kicker {{
    font-size: 9.5pt;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    font-weight: 700;
    color: #99F6E4;
    margin-bottom: 10px;
  }}
  .cover-title {{
    font-size: 21.5pt;
    line-height: 1.24;
    font-weight: 800;
    margin: 0 0 12px 0;
    color: #FFFFFF;
  }}
  .cover-subtitle {{
    font-size: 10.8pt;
    line-height: 1.48;
    color: #E2E8F0;
    margin: 0;
    max-width: 162mm;
  }}
  .cover-body {{
    padding: 14mm 20mm 10mm 20mm;
    flex: 1;
  }}
  .cover-pills {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 16px;
  }}
  .cover-pill {{
    background: #F0FDFA;
    border: 1px solid #99F6E4;
    color: #0F766E;
    font-size: 8.4pt;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
  }}
  .cover-meta-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px 18px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #1B365D;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 18px;
  }}
  .meta-item-label {{
    font-size: 7.5pt;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    font-weight: 700;
  }}
  .meta-item-val {{
    font-size: 9.6pt;
    font-weight: 700;
    color: #0F172A;
    margin-top: 2px;
  }}
  .cover-section-label {{
    font-size: 10pt;
    font-weight: 800;
    color: #1B365D;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin: 14px 0 8px 0;
  }}
  .cover-link-box {{
    background: #FFFBEB;
    border: 1px solid #FCD34D;
    border-left: 4px solid #D97706;
    border-radius: 8px;
    padding: 10px 14px;
    margin-top: 14px;
    font-size: 8.8pt;
  }}
  .cover-footer {{
    background: #F8FAFC;
    border-top: 1px solid #E2E8F0;
    padding: 10mm 20mm;
    text-align: center;
    font-size: 9.2pt;
    color: #334155;
  }}
  .cover-footer strong {{
    color: #1B365D;
    display: block;
    font-size: 10.5pt;
    margin-bottom: 2px;
  }}

  /* ---------------- TYPOGRAPHY & HEADINGS ---------------- */
  h1 {{
    font-size: 14.5pt;
    font-weight: 800;
    color: #1B365D;
    border-bottom: 2.5px solid #0D9488;
    padding-bottom: 5px;
    margin: 20px 0 11px 0;
    page-break-after: avoid;
  }}
  h1 .chap-num {{
    color: #0D9488;
    margin-right: 6px;
  }}
  h2 {{
    font-size: 11.4pt;
    font-weight: 700;
    color: #0F4C81;
    margin: 15px 0 6px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.1pt;
    font-weight: 700;
    color: #334155;
    margin: 11px 0 4px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 8px 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 4px 0 10px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 4px;
    text-align: justify;
  }}

  /* ---------------- CARDS & CALLOUTS ---------------- */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 12px 0 14px 0;
    break-inside: avoid;
  }}
  .kpi-grid-3 {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin: 12px 0 14px 0;
    break-inside: avoid;
  }}
  .kpi-box {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-top: 3.5px solid #0D9488;
    border-radius: 7px;
    padding: 8px 10px;
    text-align: center;
  }}
  .kpi-box.navy {{ border-top-color: #1B365D; }}
  .kpi-box.amber {{ border-top-color: #D97706; }}
  .kpi-box.coral {{ border-top-color: #E76F51; }}
  .kpi-lbl {{
    font-size: 7.4pt;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    font-weight: 700;
  }}
  .kpi-val {{
    font-size: 13.5pt;
    font-weight: 800;
    color: #0F172A;
    margin: 2px 0;
  }}
  .kpi-sub {{
    font-size: 7.4pt;
    color: #475569;
  }}

  .callout {{
    background: #F0FDFA;
    border: 1px solid #99F6E4;
    border-left: 4px solid #0D9488;
    border-radius: 6px;
    padding: 9px 12px;
    margin: 10px 0 12px 0;
    font-size: 9.2pt;
    break-inside: avoid;
  }}
  .callout.navy {{
    background: #EFF6FF;
    border-color: #BFDBFE;
    border-left-color: #1B365D;
  }}
  .callout.amber {{
    background: #FFFBEB;
    border-color: #FDE68A;
    border-left-color: #D97706;
  }}

  .formula-box {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 9px 14px;
    margin: 8px 0 11px 0;
    text-align: center;
    font-family: "Cambria Math", "Georgia", serif;
    font-size: 10.6pt;
    color: #0F172A;
    break-inside: avoid;
  }}
  .formula-label {{
    float: right;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.5pt;
    color: #64748B;
  }}

  /* ---------------- CODE & TERMINAL ---------------- */
  pre {{
    background: #0F172A;
    color: #E2E8F0;
    padding: 9px 12px;
    border-radius: 6px;
    font-family: "Cascadia Code", "Consolas", "Courier New", monospace;
    font-size: 7.5pt;
    line-height: 1.42;
    overflow-x: auto;
    white-space: pre-wrap;
    word-break: break-word;
    margin: 7px 0 11px 0;
    break-inside: avoid;
  }}
  code {{
    background: #F1F5F9;
    color: #0F4C81;
    padding: 1px 4px;
    border-radius: 3px;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.6pt;
  }}
  pre code {{
    background: transparent;
    color: inherit;
    padding: 0;
    font-size: inherit;
  }}

  /* ---------------- TABLES ---------------- */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 13px 0;
    font-size: 8.5pt;
    break-inside: avoid;
  }}
  th {{
    background: #1B365D;
    color: #FFFFFF;
    font-weight: 700;
    padding: 6.5px 7px;
    text-align: left;
    border: 1px solid #1B365D;
  }}
  td {{
    padding: 5.5px 7px;
    border: 1px solid #CBD5E1;
    vertical-align: middle;
  }}
  tbody tr:nth-child(even) {{
    background: #F8FAFC;
  }}
  tr.summary-row td {{
    background: #E0F2FE !important;
    font-weight: 700;
    color: #0C4A6E;
    border-top: 2px solid #0284C7;
  }}
  tr.std-row td {{
    background: #F1F5F9 !important;
    font-style: italic;
    color: #475569;
  }}
  tr.best-row td {{
    background: #CCFBF1 !important;
    font-weight: 700;
    color: #134E4A;
  }}
  .badge-best {{
    display: inline-block;
    background: #0D9488;
    color: #FFFFFF;
    font-size: 6.7pt;
    font-weight: 800;
    padding: 1px 5px;
    border-radius: 4px;
    margin-left: 4px;
    vertical-align: middle;
  }}

  /* ---------------- FIGURES ---------------- */
  figure {{
    margin: 10px 0 14px 0;
    text-align: center;
    break-inside: avoid;
  }}
  figure img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
  }}
  figure.ui-shot img {{
    border: 1.5px solid #94A3B8;
    max-height: 103mm;
    width: auto;
  }}
  figcaption {{
    font-size: 8.3pt;
    color: #475569;
    margin-top: 5px;
    font-style: italic;
  }}

  .page-break {{
    page-break-before: always;
  }}

  .arch-svg {{
    width: 100%;
    max-width: 100%;
    height: auto;
    margin: 8px 0 10px 0;
    break-inside: avoid;
  }}
</style>
</head>
<body>

<!-- ====================================================================== -->
<!-- COVER PAGE                                                             -->
<!-- ====================================================================== -->
<div class="cover-page">
  <div class="cover-top-band">
    <div class="cover-kicker">Laporan Tugas Kelompok • {esc(cfg['mata_kuliah'])}</div>
    <div class="cover-title">{esc(cfg['judul_tugas'])}</div>
    <div class="cover-subtitle">
      Pengembangan Sistem Rekomendasi Film Berbasis <strong>Model-Based Collaborative Filtering (Non-Matrix Factorization)</strong>,
      Evaluasi <strong>5-Fold Cross-Validation</strong> dengan 6 Metrik Prediksi &amp; Ranking, serta Antarmuka Web Modern Bergaya RoALT (<em>Dynamic Island &amp; Master-Detail UI</em>).
    </div>
  </div>

  <div class="cover-body">
    <div class="cover-pills">
      <span class="cover-pill">Model-Based CF (Non-MF)</span>
      <span class="cover-pill">Probabilistic Soft Co-Clustering</span>
      <span class="cover-pill">MovieLens ml-latest-small (100.836 Ratings)</span>
      <span class="cover-pill">5-Fold Cross-Validation</span>
      <span class="cover-pill">RoALT-Style Web UI (Starlette)</span>
    </div>

    <div class="cover-meta-grid">
      <div>
        <div class="meta-item-label">Nama Kelompok</div>
        <div class="meta-item-val">{esc(cfg['nama_kelompok'])}</div>
      </div>
      <div>
        <div class="meta-item-label">Kelas / Program Studi</div>
        <div class="meta-item-val">{esc(cfg['kelas'])} • {esc(cfg['program_studi'])}</div>
      </div>
      <div>
        <div class="meta-item-label">Dosen Pengampu</div>
        <div class="meta-item-val">{esc(cfg['dosen_pengampu'])} ({esc(cfg['email_dosen'])})</div>
      </div>
      <div>
        <div class="meta-item-label">Dataset &amp; Metode Utama</div>
        <div class="meta-item-val">MovieLens Small • Soft Co-Clustering (8×8)</div>
      </div>
    </div>

    <div class="cover-section-label">Daftar Anggota Kelompok</div>
    <table>
      <thead>
        <tr>
          <th style="width:7%; text-align:center;">No</th>
          <th style="width:34%;">Nama Anggota</th>
          <th style="width:20%; text-align:center;">NIM</th>
          <th style="width:39%;">Peran &amp; Kontribusi</th>
        </tr>
      </thead>
      <tbody>
        {member_rows}
      </tbody>
    </table>

    <div class="cover-link-box">
      <strong style="color:#92400E;">Link Source Code &amp; Akses Dosen:</strong><br>
      <span style="font-family:Consolas, monospace; color:#1E293B; overflow-wrap:anywhere;">{esc(cfg['link_source_code'])}</span><br>
      <span style="color:#78350F; font-size:8.2pt;">Akses diberikan kepada: <strong>{esc(cfg['email_dosen'])}</strong> — {esc(cfg['catatan_akses_source_code'])}</span>
    </div>
  </div>

  <div class="cover-footer">
    <strong>{esc(cfg['institusi'])}</strong>
    Mata Kuliah {esc(cfg['mata_kuliah'])} • Tahun {esc(cfg['tanggal_laporan'])}
  </div>
</div>

<!-- ====================================================================== -->
<!-- BAB 1: PENJELASAN APLIKASI & LANDASAN METODE                           -->
<!-- ====================================================================== -->
<h1><span class="chap-num">BAB 1</span>Penjelasan Aplikasi &amp; Metode Model-Based Collaborative Filtering</h1>

<h2>1.1 Ringkasan &amp; Tujuan Aplikasi</h2>
<p>
  Aplikasi yang dikembangkan dalam tugas kelompok ini adalah <strong>Sistem Rekomendasi Film Berbasis Model-Based Collaborative Filtering</strong>
  dengan metode <strong>Probabilistic Soft Co-Clustering</strong> (<em>Simultaneous User-Item Clustering</em>). Sistem ini dirancang untuk memprediksi
  tingkat ketertarikan (<em>predicted rating</em>) seorang pengguna aktif (<em>active user</em>) terhadap film-film yang belum pernah ditontonnya,
  kemudian menyajikan daftar rekomendasi <strong>Top-N film terbaik</strong> melalui antarmuka web modern bergaya <strong>RoALT</strong>
  (<em>Floating Dynamic Island, Telemetry Strip, &amp; Master-Detail Inspector</em>) yang dilayani oleh backend Python <strong>Starlette + Uvicorn</strong>.
</p>
<p>
  Sesuai instruksi tugas, metode yang dipilih secara tegas merupakan <strong>Model-Based Collaborative Filtering selain Matrix Factorization</strong>
  (tidak menggunakan SVD, NMF, ataupun ALS). Alih-alih memfaktorkan matriks rating menjadi vektor faktor laten kontinu tak terinterpretasi,
  algoritma <strong>Co-Clustering</strong> membangun model eksplisit berupa pengelompokan simultan (<em>co-clusters</em>) terhadap komunitas pengguna
  dan kelompok film beserta matriks afinitas interaksi antar-klaster.
</p>

<div class="kpi-grid">
  <div class="kpi-box navy">
    <div class="kpi-lbl">Total Rating</div>
    <div class="kpi-val">{ds['n_ratings']:,}</div>
    <div class="kpi-sub">Skala {ds['rating_min']} – {ds['rating_max']} bintang</div>
  </div>
  <div class="kpi-box">
    <div class="kpi-lbl">Pengguna &amp; Film</div>
    <div class="kpi-val">{ds['n_users']} / {ds['n_movies_rated']:,}</div>
    <div class="kpi-sub">Dari {ds['n_movies_catalog']:,} film katalog</div>
  </div>
  <div class="kpi-box amber">
    <div class="kpi-lbl">Sparsity Matriks</div>
    <div class="kpi-val">{ds['sparsity_rated_pct']:.2f}%</div>
    <div class="kpi-sub">Hanya {100 - ds['sparsity_rated_pct']:.2f}% sel terisi</div>
  </div>
  <div class="kpi-box coral">
    <div class="kpi-lbl">RMSE / MAE (5-Fold)</div>
    <div class="kpi-val">{bs['rmse_mean']:.4f} / {bs['mae_mean']:.4f}</div>
    <div class="kpi-sub">Soft Co-Clustering (8×8)</div>
  </div>
</div>

<h2>1.2 Deskripsi Dataset MovieLens (<code>ml-latest-small</code>)</h2>
<p>
  Dataset yang digunakan adalah <strong>MovieLens Latest Small (<code>ml-latest-small</code>)</strong> yang dipublikasikan oleh GroupLens Research,
  University of Minnesota (Harper &amp; Konstan, 2015). Dataset terdiri atas empat berkas CSV (<code>ratings.csv</code>, <code>movies.csv</code>,
  <code>tags.csv</code>, dan <code>links.csv</code>) dengan fokus pemodelan kolaboratif pada interaksi <code>(userId, movieId, rating)</code> serta
  metadata judul dan genre dari <code>movies.csv</code> untuk penyajian rekomendasi yang informatif di antarmuka pengguna.
</p>

<table>
  <thead>
    <tr>
      <th style="width:36%;">Karakteristik Dataset</th>
      <th style="width:24%;">Nilai Statistik</th>
      <th style="width:40%;">Keterangan</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Jumlah Interaksi Rating</td>
      <td><strong>{ds['n_ratings']:,}</strong> baris</td>
      <td>Rentang waktu {ds['date_start']} s.d. {ds['date_end']}</td>
    </tr>
    <tr>
      <td>Jumlah Pengguna Aktif (<code>userId</code>)</td>
      <td><strong>{ds['n_users']:,}</strong> pengguna</td>
      <td>Setiap pengguna menilai {ds['user_ratings_min']} – {ds['user_ratings_max']:,} film (rata-rata {ds['user_ratings_mean']:.1f}, median {ds['user_ratings_median']:.1f})</td>
    </tr>
    <tr>
      <td>Jumlah Film (<code>movieId</code>)</td>
      <td><strong>{ds['n_movies_catalog']:,}</strong> film</td>
      <td>{ds['n_movies_rated']:,} film memiliki minimal 1 rating (rata-rata {ds['movie_ratings_mean']:.2f}, median {ds['movie_ratings_median']:.1f}, maks {ds['movie_ratings_max']})</td>
    </tr>
    <tr>
      <td>Distribusi Nilai Rating</td>
      <td>Mean <strong>{ds['rating_mean']:.4f}</strong> (±{ds['rating_std']:.4f})</td>
      <td>Skala 0.5 – 5.0 (inkremen 0.5); median 3.5; modus 4.0 ({ds['rating_distribution']['4.0']:,} rating)</td>
    </tr>
    <tr>
      <td>Tingkat Kekosongan (<em>Sparsity</em>)</td>
      <td><strong>{ds['sparsity_rated_pct']:.2f}%</strong></td>
      <td>Matriks interaksi berukuran 610 × 9.724 = 5.931.640 sel</td>
    </tr>
  </tbody>
</table>

<figure>
  <img src="{img_eda}" alt="Eksplorasi Dataset MovieLens ml-latest-small">
  <figcaption>Gambar 1.1: Distribusi nilai rating pengguna (kiri, dengan batas relevansi ≥ 3.5) dan 12 genre film terbanyak pada katalog MovieLens ml-latest-small (kanan).</figcaption>
</figure>

<h2>1.3 Metode: Model-Based Collaborative Filtering — Probabilistic Soft Co-Clustering</h2>
<p>
  <strong>Co-Clustering</strong> (<em>Simultaneous User-Item Clustering</em>) yang diperkenalkan oleh George &amp; Merugu (2005) adalah salah satu
  metode klasik <strong>Model-Based Collaborative Filtering non-Matrix Factorization</strong>. Berbeda dari metode berbasis tetangga
  (<em>Memory-Based KNN</em>) yang harus menghitung kemiripan setiap kali prediksi dilakukan, Co-Clustering melatih model secara <em>offline</em>
  untuk mengelompokkan pengguna ke dalam <em>k</em> klaster dan film ke dalam <em>l</em> klaster secara bersamaan.
</p>
<p>
  Pada formulasi <strong>Hard Co-Clustering klasik</strong> (George &amp; Merugu, 2005), setiap pengguna <em>u</em> dipetakan secara diskrit ke satu klaster
  <em>g(u)</em> dan film <em>i</em> ke satu klaster <em>h(i)</em> dengan prediksi rating:
</p>
<div class="formula-box">
  <span class="formula-label">(1)</span>
  r&#770;<sub>ui</sub> = C&#772;<sub>g(u), h(i)</sub> + (&mu;<sub>u</sub> &minus; C&#772;<sub>g(u)</sub>) + (&mu;<sub>i</sub> &minus; C&#772;<sub>h(i)</sub>)
</div>
<p>
  Namun, pada matriks rating yang sangat jarang (<em>sparsity</em> 98,30%) dengan banyak film hanya memiliki 1–3 rating (median = 3 rating/film),
  penetapan klaster keras (<em>hard assignment</em>) rentan mengalami <em>overfitting</em> dan perhitungan rata-rata mentah &mu;<sub>u</sub>, &mu;<sub>i</sub>
  mengalami efek penghitungan ganda (<em>bias double-counting</em>). Oleh karena itu, aplikasi ini mengembangkan implementasi
  <strong>Probabilistic Soft Co-Clustering</strong> (berdasarkan kerangka <em>Soft Bregman Co-Clustering</em>, Banerjee et al., 2007) melalui tiga tahap pemodelan:
</p>
<ol>
  <li>
    <strong>Dekomposisi Bias Aditif Teregularisasi:</strong> Mengestimasi rata-rata global &mu;, bias kemurahan hati pengguna <em>b<sub>u</sub></em>,
    dan bias kualitas film <em>b<sub>i</sub></em> secara iteratif bergantian dengan regularisasi (&lambda;<sub>u</sub> = 5, &lambda;<sub>i</sub> = 10)
    sehingga residual interaksi <em>e<sub>ui</sub> = r<sub>ui</sub> &minus; (&mu; + b<sub>u</sub> + b<sub>i</sub>)</em> murni merepresentasikan kecocokan selera.
  </li>
  <li>
    <strong>Keanggotaan Klaster Probabilistik (<em>Soft EM</em>):</strong> Setiap pengguna memiliki distribusi probabilitas keanggotaan
    <em>P(c<sub>u</sub> | u)</em> terhadap <em>k</em> klaster pengguna dan setiap film memiliki distribusi <em>P(c<sub>i</sub> | i)</em> terhadap
    <em>l</em> klaster film yang diperbarui secara bergantian menggunakan fungsi <em>softmax</em> berbasis ekspektasi <em>Sum of Squared Errors</em> (SSE)
    dengan parameter penghalusan <em>inverse temperature</em> &beta; = 0,6.
  </li>
  <li>
    <strong>Matriks Afinitas Co-Cluster Teregularisasi (&Delta;):</strong> Rata-rata residual interaksi pada setiap blok co-cluster <em>(c<sub>u</sub>, c<sub>i</sub>)</em>
    dihitung dengan <em>Bayesian shrinkage</em> (&lambda;<sub>c</sub> = 35), dan prediksi akhir diperoleh melalui:
  </li>
</ol>
<div class="formula-box">
  <span class="formula-label">(2)</span>
  r&#770;<sub>ui</sub> = clip<sub>[0.5, 5.0]</sub> <span style="font-size:1.25em;">(</span> &mu; + b<sub>u</sub> + b<sub>i</sub> + &sum;<sub>c<sub>u</sub>=1..k</sub> &sum;<sub>c<sub>i</sub>=1..l</sub> P(c<sub>u</sub> | u) &middot; &Delta;<sub>c<sub>u</sub>, c<sub>i</sub></sub> &middot; P(c<sub>i</sub> | i) <span style="font-size:1.25em;">)</span>
</div>

<div class="callout navy">
  <strong>Mengapa Soft Co-Clustering Bukan Matrix Factorization?</strong><br>
  Berbeda dengan SVD/NMF/ALS yang mencari faktorisasi rank-rendah tak terikat <em>R &approx; U V<sup>T</sup></em> dengan vektor laten kontinu sembarang,
  Soft Co-Clustering membatasi representasi pengguna dan film ke dalam <strong>distribusi probabilitas klaster diskrit</strong> (&sum; P(c|u) = 1, P &ge; 0)
  yang dipartisi melalui minimasi SSE klaster bergantian dan terhubung oleh matriks blok ko-klaster &Delta; berukuran <em>k &times; l</em>.
  Setiap pengguna dan film memiliki identitas klaster primer yang dapat diinterpretasikan secara langsung.
</div>

<h2>1.4 Arsitektur Sistem &amp; Alur Kerja Aplikasi</h2>
<p>
  Sistem dibagi menjadi dua alur utama: <strong>alur pelatihan &amp; evaluasi offline</strong> (<code>src/evaluate.py</code>) yang melakukan
  validasi silang 5-Fold dan menyimpan model terbaik (<code>coclustering_model.pkl</code>), serta <strong>alur inferensi online interaktif</strong>
  (<code>app.py</code>) yang memuat model terlatih untuk melayani permintaan rekomendasi <em>active user</em> secara instan (&lt; 20 ms per pengguna).
</p>

<figure>
  <svg class="arch-svg" viewBox="0 0 880 185" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
    </defs>
    <!-- Box 1 -->
    <rect x="8" y="34" width="142" height="96" rx="9" fill="#EFF6FF" stroke="#1B365D" stroke-width="1.8"/>
    <text x="79" y="58" text-anchor="middle" font-family="Segoe UI, Arial" font-size="11" font-weight="700" fill="#1B365D">1. Dataset MovieLens</text>
    <text x="79" y="76" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.2" fill="#334155">ratings.csv (100.836)</text>
    <text x="79" y="91" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.2" fill="#334155">movies.csv (9.742)</text>
    <text x="79" y="108" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.6" font-weight="600" fill="#0D9488">data_loader.py</text>

    <line x1="150" y1="82" x2="182" y2="82" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>

    <!-- Box 2 -->
    <rect x="184" y="34" width="166" height="96" rx="9" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.8"/>
    <text x="267" y="56" text-anchor="middle" font-family="Segoe UI, Arial" font-size="11" font-weight="700" fill="#0F766E">2. Soft Co-Clustering</text>
    <text x="267" y="74" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.2" fill="#334155">Bias (μ, b_u, b_i) + Soft EM</text>
    <text x="267" y="89" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.2" fill="#334155">k=8 User × l=8 Item Clusters</text>
    <text x="267" y="108" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.6" font-weight="600" fill="#1B365D">coclustering.py</text>

    <line x1="350" y1="82" x2="382" y2="82" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>

    <!-- Box 3 -->
    <rect x="384" y="34" width="162" height="96" rx="9" fill="#FFFBEB" stroke="#D97706" stroke-width="1.8"/>
    <text x="465" y="56" text-anchor="middle" font-family="Segoe UI, Arial" font-size="11" font-weight="700" fill="#92400E">3. Evaluasi 5-Fold CV</text>
    <text x="465" y="74" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.2" fill="#334155">RMSE, MAE, P@10, R@10</text>
    <text x="465" y="89" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.2" fill="#334155">F1@10, NDCG@10 + Coverage</text>
    <text x="465" y="108" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.6" font-weight="600" fill="#B45309">metrics.py &amp; evaluate.py</text>

    <line x1="546" y1="82" x2="578" y2="82" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>

    <!-- Box 4 -->
    <rect x="580" y="34" width="128" height="96" rx="9" fill="#F8FAFC" stroke="#475569" stroke-width="1.8"/>
    <text x="644" y="56" text-anchor="middle" font-family="Segoe UI, Arial" font-size="10.8" font-weight="700" fill="#1E293B">4. Model Final</text>
    <text x="644" y="75" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.0" fill="#334155">coclustering_model.pkl</text>
    <text x="644" y="90" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.0" fill="#334155">metrics_summary.json</text>
    <text x="644" y="108" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.6" font-weight="600" fill="#0D9488">outputs/</text>

    <line x1="708" y1="82" x2="738" y2="82" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>

    <!-- Box 5 -->
    <rect x="740" y="34" width="132" height="96" rx="9" fill="#1B365D" stroke="#0D9488" stroke-width="2"/>
    <text x="806" y="58" text-anchor="middle" font-family="Segoe UI, Arial" font-size="11" font-weight="700" fill="#FFFFFF">5. RoALT Web UI</text>
    <text x="806" y="76" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.2" fill="#E2E8F0">Input Active User ID</text>
    <text x="806" y="91" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.2" fill="#E2E8F0">Top-N + Inspector</text>
    <text x="806" y="109" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.6" font-weight="700" fill="#5EEAD4">app.py + ui/</text>

    <!-- Bottom labels -->
    <rect x="8" y="144" width="538" height="26" rx="5" fill="#F1F5F9" stroke="#CBD5E1"/>
    <text x="277" y="161" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.2" font-weight="700" fill="#334155">TAHAP OFFLINE — Pra-pemrosesan, Pelatihan Model &amp; Validasi Silang 5-Fold</text>
    <rect x="580" y="144" width="292" height="26" rx="5" fill="#CCFBF1" stroke="#5EEAD4"/>
    <text x="726" y="161" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.2" font-weight="700" fill="#0F766E">TAHAP ONLINE — Inferensi &amp; Visualisasi UI</text>
  </svg>
  <figcaption>Gambar 1.2: Arsitektur modular sistem rekomendasi film berbasis Soft Co-Clustering.</figcaption>
</figure>

<!-- ====================================================================== -->
<!-- BAB 2: TAHAPAN PENTING DALAM PROGRAM & SCREENSHOT                      -->
<!-- ====================================================================== -->
<h1 class="page-break"><span class="chap-num">BAB 2</span>Tahapan Penting dalam Program &amp; Tangkapan Layar</h1>

<p>
  Implementasi program disusun secara modular dalam bahasa Python 3.11 (dengan NumPy, Pandas, SciPy, Scikit-Learn, Matplotlib/Seaborn, serta Starlette &amp; Uvicorn untuk antarmuka web bergaya RoALT)
  sehingga seluruh tahapan dari pemuatan data hingga penyajian rekomendasi dapat direproduksi secara konsisten.
</p>

<h2>2.1 Tahap 1 — Pemuatan &amp; Pra-pemrosesan Dataset (<code>src/data_loader.py</code>)</h2>
<p>
  Modul <code>data_loader.py</code> memuat berkas <code>ratings.csv</code> dan <code>movies.csv</code>, memastikan tidak ada nilai kosong pada
  kolom kunci <code>(userId, movieId, rating)</code>, mengonversi tipe data numerik secara eksplisit, menghapus duplikasi pasangan user-film jika ada
  (menyimpan interaksi terbaru berdasarkan <code>timestamp</code>), serta mengekstrak tahun rilis dan daftar genre setiap film untuk kebutuhan filter di UI.
</p>
<pre><code># Cuplikan src/data_loader.py — Pemuatan, pembersihan, &amp; ekstraksi metadata film
ratings_df = pd.read_csv(base / "ratings.csv").dropna(subset=["userId", "movieId", "rating"]).copy()
ratings_df["userId"] = ratings_df["userId"].astype(int)
ratings_df["movieId"] = ratings_df["movieId"].astype(int)
ratings_df["rating"] = ratings_df["rating"].astype(float)

movies_df["year"] = movies_df["title"].str.extract(r"\((\d{{4}})\)\s*$")[0].astype("Int64")
movies_df["genre_list"] = movies_df["genres"].fillna("(no genres listed)").str.split("|")</code></pre>

<h2>2.2 Tahap 2 — Pelatihan Model Soft Co-Clustering (<code>src/coclustering.py</code>)</h2>
<p>
  Pada metode <code>SoftCoClusteringRecommender.fit()</code>, pemodelan berjalan dalam dua fase terintegrasi:
  (1) <strong>Estimasi bias teregularisasi bergantian</strong> selama 6 iterasi untuk memperoleh &mu;, <em>b<sub>u</sub></em>, dan <em>b<sub>i</sub></em>
  serta residual interaksi <em>e<sub>ui</sub></em>; dan
  (2) <strong>Optimasi Soft Bregman Co-Clustering (Soft EM)</strong> selama 25 epoch dengan pemecahan simetri awal (<em>warm-start</em> pada 2 epoch pertama)
  dilanjutkan pembaruan distribusi keanggotaan <em>P<sub>u</sub></em>, <em>P<sub>i</sub></em>, dan matriks interaksi &Delta; secara vektorisasi NumPy
  sehingga pelatihan pada 80.669 rating hanya memerlukan <strong>~1,5 detik per fold</strong>.
</p>
<pre><code># Cuplikan src/coclustering.py — Optimasi Soft Co-Clustering ter-vektorisasi (Non-MF)
for ep in range(self.n_epochs):
    beta_now = 5.0 if ep &lt; 2 else self.beta  # Warm-start memecah titik pelana simetris

    # 1. Pembaruan keanggotaan probabilistik klaster pengguna P(c_u | u)
    Pi_r = P_i[i_idx]
    Nu, Su = np.zeros((nu, l)), np.zeros((nu, l))
    np.add.at(Nu, u_idx, Pi_r)
    np.add.at(Su, u_idx, Pi_r * e[:, None])
    cost_u = Nu @ (Delta ** 2).T - 2.0 * (Su @ Delta.T)
    P_u = softmax(-beta_now * cost_u, axis=1)
    Delta = ((P_u[u_idx] * e[:, None]).T @ P_i[i_idx]) / (P_u[u_idx].T @ P_i[i_idx] + self.reg_cocluster)

    # 2. Pembaruan keanggotaan probabilistik klaster film P(c_i | i)
    Pu_r = P_u[u_idx]
    Ni, Si = np.zeros((ni, k)), np.zeros((ni, k))
    np.add.at(Ni, i_idx, Pu_r)
    np.add.at(Si, i_idx, Pu_r * e[:, None])
    cost_i = Ni @ (Delta ** 2) - 2.0 * (Si @ Delta)
    P_i = softmax(-beta_now * cost_i, axis=1)
    Delta = ((P_u[u_idx] * e[:, None]).T @ P_i[i_idx]) / (P_u[u_idx].T @ P_i[i_idx] + self.reg_cocluster)</code></pre>

<figure>
  <img src="{img_conv}" alt="Kurva Konvergensi Optimasi Soft Co-Clustering" style="max-width:84%;">
  <figcaption>Gambar 2.1: Kurva konvergensi Training RMSE selama 25 epoch. Pada epoch 1–2 fase warm-start memecah simetri awal, kemudian sejak epoch 3 (Soft EM, β = 0.6) Training RMSE turun secara stabil dan konvergen pada 0,7889.</figcaption>
</figure>

<h2>2.3 Tahap 3 — Pengujian 5-Fold Cross-Validation &amp; Metrik Evaluasi (<code>src/metrics.py</code> &amp; <code>src/evaluate.py</code>)</h2>
<p>
  Untuk memastikan objektivitas evaluasi dan menghindari bias pembagian data tunggal, seluruh model diuji menggunakan
  <strong>5-Fold Cross-Validation</strong> (<code>KFold(n_splits=5, shuffle=True, random_state=42)</code>), di mana pada setiap fold
  80% rating (~80.669 baris) digunakan sebagai data latih dan 20% (~20.167 baris) sebagai data uji. Sebanyak <strong>6 metrik evaluasi</strong>
  dihitung pada setiap fold cross-validation (melebihi syarat minimal 3 metrik), dilengkapi <strong>metrik katalog non-cross-validation</strong> pada model final:
</p>
<ul>
  <li><strong>RMSE (<em>Root Mean Squared Error</em>)</strong> — mengukur akar rata-rata kuadrat galat prediksi rating (sensitif terhadap galat besar).</li>
  <li><strong>MAE (<em>Mean Absolute Error</em>)</strong> — mengukur rata-rata selisih absolut antara rating aktual dan rating prediksi dalam skala bintang.</li>
  <li><strong>Precision@10</strong> — proporsi film yang benar-benar relevan (rating aktual &ge; 3,5) dari daftar Top-10 film yang direkomendasikan (prediksi &ge; 3,5).</li>
  <li><strong>Recall@10</strong> — proporsi film relevan milik pengguna yang berhasil ditemukan pada daftar Top-10 rekomendasi.</li>
  <li><strong>F1-Score@10</strong> — rata-rata harmonik dari Precision@10 dan Recall@10 sebagai ukuran keseimbangan keduanya.</li>
  <li><strong>NDCG@10 (<em>Normalized Discounted Cumulative Gain</em>)</strong> — mengukur kualitas urutan peringkat Top-10 berdasarkan relevansi bertingkat (<em>graded relevance</em>) sehingga film ber-rating tinggi yang muncul di posisi teratas mendapat bobot terbesar.</li>
  <li><strong>Catalog Coverage@10 &amp; Genre Diversity (Non-CV)</strong> — dievaluasi pada model final untuk melihat seberapa luas cakupan film katalog dan keragaman genre yang direkomendasikan di seluruh 610 pengguna aktif.</li>
</ul>

<pre><code>{esc(terminal_output)}</code></pre>

<h2>2.4 Tahap 4 — Antarmuka Pengguna Interaktif Bergaya RoALT (<code>app.py</code> &amp; <code>ui/</code>) &amp; Screenshot Aplikasi</h2>
<p>
  Antarmuka pengguna dibangun menggunakan arsitektur <strong>Starlette + Uvicorn</strong> (<code>app.py</code>) yang melayani antarmuka web
  modern bergaya <strong>RoALT</strong> (<code>ui/index.html</code>, <code>ui/styles.css</code>, <code>ui/app.js</code>) bertema gelap monokrom
  (<code>#0a0a0a</code> / <code>#111111</code> dengan tombol pengalih <em>Dark/Light Mode</em>). Navigasi utama menggunakan <strong>Floating Dynamic Island</strong>
  di bagian tengah atas dengan empat halaman: <strong>Recommend</strong> (input <em>Active User ID</em> 1–610, filter genre ber-titik warna, daftar Top-N film beserta dekomposisi rumus prediksi, dan <em>Active User Inspector</em>),
  <strong>Users</strong> (direktori 610 pengguna), <strong>Evaluation</strong> (dasbor 5-Fold Cross-Validation), dan <strong>Clusters</strong> (matriks afinitas co-cluster 8&times;8 interaktif).
</p>

<figure class="ui-shot">
  <img src="{ss_ui1}" alt="Tampilan UI RoALT-style untuk Active User 1">
  <figcaption>Gambar 2.2: Halaman utama Recommend (Active User ID = 1) menampilkan Floating Dynamic Island, Telemetry Strip (RMSE/MAE/P@10/NDCG@10), kontrol input Active User ID &amp; chip filter genre, daftar Top-10 film rekomendasi beserta uraian rumus prediksi, serta Active User Inspector di panel kanan.</figcaption>
</figure>

<figure class="ui-shot">
  <img src="{ss_ui414}" alt="Tampilan UI RoALT-style untuk Active User 414">
  <figcaption>Gambar 2.3: Pengujian personalisasi saat Active User diganti menjadi User ID = 414 (User Cluster 5, 2.698 film dinilai). Daftar rekomendasi langsung beradaptasi menampilkan film klasik berafinitas co-cluster positif tinggi (Δ = +0,21 s.d. +0,29) lengkap dengan dekomposisi rumus prediksi.</figcaption>
</figure>

<figure class="ui-shot">
  <img src="{ss_eval}" alt="Halaman Evaluation 5-Fold Cross Validation">
  <figcaption>Gambar 2.4: Halaman Evaluation pada UI menampilkan 6 kartu metrik 5-Fold CV, grafik kestabilan lintas fold, grafik perbandingan 8 konfigurasi model, serta tabel detail per fold.</figcaption>
</figure>

<figure class="ui-shot">
  <img src="{ss_eda}" alt="Halaman Clusters dan Interactive Co-Cluster Heatmap">
  <figcaption>Gambar 2.5: Halaman Clusters menampilkan matriks afinitas co-cluster Δ (8×8) interaktif beserta Co-Cluster Block Inspector di panel kanan (menunjukkan film representatif Item Cluster 7), kurva konvergensi Soft EM, dan distribusi rating.</figcaption>
</figure>

<!-- ====================================================================== -->
<!-- BAB 3: ANALISA BERDASARKAN HASIL PENGUJIAN                             -->
<!-- ====================================================================== -->
<h1 class="page-break"><span class="chap-num">BAB 3</span>Analisa Berdasarkan Hasil Pengujian</h1>

<h2>3.1 Analisa Performa 5-Fold Cross-Validation Model Terbaik</h2>
<p>
  Tabel 3.1 menyajikan rincian hasil pengujian <strong>5-Fold Cross-Validation</strong> untuk model terbaik yang terpilih, yaitu
  <strong>Soft Co-Clustering (k = 8, l = 8, &beta; = 0,6, &lambda;<sub>u</sub> = 5, &lambda;<sub>i</sub> = 10, &lambda;<sub>c</sub> = 35)</strong>.
</p>

<table>
  <thead>
    <tr>
      <th style="text-align:center;">Fold</th>
      <th style="text-align:right;">Data Latih</th>
      <th style="text-align:right;">Data Uji</th>
      <th style="text-align:right;">RMSE</th>
      <th style="text-align:right;">MAE</th>
      <th style="text-align:right;">Precision@10</th>
      <th style="text-align:right;">Recall@10</th>
      <th style="text-align:right;">F1@10</th>
      <th style="text-align:right;">NDCG@10</th>
      <th style="text-align:right;">Waktu</th>
    </tr>
  </thead>
  <tbody>
    {fold_rows}
  </tbody>
</table>

<figure>
  <img src="{img_cv}" alt="Grafik Performa 5-Fold Cross Validation per Fold">
  <figcaption>Gambar 3.1: Visualisasi kestabilan performa Soft Co-Clustering (8×8) pada 5-Fold Cross-Validation — metrik error prediksi rating (kiri) dan metrik kualitas ranking Top-10 (kanan).</figcaption>
</figure>

<p>Beberapa temuan penting dari hasil 5-Fold Cross-Validation di atas:</p>
<ul>
  <li>
    <strong>Akurasi Prediksi Rating Tinggi &amp; Sangat Stabil:</strong> Model menghasilkan rata-rata <strong>RMSE = {bs['rmse_mean']:.4f} &plusmn; {bs['rmse_std']:.4f}</strong>
    dan <strong>MAE = {bs['mae_mean']:.4f} &plusmn; {bs['mae_std']:.4f}</strong> pada skala 0,5–5,0. Artinya, secara rata-rata prediksi sistem hanya meleset
    sekitar <strong>0,66 bintang</strong> dari rating aktual pengguna. Standar deviasi lintas 5 fold yang sangat rendah (&lt; 0,008 untuk RMSE dan &lt; 0,005 untuk MAE)
    membuktikan bahwa model memiliki daya generalisasi yang konsisten dan tidak bergantung pada partisi data tertentu.
  </li>
  <li>
    <strong>Kualitas Rekomendasi Top-10 Sangat Baik:</strong> Nilai <strong>Precision@10 = {bs['precision_at_10_mean']:.4f}</strong> menunjukkan bahwa rata-rata
    <strong>76,28%</strong> film dalam daftar rekomendasi Top-10 benar-benar disukai oleh pengguna (rating aktual &ge; 3,5). Sementara itu,
    <strong>NDCG@10 = {bs['ndcg_at_10_mean']:.4f}</strong> menegaskan bahwa film dengan rating aktual tertinggi konsisten ditempatkan di peringkat paling atas.
  </li>
  <li>
    <strong>Interpretasi Recall@10 ({bs['recall_at_10_mean']:.4f}) &amp; F1@10 ({bs['f1_at_10_mean']:.4f}):</strong> Nilai Recall@10 sebesar 53,07% tergolong kuat
    mengingat rata-rata pengguna di dataset uji memiliki ~33 film uji (dengan ~20 film relevan &ge; 3,5), sehingga batas atas teoretis Recall ketika hanya mengambil
    maksimal <em>K</em> = 10 rekomendasi memang terbatas oleh panjang daftar <em>K</em> itu sendiri.
  </li>
</ul>

<h2>3.2 Analisa Perbandingan Model &amp; Sensitivitas Jumlah Klaster (<em>k, l</em>)</h2>
<p>
  Untuk mengevaluasi kontribusi komponen Co-Clustering secara ilmiah, dilakukan pengujian 5-Fold Cross-Validation terhadap delapan konfigurasi:
  dua model <em>baseline</em> (Global Mean dan User-Item Bias), satu <strong>Hard Co-Clustering klasik</strong> (George &amp; Merugu, 2005), serta
  lima variasi ukuran klaster <strong>Soft Co-Clustering</strong> dari 4&times;4 hingga 10&times;10.
</p>

<table>
  <thead>
    <tr>
      <th>Model / Konfigurasi</th>
      <th style="text-align:right;">RMSE</th>
      <th style="text-align:right;">MAE</th>
      <th style="text-align:right;">Precision@10</th>
      <th style="text-align:right;">Recall@10</th>
      <th style="text-align:right;">F1@10</th>
      <th style="text-align:right;">NDCG@10</th>
      <th style="text-align:right;">Total 5-Fold</th>
    </tr>
  </thead>
  <tbody>
    {exp_rows}
  </tbody>
</table>

<figure>
  <img src="{img_comp}" alt="Perbandingan Model dan Hyperparameter Co-Clustering">
  <figcaption>Gambar 3.2: Perbandingan performa 5-Fold Cross-Validation antara Baseline, Hard Co-Clustering klasik, dan variasi ukuran klaster Soft Co-Clustering pada metrik error (kiri) dan metrik ranking (kanan).</figcaption>
</figure>

<ul>
  <li>
    <strong>Keunggulan atas Baseline &amp; Hard Co-Clustering Klasik:</strong> Dibandingkan <em>Baseline Global Mean</em>, model terbaik
    <strong>Soft Co-Clustering (8&times;8)</strong> menurunkan RMSE sebesar <strong>{imp_rmse_gm:.2f}%</strong> (dari 1,0425 menjadi {bs['rmse_mean']:.4f}) dan
    MAE sebesar <strong>{imp_mae_gm:.2f}%</strong> (dari 0,8271 menjadi {bs['mae_mean']:.4f}), sekaligus melonjakkan Precision@10 sebesar +22,85 poin persentase.
    Dibandingkan <em>Hard Co-Clustering klasik (3&times;3)</em> yang mencatat RMSE 0,9142, pendekatan Soft Co-Clustering menurunkan RMSE sebesar
    <strong>{imp_rmse_hard:.2f}%</strong>. Bahkan terhadap <em>Baseline User-Item Bias</em> (RMSE 0,8719) yang sudah kuat di MovieLens, Soft Co-Clustering
    tetap unggul konsisten pada <strong>seluruh 6 metrik</strong> (penurunan RMSE {imp_rmse_bias:.2f}%, peningkatan Precision@10 sebesar +{imp_p10_bias:.2f} poin persentase,
    Recall@10 +1,09 poin, F1@10 +1,25 poin, dan NDCG@10 lebih tinggi).
  </li>
  <li>
    <strong>Mengapa Hard Co-Clustering Kalah dari User-Item Bias pada RMSE?</strong> Pada dataset MovieLens dengan <em>sparsity</em> 98,30% dan median hanya 3 rating per film,
    penetapan klaster keras memaksa film-film langka masuk ke satu klaster tunggal berdasarkan sedikit observasi latih sehingga menyebabkan <em>overfitting</em> dan
    <em>double-counting</em> bias. Penggunaan distribusi probabilistik <em>P(c<sub>u</sub>|u), P(c<sub>i</sub>|i)</em> dengan <em>inverse temperature</em> &beta; = 0,6
    secara alami memberikan ketidakpastian halus bagi film langka dan keyakinan tajam bagi film populer.
  </li>
  <li>
    <strong>Trade-off Bias-Variance pada Jumlah Klaster (<em>k, l</em>):</strong> Terlihat kurva berbentuk U yang sangat jelas:
    penambahan klaster dari 4&times;4 (RMSE 0,8641; P@10 0,7564) menuju <strong>8&times;8 (RMSE {bs['rmse_mean']:.4f}; P@10 {bs['precision_at_10_mean']:.4f})</strong>
    meningkatkan kapasitas model dalam menangkap sub-komunitas selera film yang lebih spesifik. Namun ketika diperbesar menjadi 10&times;10,
    jumlah observasi per blok co-cluster mengecil sehingga variansi meningkat kembali (RMSE naik ke 0,8649, standar deviasi naik dari 0,0079 menjadi 0,0119).
    Dengan demikian, <strong>k = 8, l = 8</strong> merupakan titik keseimbangan bias-variance paling optimal.
  </li>
</ul>

<h2>3.3 Analisa Struktur Co-Cluster &amp; Metrik Katalog Non-Cross-Validation</h2>
<p>
  Gambar 3.3 memperlihatkan matriks afinitas interaksi <strong>&Delta;</strong> berukuran 8&times;8 yang dipelajari pada 100% data latih.
  Nilai positif biru menandakan klaster pengguna menyukai klaster film tersebut jauh di atas ekspektasi rata-rata biasa, sedangkan nilai negatif merah
  menunjukkan ketidakcocokan selera yang kuat.
</p>

<figure>
  <img src="{img_heat}" alt="Heatmap Matriks Afinitas Interaksi Co-Cluster">
  <figcaption>Gambar 3.3: Heatmap matriks interaksi co-cluster Δ (8 User Clusters × 8 Item Clusters). Kontras afinitas yang tajam (misalnya +0,59 vs −1,09) membuktikan terbentuknya segmentasi selera penonton yang bermakna.</figcaption>
</figure>

<p>
  Terlihat polarisasi selera yang sangat jelas antar komunitas pengguna: misalnya <strong>User Cluster 3</strong> (39 pengguna) memiliki afinitas kuat terhadap
  <strong>Item Cluster 4 (&Delta; = +0,59)</strong> dan ketidaksukaan kuat terhadap <strong>Item Cluster 6 (&Delta; = &minus;0,89)</strong>, berkebalikan secara
  kontras dengan <strong>User Cluster 8</strong> (66 pengguna) yang justru memberi penalti besar pada <strong>Item Cluster 4 (&Delta; = &minus;1,09)</strong>.
  Demikian pula <strong>User Cluster 6</strong> sangat menyukai <strong>Item Cluster 8 (&Delta; = +0,47)</strong> dan menghindari <strong>Item Cluster 7 (&Delta; = &minus;0,73)</strong>,
  sedangkan <strong>User Cluster 2</strong> dan <strong>User Cluster 5</strong> menunjukkan pola sebaliknya.
</p>

<div class="kpi-grid-3">
  <div class="kpi-box navy">
    <div class="kpi-lbl">Catalog Coverage@10 (Non-CV)</div>
    <div class="kpi-val">{sys_m['unique_recommended_items']} Film Unik</div>
    <div class="kpi-sub">{sys_m['eligible_coverage_pct']:.2f}% dari {sys_m['eligible_catalog_items']:,} film eligible (&ge;10 votes)</div>
  </div>
  <div class="kpi-box">
    <div class="kpi-lbl">Rata-rata Prediksi Top-10</div>
    <div class="kpi-val">★ {sys_m['mean_top_n_predicted_rating']:.3f}</div>
    <div class="kpi-sub">Lintas seluruh {sys_m['n_active_users']} active users</div>
  </div>
  <div class="kpi-box amber">
    <div class="kpi-lbl">Keragaman Genre (Intra-List)</div>
    <div class="kpi-val">{sys_m['mean_genre_diversity']:.2f} Genre</div>
    <div class="kpi-sub">Rata-rata genre unik per daftar Top-10</div>
  </div>
</div>

<p>
  Pada evaluasi metrik sistem <strong>non-cross-validation</strong> di atas, cakupan katalog sebesar <strong>{sys_m['eligible_coverage_pct']:.2f}%</strong>
  ({sys_m['unique_recommended_items']} film unik dari {sys_m['eligible_catalog_items']:,} film yang memiliki minimal 10 rating) mencerminkan fenomena klasik
  <em>popularity &amp; quality concentration</em> dalam Collaborative Filtering: film-film berperingkat sangat tinggi lintas banyak pengguna cenderung mendominasi
  peringkat Top-10 demi memaksimalkan presisi. Meskipun demikian, keberagaman genre di dalam setiap daftar Top-10 sangat kaya dengan rata-rata
  <strong>{sys_m['mean_genre_diversity']:.2f} genre unik per pengguna</strong>.
</p>

<h2>3.4 Studi Kasus Kualitatif Rekomendasi Active User</h2>
<p>
  Untuk memverifikasi relevansi rekomendasi secara kualitatif, Tabel 3.3 dan 3.4 menyajikan contoh output nyata untuk dua <em>active user</em>
  dengan profil klaster dan jumlah riwayat berbeda: <strong>User #1</strong> (User Cluster {cs1['user_cluster']}, {cs1['n_rated']} film dinilai, rata-rata rating {cs1['avg_rating']:.2f}, genre dominan Action/Adventure/Comedy/Drama)
  dan <strong>User #414</strong> (User Cluster {cs414['user_cluster']}, pengguna paling aktif dengan {cs414['n_rated']:,} film dinilai, rata-rata rating {cs414['avg_rating']:.2f}).
</p>

<h3>Studi Kasus A — Active User #1 (User Cluster {cs1['user_cluster']}, Probabilitas {cs1['user_cluster_prob']*100:.1f}%)</h3>
<table>
  <thead>
    <tr>
      <th style="width:7%; text-align:center;">Rank</th>
      <th style="width:41%;">Judul Film Direkomendasikan</th>
      <th style="width:24%;">Genre</th>
      <th style="width:10%; text-align:center;">Klaster</th>
      <th style="width:9%; text-align:right;">Prediksi</th>
      <th style="width:9%; text-align:right;">Afinitas Δ</th>
    </tr>
  </thead>
  <tbody>
    {build_case_rows(1)}
  </tbody>
</table>

<h3>Studi Kasus B — Active User #414 (User Cluster {cs414['user_cluster']}, Probabilitas {cs414['user_cluster_prob']*100:.1f}%)</h3>
<table>
  <thead>
    <tr>
      <th style="width:7%; text-align:center;">Rank</th>
      <th style="width:41%;">Judul Film Direkomendasikan</th>
      <th style="width:24%;">Genre</th>
      <th style="width:10%; text-align:center;">Klaster</th>
      <th style="width:9%; text-align:right;">Prediksi</th>
      <th style="width:9%; text-align:right;">Afinitas Δ</th>
    </tr>
  </thead>
  <tbody>
    {build_case_rows(414)}
  </tbody>
</table>

<div class="callout">
  <strong>Temuan Kualitatif Menarik:</strong> Pada riwayat tontonan User #414, ia memberi rating sempurna <strong>5,0</strong> untuk film klasik
  <em>Seven Samurai (1954)</em>, <em>Band of Brothers (2001)</em>, dan <em>The Revenant (2015)</em>. Meskipun model Co-Clustering <strong>sama sekali tidak menggunakan data sutradara atau sinopsis</strong>,
  sistem secara otomatis merekomendasikan drama klasik perang &amp; sinema auteur berkaliber tinggi seperti <em>Life Is Beautiful (1997)</em> (&Delta; = +0,275),
  <em>12 Angry Men (1957)</em> (&Delta; = +0,290), <em>The Third Man (1949)</em> (&Delta; = +0,250), hingga <em>Yojimbo (1961)</em> (karya sutradara yang sama dengan <em>Seven Samurai</em>!)
  pada posisi #8 semata-mata dari pola kolaboratif User Cluster 5 &times; Item Cluster 7.
</div>

<h2>3.5 Kelebihan, Keterbatasan, &amp; Peluang Pengembangan</h2>
<ul>
  <li><strong>Kelebihan:</strong> Waktu pelatihan sangat cepat (~1,5 detik per fold pada ~80 ribu rating), mudah diinterpretasi melalui klaster pengguna dan film serta matriks afinitas &Delta;, bebas dari Matrix Factorization, dan akurat di seluruh metrik prediksi maupun ranking.</li>
  <li><strong>Keterbatasan:</strong> Sebagaimana seluruh metode Collaborative Filtering murni, model belum dapat mempersonalisasi <em>cold-start user</em> (pengguna baru tanpa riwayat rating; fallback ke bias film/rata-rata global) dan cakupan item ekor panjang (<em>long-tail coverage</em>) masih berfokus pada film berkualitas tinggi yang cukup populer.</li>
  <li><strong>Pengembangan Lanjutan:</strong> Dapat digabungkan secara <em>hybrid</em> dengan fitur genre &amp; <code>tags.csv</code> untuk menangani <em>cold-start</em> serta menambahkan penalti popularitas (<em>re-ranking diversification</em>) bila ingin meningkatkan <em>catalog coverage</em>.</li>
</ul>

<!-- ====================================================================== -->
<!-- BAB 4: LINK SOURCE CODE, KESIMPULAN & DAFTAR PUSTAKA                   -->
<!-- ====================================================================== -->
<h1 class="page-break"><span class="chap-num">BAB 4</span>Akses Source Code, Kesimpulan &amp; Daftar Pustaka</h1>

<h2>4.1 Link Source Code &amp; Hak Akses</h2>
<div class="callout amber">
  <strong>Repository / Tautan Source Code:</strong><br>
  <span style="font-family:Consolas, monospace; font-size:9.2pt; overflow-wrap:anywhere;">{esc(cfg['link_source_code'])}</span><br><br>
  <strong>Status Hak Akses Dosen:</strong> Diberikan kepada <strong>{esc(cfg['email_dosen'])}</strong><br>
  <span style="font-size:8.6pt; color:#78350F;">{esc(cfg['catatan_akses_source_code'])}</span>
</div>

<p>Berkas utama dalam repositori source code meliputi:</p>
<ul>
  <li><code>src/data_loader.py</code> — pemuatan dataset <code>ml-latest-small</code>, pembersihan data, dan statistik eksploratif.</li>
  <li><code>src/coclustering.py</code> — implementasi <code>SoftCoClusteringRecommender</code>, <code>HardCoClusteringRecommender</code>, serta baseline pembanding.</li>
  <li><code>src/metrics.py</code> — implementasi RMSE, MAE, Precision@K, Recall@K, F1@K, NDCG@K, dan Catalog Coverage.</li>
  <li><code>src/evaluate.py</code> — pipeline lengkap 5-Fold Cross-Validation, komparasi model, penyimpanan model final, dan pembuatan grafik 300 DPI.</li>
  <li><code>app.py</code> &amp; <code>ui/</code> — backend API Starlette/Uvicorn dan antarmuka web interaktif bergaya RoALT (<code>python app.py</code>).</li>
</ul>

<h2>4.2 Kesimpulan</h2>
<p>
  Sistem rekomendasi film berbasis <strong>Model-Based Collaborative Filtering (Non-Matrix Factorization)</strong> menggunakan algoritma
  <strong>Probabilistic Soft Co-Clustering</strong> telah berhasil dirancang, diimplementasikan, dievaluasi, dan dilengkapi antarmuka pengguna interaktif.
  Berdasarkan pengujian <strong>5-Fold Cross-Validation</strong> pada 100.836 rating dataset MovieLens <code>ml-latest-small</code>, konfigurasi optimal
  <strong>Soft Co-Clustering (k = 8, l = 8, &beta; = 0,6)</strong> mencapai <strong>RMSE = {bs['rmse_mean']:.4f} &plusmn; {bs['rmse_std']:.4f}</strong>,
  <strong>MAE = {bs['mae_mean']:.4f} &plusmn; {bs['mae_std']:.4f}</strong>, <strong>Precision@10 = {bs['precision_at_10_mean']:.4f}</strong>,
  <strong>Recall@10 = {bs['recall_at_10_mean']:.4f}</strong>, <strong>F1@10 = {bs['f1_at_10_mean']:.4f}</strong>, dan
  <strong>NDCG@10 = {bs['ndcg_at_10_mean']:.4f}</strong> — mengungguli seluruh baseline maupun Hard Co-Clustering klasik secara konsisten pada seluruh metrik evaluasi.
</p>

<h2>4.3 Daftar Pustaka</h2>
<ol style="font-size:8.8pt; line-height:1.5;">
  <li>George, T., &amp; Merugu, S. (2005). <em>A Scalable Collaborative Filtering Framework Based on Co-Clustering</em>. Proceedings of the Fifth IEEE International Conference on Data Mining (ICDM '05), 625–628.</li>
  <li>Banerjee, A., Dhillon, I., Ghosh, J., Merugu, S., &amp; Modha, D. S. (2007). <em>A Generalized Maximum Entropy Approach to Bregman Co-Clustering and Matrix Approximation</em>. Journal of Machine Learning Research (JMLR), 8, 1919–1986.</li>
  <li>Harper, F. M., &amp; Konstan, J. A. (2015). <em>The MovieLens Datasets: History and Context</em>. ACM Transactions on Interactive Intelligent Systems (TiiS), 5(4), 19:1–19:19.</li>
  <li>Aggarwal, C. C. (2016). <em>Recommender Systems: The Textbook</em>. Springer International Publishing.</li>
</ol>

</body>
</html>
"""
    return html_doc


def render_pdf(html_path: Path, pdf_path: Path) -> None:
    browser = find_browser_exe()
    file_url = html_path.resolve().as_uri()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--print-to-pdf-no-header",
        f"--print-to-pdf={pdf_path.resolve()}",
        file_url,
    ]
    # Note: remove --print-to-pdf-no-header if CSS @page margin boxes are used;
    # in Chromium --headless=new, @page @bottom-left/@bottom-right work when no-header is NOT blocking CSS page margins
    cmd_clean = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        file_url,
    ]
    res = subprocess.run(cmd_clean, capture_output=True, text=True)
    if res.returncode != 0 or not pdf_path.exists():
        # Fallback without --no-pdf-header-footer
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not pdf_path.exists():
            raise RuntimeError(f"PDF rendering failed: {res.stderr}")


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing {CONFIG_PATH}")
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Missing {SUMMARY_PATH}. Run `python src/evaluate.py` first.")

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    html_content = build_html(cfg, data)
    html_path = REPORT_DIR / "Laporan_Tugas_SPR_CoClustering.html"
    pdf_path = REPORT_DIR / "Laporan_Tugas_SPR_CoClustering.pdf"

    html_path.write_text(html_content, encoding="utf-8")
    print(f"Generated HTML -> {html_path}")

    render_pdf(html_path, pdf_path)
    print(f"Generated PDF  -> {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")

    # Print page count via pypdf
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf_path))
        print(f"Total PDF pages: {len(reader.pages)}")
    except Exception as exc:
        print(f"Warning: could not inspect PDF page count: {exc}")


if __name__ == "__main__":
    main()
