"""Full 5-Fold Cross-Validation Evaluation, Experimentation & Chart Generation Pipeline.

Evaluates:
- Baseline 1: Global Mean
- Baseline 2: User-Item Bias
- Classic Hard Co-Clustering (George & Merugu, 2005)
- Probabilistic Soft Co-Clustering (Banerjee et al., 2007) across cluster sizes
  (4x4, 5x5, 6x6, 8x8, 10x10)

Computes 6 Cross-Validation metrics (RMSE, MAE, Precision@10, Recall@10, F1@10, NDCG@10)
plus Non-CV System-Wide metrics (Catalog Coverage@10, Genre Diversity), trains & saves the
best final model, and exports 300-DPI charts + metrics_summary.json.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import KFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.coclustering import (
    BaselineBiasRecommender,
    GlobalMeanRecommender,
    HardCoClusteringRecommender,
    SoftCoClusteringRecommender,
)
from src.data_loader import compute_dataset_stats, get_user_history, load_movielens_data
from src.metrics import compute_catalog_coverage, compute_ranking_metrics, mae, rmse

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
MODELS_DIR = OUTPUTS_DIR / "models"

NAVY = "#1B365D"
TEAL = "#0D9488"
CORAL = "#E76F51"
AMBER = "#D97706"
SLATE = "#64748B"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    }
)


def evaluate_model_cv(
    model_factory,
    ratings_df: pd.DataFrame,
    n_splits: int = 5,
    k: int = 10,
    threshold: float = 3.5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run K-Fold Cross-Validation and return per-fold and aggregated metrics."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_results: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(ratings_df), start=1):
        train_df = ratings_df.iloc[train_idx]
        test_df = ratings_df.iloc[test_idx]

        fold_start = time.perf_counter()
        model = model_factory(fold_idx)
        model.fit(train_df)
        y_pred = model.predict_df(test_df)
        y_true = test_df["rating"].to_numpy(dtype=np.float64)

        fold_rmse = rmse(y_true, y_pred)
        fold_mae = mae(y_true, y_pred)
        rank_m = compute_ranking_metrics(test_df, y_pred, k=k, threshold=threshold)
        fold_time = time.perf_counter() - fold_start

        fold_results.append(
            {
                "fold": fold_idx,
                "train_size": int(len(train_df)),
                "test_size": int(len(test_df)),
                "rmse": fold_rmse,
                "mae": fold_mae,
                f"precision_at_{k}": rank_m[f"precision_at_{k}"],
                f"recall_at_{k}": rank_m[f"recall_at_{k}"],
                f"f1_at_{k}": rank_m[f"f1_at_{k}"],
                f"ndcg_at_{k}": rank_m[f"ndcg_at_{k}"],
                "fit_eval_seconds": round(fold_time, 3),
            }
        )

    total_time = time.perf_counter() - t0
    metric_keys = [
        "rmse",
        "mae",
        f"precision_at_{k}",
        f"recall_at_{k}",
        f"f1_at_{k}",
        f"ndcg_at_{k}",
    ]
    summary = {}
    for mk in metric_keys:
        vals = [fr[mk] for fr in fold_results]
        summary[f"{mk}_mean"] = float(np.mean(vals))
        summary[f"{mk}_std"] = float(np.std(vals, ddof=1))

    return {
        "n_splits": n_splits,
        "k": k,
        "threshold": threshold,
        "total_seconds": round(total_time, 3),
        "folds": fold_results,
        "summary": summary,
    }


def plot_eda_charts(stats: dict[str, Any]) -> None:
    """Generate 2-panel EDA figure: Rating distribution & Top 12 Genres."""
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)

    # Panel A: Rating distribution
    ax = axes[0]
    r_keys = [float(k) for k in stats["rating_distribution"].keys()]
    r_vals = list(stats["rating_distribution"].values())
    colors = [CORAL if k < 3.5 else TEAL for k in r_keys]
    bars = ax.bar(
        [f"{k:.1f}" for k in r_keys],
        r_vals,
        color=colors,
        edgecolor="white",
        linewidth=0.8,
        width=0.72,
    )
    ax.set_title("Distribusi Rating Pengguna (MovieLens ml-latest-small)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax.set_xlabel("Nilai Rating (Skala 0.5 – 5.0)", fontsize=10, color="#1E293B")
    ax.set_ylabel("Jumlah Rating", fontsize=10, color="#1E293B")
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, r_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 450,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#334155",
            fontweight="bold",
        )
    ax.set_ylim(0, max(r_vals) * 1.16)
    ax.legend(
        handles=[
            Patch(facecolor=TEAL, label="Relevan (≥ 3.5)"),
            Patch(facecolor=CORAL, label="Kurang Relevan (< 3.5)"),
        ],
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.5,
        loc="upper left",
    )

    # Panel B: Top 12 Genres
    ax2 = axes[1]
    top_genres = list(stats["top_genres"].items())[:12][::-1]
    g_names = [g[0] for g in top_genres]
    g_counts = [g[1] for g in top_genres]
    y_pos = np.arange(len(g_names))
    palette = sns.color_palette("crest", n_colors=len(g_names))
    bars2 = ax2.barh(y_pos, g_counts, color=palette, edgecolor="white", height=0.72)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(g_names, fontsize=9)
    ax2.set_title("12 Genre Film Terbanyak dalam Katalog", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax2.set_xlabel("Jumlah Film", fontsize=10, color="#1E293B")
    ax2.grid(axis="x", alpha=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, val in zip(bars2, g_counts):
        ax2.text(
            val + 55,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,}",
            va="center",
            ha="left",
            fontsize=8,
            color="#334155",
            fontweight="bold",
        )
    ax2.set_xlim(0, max(g_counts) * 1.16)

    plt.tight_layout(pad=1.8)
    plt.savefig(CHARTS_DIR / "01_eda_dataset.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cv_folds_performance(best_cv: dict[str, Any], best_name: str) -> None:
    """Plot per-fold 5-Fold CV results for Error Metrics & Ranking Metrics."""
    folds = best_cv["folds"]
    fold_labels = [f"Fold {f['fold']}" for f in folds]
    x = np.arange(len(folds))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)

    # Panel A: RMSE & MAE per fold
    ax = axes[0]
    w = 0.34
    rmse_vals = [f["rmse"] for f in folds]
    mae_vals = [f["mae"] for f in folds]
    b1 = ax.bar(x - w / 2, rmse_vals, width=w, label=f"RMSE (μ={best_cv['summary']['rmse_mean']:.4f})", color=NAVY, edgecolor="white")
    b2 = ax.bar(x + w / 2, mae_vals, width=w, label=f"MAE (μ={best_cv['summary']['mae_mean']:.4f})", color=TEAL, edgecolor="white")

    ax.axhline(best_cv["summary"]["rmse_mean"], color=NAVY, linestyle="--", linewidth=1.1, alpha=0.65)
    ax.axhline(best_cv["summary"]["mae_mean"], color=TEAL, linestyle="--", linewidth=1.1, alpha=0.65)

    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + 0.015,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#1E293B",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(fold_labels, fontsize=9.5)
    ax.set_ylim(0, max(rmse_vals) * 1.25)
    ax.set_ylabel("Nilai Error (Lebih Rendah = Lebih Baik)", fontsize=9.5, color="#1E293B")
    ax.set_title(f"Metrik Prediksi Rating 5-Fold CV\n({best_name})", fontsize=10.8, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="y", alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5, loc="upper right")

    # Panel B: Ranking Metrics per fold
    ax2 = axes[1]
    p_vals = [f["precision_at_10"] for f in folds]
    r_vals = [f["recall_at_10"] for f in folds]
    f1_vals = [f["f1_at_10"] for f in folds]
    ndcg_vals = [f["ndcg_at_10"] for f in folds]

    ax2.plot(fold_labels, ndcg_vals, marker="o", linewidth=2.2, markersize=6.5, color=NAVY, label=f"NDCG@10 (μ={np.mean(ndcg_vals):.4f})")
    ax2.plot(fold_labels, p_vals, marker="s", linewidth=2.2, markersize=6.5, color=TEAL, label=f"Precision@10 (μ={np.mean(p_vals):.4f})")
    ax2.plot(fold_labels, f1_vals, marker="^", linewidth=2.2, markersize=6.5, color=AMBER, label=f"F1-Score@10 (μ={np.mean(f1_vals):.4f})")
    ax2.plot(fold_labels, r_vals, marker="D", linewidth=2.2, markersize=6.0, color=CORAL, label=f"Recall@10 (μ={np.mean(r_vals):.4f})")

    for idx_f in range(len(folds)):
        ax2.annotate(f"{ndcg_vals[idx_f]:.3f}", (fold_labels[idx_f], ndcg_vals[idx_f]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.6, color=NAVY, fontweight="bold")
        ax2.annotate(f"{p_vals[idx_f]:.3f}", (fold_labels[idx_f], p_vals[idx_f]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7.6, color=TEAL, fontweight="bold")
        ax2.annotate(f"{f1_vals[idx_f]:.3f}", (fold_labels[idx_f], f1_vals[idx_f]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color=AMBER, fontweight="bold")
        ax2.annotate(f"{r_vals[idx_f]:.3f}", (fold_labels[idx_f], r_vals[idx_f]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7.6, color=CORAL, fontweight="bold")

    ax2.set_ylim(0.47, 0.88)
    ax2.set_ylabel("Skor Metrik Ranking (0 – 1, Lebih Tinggi = Lebih Baik)", fontsize=9.5, color="#1E293B")
    ax2.set_title("Metrik Ranking Top-10 5-Fold CV (Threshold ≥ 3.5)", fontsize=10.8, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(True, alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.2,
        loc="center",
        bbox_to_anchor=(0.5, 0.47),
        ncol=2,
    )

    plt.tight_layout(pad=1.8)
    plt.savefig(CHARTS_DIR / "02_cv_folds_performance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(experiments: list[dict[str, Any]], best_label: str) -> None:
    """Compare Baselines, Hard Co-Clustering, and Soft Co-Clustering configurations."""
    from matplotlib.patches import Patch

    labels = [e["short_label"] for e in experiments]
    rmses = [e["cv"]["summary"]["rmse_mean"] for e in experiments]
    maes = [e["cv"]["summary"]["mae_mean"] for e in experiments]
    ndcgs = [e["cv"]["summary"]["ndcg_at_10_mean"] for e in experiments]
    precs = [e["cv"]["summary"]["precision_at_10_mean"] for e in experiments]

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=300)
    y_pos = np.arange(len(labels))
    h = 0.37

    # Panel A: RMSE & MAE
    ax = axes[0]
    bar_colors_rmse = [
        CORAL if e["type"] == "baseline" else (AMBER if e["type"] == "hard_coclustering" else (TEAL if e["label"] == best_label else NAVY))
        for e in experiments
    ]
    bars_r = ax.barh(y_pos - h / 2, rmses, height=h, color=bar_colors_rmse, edgecolor="white")
    bars_m = ax.barh(y_pos + h / 2, maes, height=h, color="#94A3B8", edgecolor="white", alpha=0.85)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Nilai Error (Lebih Rendah = Lebih Baik)", fontsize=9.5, color="#1E293B")
    ax.set_title("Perbandingan Error (RMSE & MAE) — 5-Fold CV", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="x", alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, val in zip(bars_r, rmses):
        ax.text(val + 0.008, b.get_y() + b.get_height() / 2, f"{val:.4f}", va="center", fontsize=7.6, fontweight="bold", color="#1E293B")
    for b, val in zip(bars_m, maes):
        ax.text(val + 0.008, b.get_y() + b.get_height() / 2, f"{val:.4f}", va="center", fontsize=7.4, color="#475569")
    ax.set_xlim(0.55, max(rmses) * 1.13)
    ax.legend(
        handles=[
            Patch(facecolor=TEAL, label="RMSE — Model Terbaik"),
            Patch(facecolor=NAVY, label="RMSE — Soft Co-Clustering"),
            Patch(facecolor=AMBER, label="RMSE — Hard Co-Clustering"),
            Patch(facecolor=CORAL, label="RMSE — Baseline"),
            Patch(facecolor="#94A3B8", label="MAE (Semua Model)"),
        ],
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=7.8,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.14),
        ncol=2,
    )

    # Panel B: NDCG@10 & Precision@10
    ax2 = axes[1]
    bars_n = ax2.barh(y_pos - h / 2, ndcgs, height=h, color=NAVY, edgecolor="white", label="NDCG@10")
    bars_p = ax2.barh(y_pos + h / 2, precs, height=h, color=TEAL, edgecolor="white", label="Precision@10")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(labels))
    ax2.invert_yaxis()
    ax2.set_xlabel("Skor Metrik Ranking (Lebih Tinggi = Lebih Baik)", fontsize=9.5, color="#1E293B")
    ax2.set_title("Perbandingan Kualitas Ranking (NDCG@10 & Precision@10)", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="x", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for b, val in zip(bars_n, ndcgs):
        ax2.text(val + 0.004, b.get_y() + b.get_height() / 2, f"{val:.4f}", va="center", fontsize=7.6, fontweight="bold", color=NAVY)
    for b, val in zip(bars_p, precs):
        ax2.text(val + 0.004, b.get_y() + b.get_height() / 2, f"{val:.4f}", va="center", fontsize=7.6, fontweight="bold", color=TEAL)
    ax2.set_xlim(0.50, max(max(ndcgs), max(precs)) * 1.11)
    ax2.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.5,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.14),
        ncol=2,
    )

    plt.tight_layout(pad=1.6)
    plt.savefig(CHARTS_DIR / "03_model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_convergence_and_heatmap(model: SoftCoClusteringRecommender) -> None:
    """Plot (a) Training RMSE Convergence Curve & (b) Co-Cluster Interaction Matrix Heatmap."""
    # Chart 04: Convergence Curve
    hist = model.training_rmse_history_
    epochs = list(range(len(hist)))

    fig, ax = plt.subplots(figsize=(8.0, 4.3), dpi=300)
    ax.axvline(2.5, color=AMBER, linestyle=":", linewidth=1.4, alpha=0.9)
    ax.text(
        2.75,
        min(hist) + (max(hist) - min(hist)) * 0.05,
        "Transisi Warm-Start\n→ Soft EM (β = 0.6)",
        fontsize=8.0,
        color=AMBER,
        fontweight="bold",
        va="bottom",
    )
    ax.plot(epochs, hist, marker="o", linewidth=2.3, markersize=5.2, color=NAVY, markerfacecolor=TEAL, markeredgecolor=NAVY)
    ax.fill_between(epochs, hist, min(hist) * 0.992, color=TEAL, alpha=0.09)
    ax.annotate(
        f"Baseline Bias (Epoch 0)\nRMSE = {hist[0]:.4f}",
        xy=(0, hist[0]),
        xytext=(3.2, hist[0] - (hist[0] - hist[-1]) * 0.08),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2),
        fontsize=8.5,
        fontweight="bold",
        color=CORAL,
    )
    ax.annotate(
        f"Konvergen (Epoch {epochs[-1]})\nRMSE = {hist[-1]:.4f}",
        xy=(epochs[-1], hist[-1]),
        xytext=(max(2, epochs[-1] - 9), hist[-1] + (hist[0] - hist[-1]) * 0.36),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
        fontsize=8.5,
        fontweight="bold",
        color=TEAL,
    )
    ax.set_title(
        f"Kurva Konvergensi Optimasi Soft Co-Clustering (k={model.n_cltr_u}, l={model.n_cltr_i}, β={model.beta})",
        fontsize=11.3,
        fontweight="bold",
        color=NAVY,
        pad=10,
    )
    ax.set_xlabel("Iterasi / Epoch", fontsize=10, color="#1E293B")
    ax.set_ylabel("Training RMSE", fontsize=10, color="#1E293B")
    ax.set_xticks(epochs if len(epochs) <= 16 else epochs[::2])
    ax.grid(True, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "04_convergence_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Chart 05: Co-Cluster Interaction Matrix Heatmap (Delta[c_u, c_i])
    summary = model.get_cluster_summary()
    delta = np.array(summary["cocluster_delta"])
    u_sizes = summary["user_cluster_sizes"]
    i_sizes = summary["item_cluster_sizes"]

    row_labels = [f"User Cl. {c+1} (n={u_sizes[c]})" for c in range(model.n_cltr_u)]
    col_labels = [f"Item Cl. {c+1}\n(n={i_sizes[c]})" for c in range(model.n_cltr_i)]

    vmax = float(max(abs(delta.min()), abs(delta.max()), 0.25))
    fig, ax = plt.subplots(figsize=(9.8, 5.4), dpi=300)
    sns.heatmap(
        delta,
        annot=True,
        fmt="+.2f",
        cmap="RdBu",
        center=0.0,
        vmin=-vmax,
        vmax=vmax,
        xticklabels=col_labels,
        yticklabels=row_labels,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Afinitas Interaksi Co-Cluster (Δ)"},
        ax=ax,
        annot_kws={"size": 8.8, "weight": "bold"},
    )
    ax.set_title(
        f"Heatmap Matriks Interaksi Co-Cluster Δ ({model.n_cltr_u} User Clusters × {model.n_cltr_i} Item Clusters)",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
        pad=12,
    )
    ax.set_xlabel("Klaster Item / Film (Ukuran Klaster Primer)", fontsize=9.8, color="#1E293B", labelpad=8)
    ax.set_ylabel("Klaster Pengguna (Ukuran Klaster Primer)", fontsize=9.8, color="#1E293B", labelpad=8)
    plt.yticks(rotation=0, fontsize=8.5)
    plt.xticks(rotation=0, fontsize=8.3)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "05_cocluster_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 84)
    print("  MODEL-BASED COLLABORATIVE FILTERING: CO-CLUSTERING EVALUATION PIPELINE")
    print("  Dataset: MovieLens ml-latest-small | 5-Fold Cross-Validation")
    print("=" * 84)

    ratings_df, movies_df, tags_df, _ = load_movielens_data()
    stats = compute_dataset_stats(ratings_df, movies_df, tags_df)

    print(f"\n[1/5] Dataset Loaded:")
    print(f"      - Total Ratings   : {stats['n_ratings']:,}")
    print(f"      - Unique Users    : {stats['n_users']:,} (min {stats['user_ratings_min']}, max {stats['user_ratings_max']} ratings/user)")
    print(f"      - Movies Catalog  : {stats['n_movies_catalog']:,} ({stats['n_movies_rated']:,} rated)")
    print(f"      - Matrix Sparsity : {stats['sparsity_rated_pct']:.2f}%")
    print(f"      - Rating Mean/Std : {stats['rating_mean']:.4f} +/- {stats['rating_std']:.4f} (scale {stats['rating_min']}-{stats['rating_max']})")

    plot_eda_charts(stats)

    # Experiment Suite: Baselines + Hard Co-Clustering + Soft Co-Clustering Hyperparameter Grid
    configs = [
        {
            "label": "Baseline 1: Global Mean",
            "short_label": "Baseline: Global Mean",
            "type": "baseline",
            "params": {},
            "factory": lambda fold: GlobalMeanRecommender(),
        },
        {
            "label": "Baseline 2: User-Item Bias",
            "short_label": "Baseline: User-Item Bias",
            "type": "baseline",
            "params": {"reg_user": 5.0, "reg_item": 10.0},
            "factory": lambda fold: BaselineBiasRecommender(reg_user=5.0, reg_item=10.0),
        },
        {
            "label": "Hard Co-Clustering (k=3, l=3, Klasik)",
            "short_label": "Hard Co-Clust (3×3)",
            "type": "hard_coclustering",
            "params": {"n_cltr_u": 3, "n_cltr_i": 3, "n_epochs": 25},
            "factory": lambda fold: HardCoClusteringRecommender(n_cltr_u=3, n_cltr_i=3, n_epochs=25, random_state=42 + fold),
        },
        {
            "label": "Soft Co-Clustering (k=4, l=4, β=0.6)",
            "short_label": "Soft Co-Clust (4×4)",
            "type": "soft_coclustering",
            "params": {"n_cltr_u": 4, "n_cltr_i": 4, "n_epochs": 25, "reg_user": 5.0, "reg_item": 10.0, "reg_cocluster": 25.0, "beta": 0.6},
            "factory": lambda fold: SoftCoClusteringRecommender(n_cltr_u=4, n_cltr_i=4, n_epochs=25, reg_user=5.0, reg_item=10.0, reg_cocluster=25.0, beta=0.6, random_state=42 + fold),
        },
        {
            "label": "Soft Co-Clustering (k=5, l=5, β=0.6)",
            "short_label": "Soft Co-Clust (5×5)",
            "type": "soft_coclustering",
            "params": {"n_cltr_u": 5, "n_cltr_i": 5, "n_epochs": 25, "reg_user": 5.0, "reg_item": 10.0, "reg_cocluster": 25.0, "beta": 0.6},
            "factory": lambda fold: SoftCoClusteringRecommender(n_cltr_u=5, n_cltr_i=5, n_epochs=25, reg_user=5.0, reg_item=10.0, reg_cocluster=25.0, beta=0.6, random_state=42 + fold),
        },
        {
            "label": "Soft Co-Clustering (k=6, l=6, β=0.6)",
            "short_label": "Soft Co-Clust (6×6)",
            "type": "soft_coclustering",
            "params": {"n_cltr_u": 6, "n_cltr_i": 6, "n_epochs": 25, "reg_user": 5.0, "reg_item": 10.0, "reg_cocluster": 30.0, "beta": 0.6},
            "factory": lambda fold: SoftCoClusteringRecommender(n_cltr_u=6, n_cltr_i=6, n_epochs=25, reg_user=5.0, reg_item=10.0, reg_cocluster=30.0, beta=0.6, random_state=42 + fold),
        },
        {
            "label": "Soft Co-Clustering (k=8, l=8, β=0.6)",
            "short_label": "Soft Co-Clust (8×8) ★",
            "type": "soft_coclustering",
            "params": {"n_cltr_u": 8, "n_cltr_i": 8, "n_epochs": 25, "reg_user": 5.0, "reg_item": 10.0, "reg_cocluster": 35.0, "beta": 0.6},
            "factory": lambda fold: SoftCoClusteringRecommender(n_cltr_u=8, n_cltr_i=8, n_epochs=25, reg_user=5.0, reg_item=10.0, reg_cocluster=35.0, beta=0.6, random_state=42 + fold),
        },
        {
            "label": "Soft Co-Clustering (k=10, l=10, β=0.6)",
            "short_label": "Soft Co-Clust (10×10)",
            "type": "soft_coclustering",
            "params": {"n_cltr_u": 10, "n_cltr_i": 10, "n_epochs": 25, "reg_user": 5.0, "reg_item": 10.0, "reg_cocluster": 40.0, "beta": 0.6},
            "factory": lambda fold: SoftCoClusteringRecommender(n_cltr_u=10, n_cltr_i=10, n_epochs=25, reg_user=5.0, reg_item=10.0, reg_cocluster=40.0, beta=0.6, random_state=42 + fold),
        },
    ]

    print("\n[2/5] Running 5-Fold Cross-Validation across models & cluster configs...")
    print("-" * 96)
    print(f"{'Model / Konfigurasi':<40} | {'RMSE':>7} | {'MAE':>7} | {'P@10':>7} | {'R@10':>7} | {'F1@10':>7} | {'NDCG@10':>7}")
    print("-" * 96)

    experiments = []
    for cfg in configs:
        cv_res = evaluate_model_cv(
            cfg["factory"],
            ratings_df,
            n_splits=5,
            k=10,
            threshold=3.5,
            random_state=42,
        )
        s = cv_res["summary"]
        print(
            f"{cfg['label']:<40} | {s['rmse_mean']:>7.4f} | {s['mae_mean']:>7.4f} | "
            f"{s['precision_at_10_mean']:>7.4f} | {s['recall_at_10_mean']:>7.4f} | "
            f"{s['f1_at_10_mean']:>7.4f} | {s['ndcg_at_10_mean']:>7.4f}"
        )
        experiments.append(
            {
                "label": cfg["label"],
                "short_label": cfg["short_label"],
                "type": cfg["type"],
                "params": cfg["params"],
                "cv": cv_res,
            }
        )
    print("-" * 96)

    # Select best Co-Clustering model based on lowest mean 5-Fold CV RMSE
    cc_experiments = [e for e in experiments if e["type"] == "soft_coclustering"]
    best_exp = min(cc_experiments, key=lambda e: e["cv"]["summary"]["rmse_mean"])
    best_params = best_exp["params"]

    print(f"\n[3/5] Best Co-Clustering Model: {best_exp['label']}")
    print("      Per-Fold 5-Fold Cross-Validation Detail:")
    for fr in best_exp["cv"]["folds"]:
        print(
            f"      Fold {fr['fold']}: RMSE={fr['rmse']:.4f}, MAE={fr['mae']:.4f}, "
            f"P@10={fr['precision_at_10']:.4f}, R@10={fr['recall_at_10']:.4f}, "
            f"F1@10={fr['f1_at_10']:.4f}, NDCG@10={fr['ndcg_at_10']:.4f} ({fr['fit_eval_seconds']:.2f}s)"
        )
    bs = best_exp["cv"]["summary"]
    print(
        f"      MEAN  : RMSE={bs['rmse_mean']:.4f} +/- {bs['rmse_std']:.4f} | "
        f"MAE={bs['mae_mean']:.4f} +/- {bs['mae_std']:.4f} | "
        f"P@10={bs['precision_at_10_mean']:.4f} | R@10={bs['recall_at_10_mean']:.4f} | "
        f"F1@10={bs['f1_at_10_mean']:.4f} | NDCG@10={bs['ndcg_at_10_mean']:.4f}"
    )

    # Train final best model on 100% of ratings.csv
    print("\n[4/5] Training final Soft Co-Clustering model on full dataset (100,836 ratings)...")
    final_model = SoftCoClusteringRecommender(**best_params, random_state=42)
    final_model.fit(ratings_df)

    model_path = MODELS_DIR / "coclustering_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(final_model, f)
    print(f"      Saved trained model -> {model_path}")

    # Compute Non-CV system-wide metrics (Catalog Coverage & Diversity)
    coverage_stats = compute_catalog_coverage(final_model, movies_df, top_n=10, min_item_ratings=10)
    print(
        f"      System-Wide Top-10 Metrics (Non-CV): "
        f"Unique Items Recommended={coverage_stats['unique_recommended_items']:,} "
        f"({coverage_stats['eligible_coverage_pct']:.2f}% eligible catalog), "
        f"Avg Pred Rating={coverage_stats['mean_top_n_predicted_rating']:.3f}, "
        f"Avg Genre Diversity={coverage_stats['mean_genre_diversity']:.2f} genres/user"
    )

    # Generate illustrative case studies for report
    case_study_users = [1, 42, 414]
    case_studies = []
    for uid in case_study_users:
        hist_df = get_user_history(uid, ratings_df, movies_df)
        recs_df = final_model.recommend_top_n(uid, movies_df, top_n=10, min_item_ratings=10)
        u_genres = hist_df[hist_df["rating"] >= 4.0]["genres"].str.split("|").explode()
        u_genres = u_genres[u_genres != "(no genres listed)"].value_counts().head(4).to_dict()
        probs = final_model.get_user_cluster_probs(uid)
        case_studies.append(
            {
                "user_id": uid,
                "user_cluster": int(final_model.get_user_cluster(uid)) + 1,
                "user_cluster_prob": float(np.max(probs)) if probs is not None else 0.0,
                "n_rated": int(len(hist_df)),
                "avg_rating": float(hist_df["rating"].mean()),
                "favorite_genres": u_genres,
                "top_liked_history": hist_df[["movieId", "title", "genres", "rating"]].head(5).to_dict(orient="records"),
                "top_recommendations": recs_df[
                    ["rank", "movieId", "title", "genres", "predicted_rating", "cocluster_interaction", "item_cluster", "item_rating_count"]
                ].to_dict(orient="records"),
            }
        )

    print("\n[5/5] Generating publication-grade evaluation charts (300 DPI)...")
    plot_cv_folds_performance(best_exp["cv"], best_exp["label"])
    plot_model_comparison(experiments, best_exp["label"])
    plot_convergence_and_heatmap(final_model)

    output_payload = {
        "dataset_stats": stats,
        "best_model": {
            "label": best_exp["label"],
            "params": best_params,
            "cv": best_exp["cv"],
            "cluster_summary": final_model.get_cluster_summary(),
        },
        "experiments": [
            {
                "label": e["label"],
                "short_label": e["short_label"],
                "type": e["type"],
                "params": e["params"],
                "summary": e["cv"]["summary"],
                "total_seconds": e["cv"]["total_seconds"],
            }
            for e in experiments
        ],
        "system_metrics_non_cv": coverage_stats,
        "case_studies": case_studies,
    }

    summary_path = OUTPUTS_DIR / "metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print(f"      Saved metrics summary -> {summary_path}")
    print("      Charts generated in outputs/charts/:")
    for p in sorted(CHARTS_DIR.glob("*.png")):
        print(f"        - {p.name}")
    print("\nDONE! Pipeline completed successfully.")


if __name__ == "__main__":
    main()
