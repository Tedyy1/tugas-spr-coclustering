"""Evaluation metrics for Recommender Systems (Rating Prediction, Ranking, Coverage)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error (RMSE)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error (MAE)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_ranking_metrics(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    k: int = 10,
    threshold: float = 3.5,
) -> dict[str, float]:
    """Compute Top-K ranking metrics per user on a cross-validation test fold.

    Follows the standard Recommender Systems / Surprise cross-validation protocol:
    - An item is considered *relevant* if true rating r_ui >= threshold.
    - An item is considered *recommended* if it is among the user's top-K items
      ranked by predicted rating AND predicted rating r_hat_ui >= threshold.
    - Precision@K(u) = |Recommended_u intersect Relevant_u| / |Recommended_u|
      (if no item meets predicted >= threshold, Precision@K(u) = 0.0 when relevant items exist)
    - Recall@K(u) = |Recommended_u intersect Relevant_u| / |Relevant_u|
    - F1@K(u) = 2 * P * R / (P + R)
    - NDCG@K(u) = DCG@K / IDCG@K computed using graded relevance (true ratings r_ui)
      over the top-K test items sorted by predicted rating.

    Only users with at least 1 relevant item in the test fold are averaged for
    Precision/Recall/F1, and users with at least 2 test items are averaged for NDCG@K.
    """
    eval_df = pd.DataFrame(
        {
            "userId": test_df["userId"].to_numpy(),
            "true": test_df["rating"].to_numpy(dtype=np.float64),
            "pred": np.asarray(y_pred, dtype=np.float64),
        }
    )

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    ndcgs: list[float] = []

    for _, grp in eval_df.groupby("userId", sort=False):
        true_r = grp["true"].to_numpy()
        pred_r = grp["pred"].to_numpy()

        # Sort user's test items by predicted rating descending
        order = np.argsort(-pred_r, kind="mergesort")
        true_sorted = true_r[order]
        pred_sorted = pred_r[order]

        top_true = true_sorted[:k]
        top_pred = pred_sorted[:k]

        n_rel = int(np.sum(true_r >= threshold))
        if n_rel > 0:
            rec_mask = top_pred >= threshold
            n_rec_k = int(np.sum(rec_mask))
            n_rel_and_rec_k = int(np.sum((top_true >= threshold) & rec_mask))

            p_u = (n_rel_and_rec_k / n_rec_k) if n_rec_k > 0 else 0.0
            r_u = n_rel_and_rec_k / n_rel
            f1_u = (2.0 * p_u * r_u / (p_u + r_u)) if (p_u + r_u) > 0 else 0.0

            precisions.append(p_u)
            recalls.append(r_u)
            f1s.append(f1_u)

        # Graded NDCG@K (requires >= 2 test items to evaluate ordering quality)
        if len(true_r) >= 2:
            m = min(k, len(true_r))
            discounts = np.log2(np.arange(2, m + 2, dtype=np.float64))
            gains = (2.0 ** top_true[:m]) - 1.0
            dcg = float(np.sum(gains / discounts))

            ideal_true = np.sort(true_r)[::-1][:m]
            ideal_gains = (2.0 ** ideal_true) - 1.0
            idcg = float(np.sum(ideal_gains / discounts))

            if idcg > 0:
                ndcgs.append(dcg / idcg)

    return {
        f"precision_at_{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall_at_{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"f1_at_{k}": float(np.mean(f1s)) if f1s else 0.0,
        f"ndcg_at_{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "evaluated_users_pr": int(len(precisions)),
        "evaluated_users_ndcg": int(len(ndcgs)),
    }


def compute_catalog_coverage(
    model: Any,
    movies_df: pd.DataFrame,
    top_n: int = 10,
    min_item_ratings: int = 10,
) -> dict[str, Any]:
    """Compute non-CV system-wide Top-N recommendation metrics across all active users.

    Measures:
    - Catalog Coverage (% of eligible items recommended to at least one user)
    - Full Catalog Coverage (% of all rated items recommended)
    - Unique items recommended
    - Average predicted rating of Top-N recommendations
    - Average unique genres per user's Top-N list (intra-list genre diversity)
    """
    unique_recs: set[int] = set()
    all_pred_ratings: list[float] = []
    genre_diversities: list[int] = []

    eligible_items = int(np.sum(model.item_counts_ >= min_item_ratings))
    total_rated_items = int(len(model.idx_to_item_))

    for user_id in model.idx_to_user_:
        recs = model.recommend_top_n(
            int(user_id),
            movies_df=movies_df,
            top_n=top_n,
            min_item_ratings=min_item_ratings,
        )
        unique_recs.update(recs["movieId"].astype(int).tolist())
        all_pred_ratings.extend(recs["predicted_rating"].tolist())

        # Count distinct genres in this user's Top-N recommendation list
        genres_set = set()
        for g_str in recs["genres"].dropna():
            for g in str(g_str).split("|"):
                if g and g != "(no genres listed)":
                    genres_set.add(g)
        genre_diversities.append(len(genres_set))

    return {
        "top_n": top_n,
        "min_item_ratings": min_item_ratings,
        "n_active_users": int(len(model.idx_to_user_)),
        "eligible_catalog_items": eligible_items,
        "total_rated_items": total_rated_items,
        "unique_recommended_items": int(len(unique_recs)),
        "eligible_coverage_pct": float(len(unique_recs) / max(eligible_items, 1) * 100.0),
        "total_coverage_pct": float(len(unique_recs) / max(total_rated_items, 1) * 100.0),
        "mean_top_n_predicted_rating": float(np.mean(all_pred_ratings)) if all_pred_ratings else 0.0,
        "mean_genre_diversity": float(np.mean(genre_diversities)) if genre_diversities else 0.0,
    }
