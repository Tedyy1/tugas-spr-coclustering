"""Model-Based Collaborative Filtering (Co-Clustering) Recommender System Package."""

from .coclustering import (
    BaselineBiasRecommender,
    CoClusteringRecommender,
    GlobalMeanRecommender,
    HardCoClusteringRecommender,
    SoftCoClusteringRecommender,
)
from .data_loader import (
    DATASET_DIR,
    compute_dataset_stats,
    get_all_genres,
    get_user_history,
    load_movielens_data,
)
from .metrics import (
    compute_catalog_coverage,
    compute_ranking_metrics,
    mae,
    rmse,
)

__all__ = [
    "DATASET_DIR",
    "load_movielens_data",
    "compute_dataset_stats",
    "get_all_genres",
    "get_user_history",
    "CoClusteringRecommender",
    "SoftCoClusteringRecommender",
    "HardCoClusteringRecommender",
    "BaselineBiasRecommender",
    "GlobalMeanRecommender",
    "rmse",
    "mae",
    "compute_ranking_metrics",
    "compute_catalog_coverage",
]
