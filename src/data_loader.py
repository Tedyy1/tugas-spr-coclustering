"""Dataset loader and exploratory statistics helper for MovieLens ml-latest-small."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "ml-latest-small"


def load_movielens_data(
    data_dir: Path | str = DATASET_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load ratings, movies, tags, and links CSV files from MovieLens ml-latest-small.

    Returns
    -------
    ratings_df : pd.DataFrame
        Columns: [userId, movieId, rating, timestamp]
    movies_df : pd.DataFrame
        Columns: [movieId, title, genres, year, genre_list]
    tags_df : pd.DataFrame
        Columns: [userId, movieId, tag, timestamp]
    links_df : pd.DataFrame
        Columns: [movieId, imdbId, tmdbId]
    """
    base = Path(data_dir)
    ratings_df = pd.read_csv(base / "ratings.csv")
    movies_df = pd.read_csv(base / "movies.csv")
    tags_df = pd.read_csv(base / "tags.csv")
    links_df = pd.read_csv(base / "links.csv")

    # Ensure clean numeric types & no missing ratings
    ratings_df = ratings_df.dropna(subset=["userId", "movieId", "rating"]).copy()
    ratings_df["userId"] = ratings_df["userId"].astype(int)
    ratings_df["movieId"] = ratings_df["movieId"].astype(int)
    ratings_df["rating"] = ratings_df["rating"].astype(float)

    # Deduplicate (userId, movieId) if any exist, keeping latest timestamp
    if ratings_df.duplicated(subset=["userId", "movieId"]).any():
        ratings_df = (
            ratings_df.sort_values("timestamp")
            .drop_duplicates(subset=["userId", "movieId"], keep="last")
            .reset_index(drop=True)
        )

    # Extract release year and parsed genre list
    movies_df = movies_df.copy()
    movies_df["movieId"] = movies_df["movieId"].astype(int)
    movies_df["year"] = (
        movies_df["title"]
        .str.extract(r"\((\d{4})\)\s*$")[0]
        .astype("Int64")
    )
    movies_df["genre_list"] = movies_df["genres"].fillna("(no genres listed)").str.split("|")

    return ratings_df, movies_df, tags_df, links_df


def compute_dataset_stats(
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    tags_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute comprehensive exploratory statistics for the MovieLens dataset."""
    n_ratings = int(len(ratings_df))
    n_users = int(ratings_df["userId"].nunique())
    n_movies_catalog = int(movies_df["movieId"].nunique())
    n_movies_rated = int(ratings_df["movieId"].nunique())

    sparsity = 1.0 - (n_ratings / (n_users * n_movies_rated))
    sparsity_full = 1.0 - (n_ratings / (n_users * n_movies_catalog))

    user_counts = ratings_df.groupby("userId").size()
    movie_counts = ratings_df.groupby("movieId").size()
    rating_dist = ratings_df["rating"].value_counts().sort_index()

    # Genre distribution across movies catalog
    genre_series = movies_df["genres"].str.split("|").explode()
    genre_counts = genre_series[genre_series != "(no genres listed)"].value_counts()

    # Date range from unix timestamps
    min_dt = pd.to_datetime(ratings_df["timestamp"].min(), unit="s").strftime("%Y-%m-%d")
    max_dt = pd.to_datetime(ratings_df["timestamp"].max(), unit="s").strftime("%Y-%m-%d")

    return {
        "n_ratings": n_ratings,
        "n_users": n_users,
        "n_movies_catalog": n_movies_catalog,
        "n_movies_rated": n_movies_rated,
        "n_tags": int(len(tags_df)) if tags_df is not None else 0,
        "rating_min": float(ratings_df["rating"].min()),
        "rating_max": float(ratings_df["rating"].max()),
        "rating_mean": float(ratings_df["rating"].mean()),
        "rating_median": float(ratings_df["rating"].median()),
        "rating_std": float(ratings_df["rating"].std()),
        "sparsity_rated_pct": float(sparsity * 100.0),
        "sparsity_catalog_pct": float(sparsity_full * 100.0),
        "user_ratings_min": int(user_counts.min()),
        "user_ratings_max": int(user_counts.max()),
        "user_ratings_mean": float(user_counts.mean()),
        "user_ratings_median": float(user_counts.median()),
        "movie_ratings_min": int(movie_counts.min()),
        "movie_ratings_max": int(movie_counts.max()),
        "movie_ratings_mean": float(movie_counts.mean()),
        "movie_ratings_median": float(movie_counts.median()),
        "date_start": min_dt,
        "date_end": max_dt,
        "rating_distribution": {str(k): int(v) for k, v in rating_dist.items()},
        "top_genres": {str(k): int(v) for k, v in genre_counts.head(15).items()},
    }


def get_all_genres(movies_df: pd.DataFrame) -> list[str]:
    """Return sorted list of unique movie genres (excluding placeholder)."""
    genres = set()
    for g_str in movies_df["genres"].dropna():
        for g in str(g_str).split("|"):
            if g and g != "(no genres listed)":
                genres.add(g)
    return sorted(genres)


def get_user_history(
    user_id: int,
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
) -> pd.DataFrame:
    """Return movies rated by the given active user, sorted by rating desc."""
    user_r = ratings_df[ratings_df["userId"] == user_id].copy()
    merged = user_r.merge(movies_df[["movieId", "title", "genres", "year"]], on="movieId", how="left")
    merged["rated_date"] = pd.to_datetime(merged["timestamp"], unit="s").dt.strftime("%Y-%m-%d")
    return merged.sort_values(["rating", "timestamp"], ascending=[False, False]).reset_index(drop=True)
