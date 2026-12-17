"""RoALT-Style Web Application Server for Model-Based CF (Soft Co-Clustering).

Serves the interactive dark/light Dynamic-Island UI and live JSON API endpoints
powered by the trained SoftCoClusteringRecommender model on MovieLens ml-latest-small.

Run with:
    python app.py
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.coclustering import SoftCoClusteringRecommender
from src.data_loader import (
    compute_dataset_stats,
    get_all_genres,
    get_user_history,
    load_movielens_data,
)

MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "coclustering_model.pkl"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "metrics_summary.json"
UI_DIR = PROJECT_ROOT / "ui"


class AppState:
    """In-memory precomputed indices for sub-10ms interactive responses."""

    def __init__(self) -> None:
        self.ratings_df, self.movies_df, self.tags_df, _ = load_movielens_data()

        if MODEL_PATH.exists():
            with open(MODEL_PATH, "rb") as f:
                self.model: SoftCoClusteringRecommender = pickle.load(f)
        else:
            self.model = SoftCoClusteringRecommender(
                n_cltr_u=8, n_cltr_i=8, n_epochs=25, beta=0.6, random_state=42
            )
            self.model.fit(self.ratings_df)

        if SUMMARY_PATH.exists():
            with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
                self.summary: dict[str, Any] = json.load(f)
        else:
            self.summary = {
                "dataset_stats": compute_dataset_stats(self.ratings_df, self.movies_df, self.tags_df),
                "best_model": {
                    "label": f"Soft Co-Clustering (k={self.model.n_cltr_u}, l={self.model.n_cltr_i}, β={self.model.beta})",
                    "params": {
                        "n_cltr_u": self.model.n_cltr_u,
                        "n_cltr_i": self.model.n_cltr_i,
                        "beta": self.model.beta,
                    },
                    "cluster_summary": self.model.get_cluster_summary(),
                },
                "experiments": [],
                "system_metrics_non_cv": {},
            }

        self.all_genres = get_all_genres(self.movies_df)
        self.movies_lookup = self.movies_df.set_index("movieId")[["title", "genres", "year"]].to_dict("index")
        self.users_index = self._build_users_index()
        self.item_cluster_movies = self._build_item_cluster_movies()

    def _build_users_index(self) -> list[dict[str, Any]]:
        """Precompute rich summary for all 610 active users for instant browsing."""
        merged = self.ratings_df.merge(
            self.movies_df[["movieId", "title", "genres"]], on="movieId", how="left"
        )
        rows: list[dict[str, Any]] = []
        for uid, grp in merged.groupby("userId", sort=True):
            uid_int = int(uid)
            u_pos = self.model.user_to_idx_.get(uid_int)
            if u_pos is None:
                continue
            probs = self.model.P_u_[u_pos]
            cl = int(self.model.user_clusters_[u_pos]) + 1
            prob_pct = float(np.max(probs) * 100.0)

            liked = grp[grp["rating"] >= 4.0]
            src_genres = liked if len(liked) > 0 else grp
            g_counts = (
                src_genres["genres"]
                .dropna()
                .str.split("|")
                .explode()
            )
            g_counts = g_counts[g_counts != "(no genres listed)"].value_counts()
            top_g = g_counts.head(3).index.tolist()

            best_row = grp.sort_values(["rating", "timestamp"], ascending=[False, False]).iloc[0]
            rows.append(
                {
                    "userId": uid_int,
                    "n_ratings": int(len(grp)),
                    "avg_rating": round(float(grp["rating"].mean()), 2),
                    "user_bias": round(float(self.model.user_bias_[u_pos]), 3),
                    "user_cluster": cl,
                    "cluster_prob": round(prob_pct, 1),
                    "top_genres": top_g,
                    "favorite_movie": str(best_row["title"]),
                }
            )
        return rows

    def _build_item_cluster_movies(self) -> dict[str, list[dict[str, Any]]]:
        """Collect representative well-rated movies for each learned Item Cluster."""
        df = pd.DataFrame(
            {
                "movieId": self.model.idx_to_item_,
                "item_cluster": self.model.item_clusters_ + 1,
                "item_count": self.model.item_counts_,
                "item_mean": self.model.item_means_raw_,
                "item_bias": self.model.item_bias_,
            }
        ).merge(self.movies_df[["movieId", "title", "genres", "year"]], on="movieId", how="left")

        out: dict[str, list[dict[str, Any]]] = {}
        for ci in range(1, self.model.n_cltr_i + 1):
            sub = df[(df["item_cluster"] == ci) & (df["item_count"] >= 15)]
            if len(sub) < 6:
                sub = df[df["item_cluster"] == ci]
            sub = sub.sort_values(["item_count", "item_mean"], ascending=[False, False]).head(8)
            out[str(ci)] = [
                {
                    "movieId": int(r["movieId"]),
                    "title": str(r["title"]),
                    "genres": str(r["genres"]).split("|")[:3],
                    "count": int(r["item_count"]),
                    "mean": round(float(r["item_mean"]), 2),
                }
                for _, r in sub.iterrows()
            ]
        return out


STATE: AppState | None = None


def get_state() -> AppState:
    global STATE
    if STATE is None:
        STATE = AppState()
    return STATE


async def index_page(_request: Request) -> FileResponse:
    return FileResponse(UI_DIR / "index.html")


async def api_bootstrap(_request: Request) -> JSONResponse:
    st = get_state()
    m = st.model
    return JSONResponse(
        {
            "model_info": {
                "method": "Probabilistic Soft Co-Clustering (Non-MF)",
                "n_cltr_u": m.n_cltr_u,
                "n_cltr_i": m.n_cltr_i,
                "beta": m.beta,
                "reg_user": m.reg_user,
                "reg_item": m.reg_item,
                "reg_cocluster": m.reg_cocluster,
                "global_mean": round(float(m.global_mean_), 4),
                "min_user_id": int(m.idx_to_user_.min()),
                "max_user_id": int(m.idx_to_user_.max()),
                "n_users": int(len(m.idx_to_user_)),
                "n_items": int(len(m.idx_to_item_)),
            },
            "all_genres": st.all_genres,
            "summary": st.summary,
            "item_cluster_movies": st.item_cluster_movies,
        }
    )


async def api_users(request: Request) -> JSONResponse:
    st = get_state()
    q = request.query_params.get("q", "").strip().lower()
    cluster_str = request.query_params.get("cluster", "").strip()
    sort_by = request.query_params.get("sort", "id_asc")

    users = st.users_index
    cluster_counts = {str(c): 0 for c in range(1, st.model.n_cltr_u + 1)}
    for u in users:
        cluster_counts[str(u["user_cluster"])] += 1

    filtered = users
    if cluster_str.isdigit():
        c_val = int(cluster_str)
        filtered = [u for u in filtered if u["user_cluster"] == c_val]

    if q:
        filtered = [
            u
            for u in filtered
            if q in str(u["userId"])
            or q in f"user #{u['userId']}"
            or q in f"cluster {u['user_cluster']}"
            or any(q in g.lower() for g in u["top_genres"])
            or q in u["favorite_movie"].lower()
        ]

    if sort_by == "ratings_desc":
        filtered = sorted(filtered, key=lambda x: -x["n_ratings"])
    elif sort_by == "avg_desc":
        filtered = sorted(filtered, key=lambda x: -x["avg_rating"])
    elif sort_by == "prob_desc":
        filtered = sorted(filtered, key=lambda x: -x["cluster_prob"])
    else:
        filtered = sorted(filtered, key=lambda x: x["userId"])

    return JSONResponse(
        {
            "total": len(users),
            "matched": len(filtered),
            "cluster_counts": cluster_counts,
            "users": filtered,
        }
    )


async def api_recommend(request: Request) -> JSONResponse:
    st = get_state()
    m = st.model

    try:
        user_id = int(request.path_params["user_id"])
    except ValueError:
        return JSONResponse({"error": "User ID harus berupa angka bulat."}, status_code=400)

    if user_id not in m.user_to_idx_:
        return JSONResponse(
            {"error": f"User ID {user_id} tidak ditemukan (rentang valid: 1–610)."},
            status_code=404,
        )

    top_n = max(1, min(50, int(request.query_params.get("top_n", "10"))))
    min_ratings = max(1, min(100, int(request.query_params.get("min_ratings", "10"))))
    genre = request.query_params.get("genre", "").strip()
    search = request.query_params.get("search", "").strip().lower()

    u_pos = m.user_to_idx_[user_id]
    p_u = m.P_u_[u_pos]
    primary_cl = int(m.user_clusters_[u_pos]) + 1

    # Fetch extra candidates if title search is active so we still return up to top_n matches
    fetch_k = 250 if search else top_n
    recs_df = m.recommend_top_n(
        user_id=user_id,
        movies_df=st.movies_df,
        top_n=fetch_k,
        min_item_ratings=min_ratings,
        genre_filter=genre if genre and genre != "All" else None,
    )

    if search:
        recs_df = recs_df[
            recs_df["title"].fillna("").str.lower().str.contains(search, regex=False)
            | recs_df["genres"].fillna("").str.lower().str.contains(search, regex=False)
            | recs_df["movieId"].astype(str).str.contains(search, regex=False)
        ].head(top_n).reset_index(drop=True)
        recs_df["rank"] = np.arange(1, len(recs_df) + 1)

    recs_list = []
    for _, r in recs_df.iterrows():
        mid = int(r["movieId"])
        i_pos = m.item_to_idx_[mid]
        g_list = [g for g in str(r["genres"]).split("|") if g and g != "(no genres listed)"]
        year_val = int(r["year"]) if pd.notna(r["year"]) else None
        recs_list.append(
            {
                "rank": int(r["rank"]),
                "movieId": mid,
                "title": str(r["title"]),
                "year": year_val,
                "genres": g_list,
                "predicted_rating": round(float(r["predicted_rating"]), 3),
                "cocluster_interaction": round(float(r["cocluster_interaction"]), 3),
                "item_cluster": int(r["item_cluster"]) + 1,
                "item_rating_count": int(r["item_rating_count"]),
                "item_mean_rating": round(float(r["item_mean_rating"]), 2),
                "components": {
                    "global_mean": round(float(m.global_mean_), 3),
                    "user_bias": round(float(m.user_bias_[u_pos]), 3),
                    "item_bias": round(float(m.item_bias_[i_pos]), 3),
                    "cocluster_delta": round(float(r["cocluster_interaction"]), 3),
                },
            }
        )

    # Active user history & genre affinity
    hist_df = get_user_history(user_id, st.ratings_df, st.movies_df)
    liked = hist_df[hist_df["rating"] >= 4.0]
    src_g = liked if len(liked) > 0 else hist_df
    g_counts = src_g["genres"].dropna().str.split("|").explode()
    g_counts = g_counts[g_counts != "(no genres listed)"].value_counts()
    top_genres = [
        {"genre": str(g), "count": int(c), "pct": round(float(c / max(len(src_g), 1) * 100.0), 1)}
        for g, c in g_counts.head(6).items()
    ]

    history_list = [
        {
            "movieId": int(r["movieId"]),
            "title": str(r["title"]),
            "genres": [g for g in str(r["genres"]).split("|") if g and g != "(no genres listed)"][:3],
            "rating": float(r["rating"]),
            "date": str(r["rated_date"]),
        }
        for _, r in hist_df.head(30).iterrows()
    ]

    return JSONResponse(
        {
            "user": {
                "userId": user_id,
                "n_ratings": int(len(hist_df)),
                "avg_rating": round(float(hist_df["rating"].mean()), 2),
                "user_bias": round(float(m.user_bias_[u_pos]), 3),
                "user_cluster": primary_cl,
                "cluster_prob": round(float(np.max(p_u) * 100.0), 1),
                "cluster_probs": [round(float(x * 100.0), 2) for x in p_u],
                "top_genres": top_genres,
                "history": history_list,
            },
            "recommendations": recs_list,
        }
    )


routes = [
    Route("/", index_page),
    Route("/api/bootstrap", api_bootstrap),
    Route("/api/users", api_users),
    Route("/api/recommend/{user_id:int}", api_recommend),
    Mount("/static", app=StaticFiles(directory=str(UI_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    port = 8501
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])
    print(f"Starting SPR·Rec (RoALT-style Soft Co-Clustering UI) on http://127.0.0.1:{port}")
    get_state()  # Preload model & indices before accepting requests
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
