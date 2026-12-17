"""Model-Based Collaborative Filtering (Non-Matrix Factorization): Co-Clustering.

Provides both:
1. HardCoClusteringRecommender — Classic discrete Simultaneous User-Item Co-Clustering
   (George & Merugu, ICDM 2005):
       r_hat(u, i) = C_bar[g(u), h(i)] + (mu_u - C_bar_u[g(u)]) + (mu_i - C_bar_i[h(i)])

2. SoftCoClusteringRecommender — Probabilistic / Soft Bregman Co-Clustering
   (George & Merugu, 2005; Banerjee et al., JMLR 2007):
   Separates regularized additive user/item biases (mu + b_u + b_i) from the
   co-cluster taste interaction matrix Delta[c_u, c_i], and estimates soft cluster
   membership distributions P(c_u | u) and P(c_i | i) via alternating expectation-
   minimization with inverse-temperature smoothing beta:
       r_hat(u, i) = mu + b_u + b_i + sum_{c_u, c_i} P(c_u | u) * Delta[c_u, c_i] * P(c_i | i)

3. GlobalMeanRecommender & BaselineBiasRecommender — Standard baselines for
   controlled cross-validation comparison.

None of these models use Matrix Factorization (no SVD, NMF, or ALS).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class GlobalMeanRecommender:
    """Simple Global Mean baseline recommender for benchmark comparison."""

    def __init__(self, rating_scale: tuple[float, float] = (0.5, 5.0)) -> None:
        self.rating_scale = rating_scale
        self.global_mean_: float = 3.5

    def fit(self, ratings_df: pd.DataFrame) -> "GlobalMeanRecommender":
        self.global_mean_ = float(ratings_df["rating"].mean())
        return self

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.global_mean_, dtype=np.float64)


class BaselineBiasRecommender:
    """Regularized User-Item Bias baseline (mu + b_u + b_i) for benchmark comparison."""

    def __init__(
        self,
        reg_user: float = 5.0,
        reg_item: float = 10.0,
        n_bias_iter: int = 6,
        rating_scale: tuple[float, float] = (0.5, 5.0),
    ) -> None:
        self.reg_user = float(reg_user)
        self.reg_item = float(reg_item)
        self.n_bias_iter = int(n_bias_iter)
        self.rating_scale = rating_scale
        self.global_mean_: float = 3.5
        self.user_bias_: dict[int, float] = {}
        self.item_bias_: dict[int, float] = {}

    def fit(self, ratings_df: pd.DataFrame) -> "BaselineBiasRecommender":
        users = np.sort(ratings_df["userId"].unique().astype(np.int64))
        items = np.sort(ratings_df["movieId"].unique().astype(np.int64))
        u2i = {int(u): idx for idx, u in enumerate(users)}
        i2i = {int(i): idx for idx, i in enumerate(items)}

        u_idx = ratings_df["userId"].map(u2i).to_numpy(dtype=np.int64)
        i_idx = ratings_df["movieId"].map(i2i).to_numpy(dtype=np.int64)
        r = ratings_df["rating"].to_numpy(dtype=np.float64)

        mu = float(np.mean(r))
        self.global_mean_ = mu
        u_cnt = np.bincount(u_idx, minlength=len(users))
        i_cnt = np.bincount(i_idx, minlength=len(items))

        bu = np.zeros(len(users), dtype=np.float64)
        bi = np.zeros(len(items), dtype=np.float64)
        for _ in range(self.n_bias_iter):
            bi = np.bincount(i_idx, weights=r - mu - bu[u_idx], minlength=len(items)) / (
                i_cnt + self.reg_item
            )
            bu = np.bincount(u_idx, weights=r - mu - bi[i_idx], minlength=len(users)) / (
                u_cnt + self.reg_user
            )

        self.user_bias_ = {int(u): float(bu[idx]) for idx, u in enumerate(users)}
        self.item_bias_ = {int(i): float(bi[idx]) for idx, i in enumerate(items)}
        return self

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        bu = df["userId"].map(self.user_bias_).fillna(0.0).to_numpy(dtype=np.float64)
        bi = df["movieId"].map(self.item_bias_).fillna(0.0).to_numpy(dtype=np.float64)
        preds = self.global_mean_ + bu + bi
        return np.clip(preds, self.rating_scale[0], self.rating_scale[1])


class HardCoClusteringRecommender:
    """Classic Discrete Co-Clustering Collaborative Filtering (George & Merugu, 2005).

    Directly assigns every user u to a hard cluster g(u) in {0..k-1} and every
    item i to a hard cluster h(i) in {0..l-1} by alternating SSE minimization:
        r_hat(u, i) = C_bar[g(u), h(i)] + (mu_u - C_bar_u[g(u)]) + (mu_i - C_bar_i[h(i)])
    """

    def __init__(
        self,
        n_cltr_u: int = 3,
        n_cltr_i: int = 3,
        n_epochs: int = 25,
        reg_user: float = 0.0,
        reg_item: float = 0.0,
        reg_cocluster: float = 0.0,
        rating_scale: tuple[float, float] = (0.5, 5.0),
        random_state: int = 42,
    ) -> None:
        self.n_cltr_u = int(n_cltr_u)
        self.n_cltr_i = int(n_cltr_i)
        self.n_epochs = int(n_epochs)
        self.reg_user = float(reg_user)
        self.reg_item = float(reg_item)
        self.reg_cocluster = float(reg_cocluster)
        self.rating_scale = rating_scale
        self.random_state = int(random_state)

        self.global_mean_: float = 3.5
        self.user_to_idx_: dict[int, int] = {}
        self.item_to_idx_: dict[int, int] = {}
        self.user_clusters_: np.ndarray = np.array([], dtype=np.int64)
        self.item_clusters_: np.ndarray = np.array([], dtype=np.int64)
        self.user_means_: np.ndarray = np.array([], dtype=np.float64)
        self.item_means_: np.ndarray = np.array([], dtype=np.float64)
        self.cltr_u_means_: np.ndarray = np.array([], dtype=np.float64)
        self.cltr_i_means_: np.ndarray = np.array([], dtype=np.float64)
        self.cocltr_means_: np.ndarray = np.array([], dtype=np.float64)
        self.training_rmse_history_: list[float] = []

    def _recompute(
        self,
        u_idx: np.ndarray,
        i_idx: np.ndarray,
        r_vals: np.ndarray,
        g_u: np.ndarray,
        h_i: np.ndarray,
        raw_u_sum: np.ndarray,
        raw_u_cnt: np.ndarray,
        raw_i_sum: np.ndarray,
        raw_i_cnt: np.ndarray,
    ):
        k, l, mu = self.n_cltr_u, self.n_cltr_i, self.global_mean_
        ru_c, ri_c = g_u[u_idx], h_i[i_idx]

        cu_sum = np.bincount(ru_c, weights=r_vals, minlength=k)
        cu_cnt = np.bincount(ru_c, minlength=k)
        cltr_u = np.where(cu_cnt > 0, (cu_sum + self.reg_cocluster * mu) / (cu_cnt + self.reg_cocluster), mu)

        ci_sum = np.bincount(ri_c, weights=r_vals, minlength=l)
        ci_cnt = np.bincount(ri_c, minlength=l)
        cltr_i = np.where(ci_cnt > 0, (ci_sum + self.reg_cocluster * mu) / (ci_cnt + self.reg_cocluster), mu)

        flat = ru_c * l + ri_c
        cc_sum = np.bincount(flat, weights=r_vals, minlength=k * l).reshape(k, l)
        cc_cnt = np.bincount(flat, minlength=k * l).reshape(k, l)
        prior_cc = cltr_u[:, None] + cltr_i[None, :] - mu
        cocltr = np.where(
            cc_cnt > 0,
            (cc_sum + self.reg_cocluster * prior_cc) / (cc_cnt + self.reg_cocluster),
            prior_cc,
        )

        u_means = (raw_u_sum + self.reg_user * cltr_u[g_u]) / (raw_u_cnt + self.reg_user)
        i_means = (raw_i_sum + self.reg_item * cltr_i[h_i]) / (raw_i_cnt + self.reg_item)
        return cltr_u, cltr_i, cocltr, u_means, i_means

    def fit(self, ratings_df: pd.DataFrame) -> "HardCoClusteringRecommender":
        rng = np.random.default_rng(self.random_state)
        unique_users = np.sort(ratings_df["userId"].unique().astype(np.int64))
        unique_items = np.sort(ratings_df["movieId"].unique().astype(np.int64))
        self.user_to_idx_ = {int(u): idx for idx, u in enumerate(unique_users)}
        self.item_to_idx_ = {int(i): idx for idx, i in enumerate(unique_items)}

        nu, ni = len(unique_users), len(unique_items)
        k, l = self.n_cltr_u, self.n_cltr_i

        u_idx = ratings_df["userId"].map(self.user_to_idx_).to_numpy(dtype=np.int64)
        i_idx = ratings_df["movieId"].map(self.item_to_idx_).to_numpy(dtype=np.int64)
        r_vals = ratings_df["rating"].to_numpy(dtype=np.float64)
        self.global_mean_ = float(np.mean(r_vals))

        raw_u_sum = np.bincount(u_idx, weights=r_vals, minlength=nu)
        raw_u_cnt = np.bincount(u_idx, minlength=nu)
        raw_i_sum = np.bincount(i_idx, weights=r_vals, minlength=ni)
        raw_i_cnt = np.bincount(i_idx, minlength=ni)

        g_u = rng.integers(0, k, size=nu, dtype=np.int64)
        h_i = rng.integers(0, l, size=ni, dtype=np.int64)
        cltr_u, cltr_i, cocltr, u_means, i_means = self._recompute(
            u_idx, i_idx, r_vals, g_u, h_i, raw_u_sum, raw_u_cnt, raw_i_sum, raw_i_cnt
        )

        self.training_rmse_history_ = []
        for _ in range(self.n_epochs):
            prev_g, prev_h = g_u.copy(), h_i.copy()

            a_ui = r_vals - u_means[u_idx] - i_means[i_idx] + cltr_i[h_i[i_idx]]
            M = cocltr - cltr_u[:, None]
            Nu = np.zeros((nu, l)); Su = np.zeros((nu, l))
            np.add.at(Nu, (u_idx, h_i[i_idx]), 1.0)
            np.add.at(Su, (u_idx, h_i[i_idx]), a_ui)
            g_u = np.argmin(Nu @ (M ** 2).T - 2.0 * (Su @ M.T), axis=1)
            cltr_u, cltr_i, cocltr, u_means, i_means = self._recompute(
                u_idx, i_idx, r_vals, g_u, h_i, raw_u_sum, raw_u_cnt, raw_i_sum, raw_i_cnt
            )

            b_ui = r_vals - u_means[u_idx] - i_means[i_idx] + cltr_u[g_u[u_idx]]
            W = cocltr - cltr_i[None, :]
            Ni = np.zeros((ni, k)); Si = np.zeros((ni, k))
            np.add.at(Ni, (i_idx, g_u[u_idx]), 1.0)
            np.add.at(Si, (i_idx, g_u[u_idx]), b_ui)
            h_i = np.argmin(Ni @ (W ** 2) - 2.0 * (Si @ W), axis=1)
            cltr_u, cltr_i, cocltr, u_means, i_means = self._recompute(
                u_idx, i_idx, r_vals, g_u, h_i, raw_u_sum, raw_u_cnt, raw_i_sum, raw_i_cnt
            )

            ep_pred = cocltr[g_u[u_idx], h_i[i_idx]] + (u_means[u_idx] - cltr_u[g_u[u_idx]]) + (i_means[i_idx] - cltr_i[h_i[i_idx]])
            self.training_rmse_history_.append(float(np.sqrt(np.mean((r_vals - np.clip(ep_pred, *self.rating_scale)) ** 2))))
            if np.array_equal(g_u, prev_g) and np.array_equal(h_i, prev_h):
                break

        self.user_clusters_ = g_u
        self.item_clusters_ = h_i
        self.user_means_ = u_means
        self.item_means_ = i_means
        self.cltr_u_means_ = cltr_u
        self.cltr_i_means_ = cltr_i
        self.cocltr_means_ = cocltr
        return self

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        u_pos = np.array([self.user_to_idx_.get(int(u), -1) for u in df["userId"]], dtype=np.int64)
        i_pos = np.array([self.item_to_idx_.get(int(i), -1) for i in df["movieId"]], dtype=np.int64)
        preds = np.full(len(df), self.global_mean_, dtype=np.float64)

        both = (u_pos >= 0) & (i_pos >= 0)
        only_u = (u_pos >= 0) & (i_pos < 0)
        only_i = (u_pos < 0) & (i_pos >= 0)
        if np.any(both):
            up, ip = u_pos[both], i_pos[both]
            cu, ci = self.user_clusters_[up], self.item_clusters_[ip]
            preds[both] = (
                self.cocltr_means_[cu, ci]
                + (self.user_means_[up] - self.cltr_u_means_[cu])
                + (self.item_means_[ip] - self.cltr_i_means_[ci])
            )
        if np.any(only_u):
            preds[only_u] = self.user_means_[u_pos[only_u]]
        if np.any(only_i):
            preds[only_i] = self.item_means_[i_pos[only_i]]
        return np.clip(preds, self.rating_scale[0], self.rating_scale[1])


class SoftCoClusteringRecommender:
    """Model-Based Collaborative Filtering: Probabilistic Soft Co-Clustering.

    Extends Simultaneous User-Item Co-Clustering (George & Merugu, 2005;
    Banerjee et al., JMLR 2007) with:
    1. Regularized residual bias decomposition (eliminates double-counting between
       user generosity b_u and item quality b_i).
    2. Soft probabilistic cluster memberships P(c_u | u) and P(c_i | i) learned
       via alternating expected-SSE minimization with inverse temperature beta.
       Prevents hard-assignment overfitting on sparse items while capturing
       multi-faceted user tastes across clusters.
    3. Bayesian shrinkage reg_cocluster on the co-cluster interaction matrix
       Delta[c_u, c_i].

    Prediction formula:
        r_hat(u, i) = mu + b_u + b_i + sum_{c_u, c_i} P(c_u | u) * Delta[c_u, c_i] * P(c_i | i)
    """

    def __init__(
        self,
        n_cltr_u: int = 8,
        n_cltr_i: int = 8,
        n_epochs: int = 25,
        reg_user: float = 5.0,
        reg_item: float = 10.0,
        reg_cocluster: float = 35.0,
        beta: float = 0.6,
        n_bias_iter: int = 6,
        rating_scale: tuple[float, float] = (0.5, 5.0),
        random_state: int = 42,
    ) -> None:
        self.n_cltr_u = int(n_cltr_u)
        self.n_cltr_i = int(n_cltr_i)
        self.n_epochs = int(n_epochs)
        self.reg_user = float(reg_user)
        self.reg_item = float(reg_item)
        self.reg_cocluster = float(reg_cocluster)
        self.beta = float(beta)
        self.n_bias_iter = int(n_bias_iter)
        self.rating_scale = rating_scale
        self.random_state = int(random_state)

        # Fitted attributes
        self.global_mean_: float = 3.5
        self.user_to_idx_: dict[int, int] = {}
        self.idx_to_user_: np.ndarray = np.array([], dtype=np.int64)
        self.item_to_idx_: dict[int, int] = {}
        self.idx_to_item_: np.ndarray = np.array([], dtype=np.int64)

        self.user_bias_: np.ndarray = np.array([], dtype=np.float64)
        self.item_bias_: np.ndarray = np.array([], dtype=np.float64)
        self.user_counts_: np.ndarray = np.array([], dtype=np.int64)
        self.item_counts_: np.ndarray = np.array([], dtype=np.int64)
        self.user_means_raw_: np.ndarray = np.array([], dtype=np.float64)
        self.item_means_raw_: np.ndarray = np.array([], dtype=np.float64)

        self.P_u_: np.ndarray = np.array([], dtype=np.float64)  # shape (n_users, k)
        self.P_i_: np.ndarray = np.array([], dtype=np.float64)  # shape (n_items, l)
        self.Delta_: np.ndarray = np.array([], dtype=np.float64)  # shape (k, l) co-cluster interaction
        self.cocltr_means_: np.ndarray = np.array([], dtype=np.float64)  # raw mean rating per co-cluster
        self.cocltr_counts_: np.ndarray = np.array([], dtype=np.float64)

        self.user_clusters_: np.ndarray = np.array([], dtype=np.int64)  # primary argmax cluster
        self.item_clusters_: np.ndarray = np.array([], dtype=np.int64)  # primary argmax cluster
        self.cltr_u_means_: np.ndarray = np.array([], dtype=np.float64)
        self.cltr_i_means_: np.ndarray = np.array([], dtype=np.float64)

        self.training_rmse_history_: list[float] = []
        self.user_rated_items_: dict[int, set[int]] = {}

    def fit(self, ratings_df: pd.DataFrame) -> "SoftCoClusteringRecommender":
        """Train Soft Co-Clustering via regularized bias estimation + soft EM alternating updates."""
        rng = np.random.default_rng(self.random_state)

        unique_users = np.sort(ratings_df["userId"].unique().astype(np.int64))
        unique_items = np.sort(ratings_df["movieId"].unique().astype(np.int64))
        self.idx_to_user_ = unique_users
        self.idx_to_item_ = unique_items
        self.user_to_idx_ = {int(u): idx for idx, u in enumerate(unique_users)}
        self.item_to_idx_ = {int(i): idx for idx, i in enumerate(unique_items)}

        nu, ni = len(unique_users), len(unique_items)
        k, l = self.n_cltr_u, self.n_cltr_i

        u_idx = ratings_df["userId"].map(self.user_to_idx_).to_numpy(dtype=np.int64)
        i_idx = ratings_df["movieId"].map(self.item_to_idx_).to_numpy(dtype=np.int64)
        r = ratings_df["rating"].to_numpy(dtype=np.float64)
        mu = float(np.mean(r))
        self.global_mean_ = mu

        self.user_rated_items_ = (
            ratings_df.groupby("userId")["movieId"].apply(set).to_dict()
        )

        u_cnt = np.bincount(u_idx, minlength=nu)
        i_cnt = np.bincount(i_idx, minlength=ni)
        self.user_counts_ = u_cnt
        self.item_counts_ = i_cnt
        self.user_means_raw_ = np.bincount(u_idx, weights=r, minlength=nu) / np.maximum(u_cnt, 1)
        self.item_means_raw_ = np.bincount(i_idx, weights=r, minlength=ni) / np.maximum(i_cnt, 1)

        # Stage 1: Joint regularized additive biases (eliminates user/item double-counting)
        bu = np.zeros(nu, dtype=np.float64)
        bi = np.zeros(ni, dtype=np.float64)
        for _ in range(self.n_bias_iter):
            bi = np.bincount(i_idx, weights=r - mu - bu[u_idx], minlength=ni) / (i_cnt + self.reg_item)
            bu = np.bincount(u_idx, weights=r - mu - bi[i_idx], minlength=nu) / (u_cnt + self.reg_user)

        base_pred = mu + bu[u_idx] + bi[i_idx]
        e = r - base_pred  # User-Item interaction residuals

        # Stage 2: Symmetry-breaking initialization + Soft Bregman Co-Clustering EM
        g_init = rng.integers(0, k, size=nu, dtype=np.int64)
        h_init = rng.integers(0, l, size=ni, dtype=np.int64)
        P_u = np.eye(k, dtype=np.float64)[g_init]
        P_i = np.eye(l, dtype=np.float64)[h_init]

        def compute_delta(Pu: np.ndarray, Pi: np.ndarray) -> np.ndarray:
            Pu_r = Pu[u_idx]
            Pi_r = Pi[i_idx]
            num = (Pu_r * e[:, None]).T @ Pi_r
            den = Pu_r.T @ Pi_r
            return num / (den + self.reg_cocluster)

        Delta = compute_delta(P_u, P_i)

        # Record Epoch 0 (before co-cluster optimization) training RMSE
        self.training_rmse_history_ = [
            float(np.sqrt(np.mean((r - np.clip(base_pred, *self.rating_scale)) ** 2)))
        ]

        for ep in range(self.n_epochs):
            # Sharp annealing for first 2 warm-start iterations breaks symmetric saddle point
            beta_now = 5.0 if ep < 2 else self.beta

            # Update user soft memberships P(c_u | u)
            Pi_r = P_i[i_idx]
            Nu = np.zeros((nu, l), dtype=np.float64)
            Su = np.zeros((nu, l), dtype=np.float64)
            np.add.at(Nu, u_idx, Pi_r)
            np.add.at(Su, u_idx, Pi_r * e[:, None])
            cost_u = Nu @ (Delta ** 2).T - 2.0 * (Su @ Delta.T)
            logits_u = -beta_now * (cost_u - np.min(cost_u, axis=1, keepdims=True))
            exp_u = np.exp(np.clip(logits_u, -50.0, 0.0))
            P_u = exp_u / np.sum(exp_u, axis=1, keepdims=True)
            Delta = compute_delta(P_u, P_i)

            # Update item soft memberships P(c_i | i)
            Pu_r = P_u[u_idx]
            Ni = np.zeros((ni, k), dtype=np.float64)
            Si = np.zeros((ni, k), dtype=np.float64)
            np.add.at(Ni, i_idx, Pu_r)
            np.add.at(Si, i_idx, Pu_r * e[:, None])
            cost_i = Ni @ (Delta ** 2) - 2.0 * (Si @ Delta)
            logits_i = -beta_now * (cost_i - np.min(cost_i, axis=1, keepdims=True))
            exp_i = np.exp(np.clip(logits_i, -50.0, 0.0))
            P_i = exp_i / np.sum(exp_i, axis=1, keepdims=True)
            Delta = compute_delta(P_u, P_i)

            # Evaluate epoch training RMSE
            inter = np.sum((P_u[u_idx] @ Delta) * P_i[i_idx], axis=1)
            ep_pred = np.clip(base_pred + inter, *self.rating_scale)
            ep_rmse = float(np.sqrt(np.mean((r - ep_pred) ** 2)))
            self.training_rmse_history_.append(ep_rmse)

        self.user_bias_ = bu
        self.item_bias_ = bi
        self.P_u_ = P_u
        self.P_i_ = P_i
        self.Delta_ = Delta

        # Primary (highest-probability) cluster labels for interpretation & UI display
        self.user_clusters_ = np.argmax(P_u, axis=1)
        self.item_clusters_ = np.argmax(P_i, axis=1)

        # Compute soft-weighted cluster average ratings and co-cluster counts for analytics
        Pu_r = P_u[u_idx]
        Pi_r = P_i[i_idx]
        self.cocltr_counts_ = Pu_r.T @ Pi_r
        cc_r_sum = (Pu_r * r[:, None]).T @ Pi_r
        self.cocltr_means_ = (cc_r_sum + 5.0 * mu) / (self.cocltr_counts_ + 5.0)

        cu_sum = (Pu_r * r[:, None]).sum(axis=0)
        cu_cnt = Pu_r.sum(axis=0)
        self.cltr_u_means_ = np.where(cu_cnt > 0, cu_sum / np.maximum(cu_cnt, 1e-9), mu)

        ci_sum = (Pi_r * r[:, None]).sum(axis=0)
        ci_cnt = Pi_r.sum(axis=0)
        self.cltr_i_means_ = np.where(ci_cnt > 0, ci_sum / np.maximum(ci_cnt, 1e-9), mu)

        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict rating for a single (user_id, movie_id) pair."""
        u_pos = self.user_to_idx_.get(int(user_id))
        i_pos = self.item_to_idx_.get(int(movie_id))

        est = self.global_mean_
        if u_pos is not None:
            est += float(self.user_bias_[u_pos])
        if i_pos is not None:
            est += float(self.item_bias_[i_pos])
        if u_pos is not None and i_pos is not None:
            est += float(self.P_u_[u_pos] @ self.Delta_ @ self.P_i_[i_pos])

        return float(np.clip(est, self.rating_scale[0], self.rating_scale[1]))

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        """Vectorized batch prediction for a DataFrame with [userId, movieId]."""
        u_pos = np.array([self.user_to_idx_.get(int(u), -1) for u in df["userId"]], dtype=np.int64)
        i_pos = np.array([self.item_to_idx_.get(int(i), -1) for i in df["movieId"]], dtype=np.int64)

        preds = np.full(len(df), self.global_mean_, dtype=np.float64)
        m_u = u_pos >= 0
        m_i = i_pos >= 0
        both = m_u & m_i

        if np.any(m_u):
            preds[m_u] += self.user_bias_[u_pos[m_u]]
        if np.any(m_i):
            preds[m_i] += self.item_bias_[i_pos[m_i]]
        if np.any(both):
            preds[both] += np.sum(
                (self.P_u_[u_pos[both]] @ self.Delta_) * self.P_i_[i_pos[both]],
                axis=1,
            )
        return np.clip(preds, self.rating_scale[0], self.rating_scale[1])

    def get_user_cluster(self, user_id: int) -> int | None:
        """Return primary (highest probability) user cluster ID (0-indexed)."""
        u_pos = self.user_to_idx_.get(int(user_id))
        if u_pos is None:
            return None
        return int(self.user_clusters_[u_pos])

    def get_user_cluster_probs(self, user_id: int) -> np.ndarray | None:
        """Return soft cluster membership probability vector P(c_u | u)."""
        u_pos = self.user_to_idx_.get(int(user_id))
        if u_pos is None:
            return None
        return self.P_u_[u_pos].copy()

    def recommend_top_n(
        self,
        user_id: int,
        movies_df: pd.DataFrame,
        top_n: int = 10,
        min_item_ratings: int = 10,
        genre_filter: str | None = None,
    ) -> pd.DataFrame:
        """Generate Top-N unseen movie recommendations for an active user."""
        u_pos = self.user_to_idx_.get(int(user_id))
        if u_pos is None:
            raise ValueError(f"User ID {user_id} tidak ditemukan di dataset training.")

        p_u = self.P_u_[u_pos]  # shape (k,)
        u_interaction_per_item = self.P_i_ @ (p_u @ self.Delta_)  # shape (n_items,)
        all_scores = self.global_mean_ + self.user_bias_[u_pos] + self.item_bias_ + u_interaction_per_item
        all_scores = np.clip(all_scores, self.rating_scale[0], self.rating_scale[1])

        seen_items = self.user_rated_items_.get(int(user_id), set())
        primary_cu = int(self.user_clusters_[u_pos])

        cand_df = pd.DataFrame(
            {
                "movieId": self.idx_to_item_,
                "predicted_rating": all_scores,
                "cocluster_interaction": u_interaction_per_item,
                "item_cluster": self.item_clusters_,
                "item_rating_count": self.item_counts_,
                "item_mean_rating": self.item_means_raw_,
            }
        )

        # Exclude movies already rated by the active user
        cand_df = cand_df[~cand_df["movieId"].isin(seen_items)]

        # Minimum rating support filter to prevent noisy 1-rating movies
        if min_item_ratings > 1:
            filtered = cand_df[cand_df["item_rating_count"] >= min_item_ratings]
            if len(filtered) >= top_n:
                cand_df = filtered

        cand_df = cand_df.merge(
            movies_df[["movieId", "title", "genres", "year"]],
            on="movieId",
            how="left",
        )

        if genre_filter and genre_filter != "Semua Genre":
            cand_df = cand_df[
                cand_df["genres"].fillna("").str.contains(genre_filter, regex=False)
            ]

        cand_df = cand_df.sort_values(
            by=["predicted_rating", "cocluster_interaction", "item_rating_count"],
            ascending=[False, False, False],
        ).head(top_n)

        cand_df = cand_df.reset_index(drop=True)
        cand_df.insert(0, "rank", np.arange(1, len(cand_df) + 1))
        cand_df["user_cluster"] = primary_cu
        return cand_df

    def get_cluster_summary(self) -> dict[str, Any]:
        """Return structured summary of learned soft & primary clusters."""
        u_sizes = [int(np.sum(self.user_clusters_ == c)) for c in range(self.n_cltr_u)]
        i_sizes = [int(np.sum(self.item_clusters_ == c)) for c in range(self.n_cltr_i)]
        return {
            "n_cltr_u": self.n_cltr_u,
            "n_cltr_i": self.n_cltr_i,
            "beta": self.beta,
            "reg_user": self.reg_user,
            "reg_item": self.reg_item,
            "reg_cocluster": self.reg_cocluster,
            "user_cluster_sizes": u_sizes,
            "item_cluster_sizes": i_sizes,
            "user_cluster_means": [float(x) for x in self.cltr_u_means_],
            "item_cluster_means": [float(x) for x in self.cltr_i_means_],
            "cocluster_delta": self.Delta_.tolist(),
            "cocluster_means": self.cocltr_means_.tolist(),
            "cocluster_counts": self.cocltr_counts_.tolist(),
            "epochs_run": len(self.training_rmse_history_) - 1,
            "training_rmse_history": [float(x) for x in self.training_rmse_history_],
        }


# Default export alias
CoClusteringRecommender = SoftCoClusteringRecommender
