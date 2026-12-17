"""Build a self-contained Google Colab Notebook (.ipynb) for the SPR Group Assignment.

Generates:
    SPR_Soft_CoClustering_MovieLens.ipynb

Features:
- Complete group identity (IF-11-01, S1 Teknik Informatika) & Open-in-Colab badge
- Automatic dataset loader (uses local data/ml-latest-small if present, otherwise
  downloads ml-latest-small automatically in Google Colab without manual upload)
- Exploratory Data Analysis (stats + 2-panel rating & genre distribution figure)
- Complete Non-Matrix Factorization Model-Based CF implementation (Global Mean,
  User-Item Bias, Classic Hard Co-Clustering, and Probabilistic Soft Co-Clustering)
- 5-Fold Cross-Validation with 6 CV metrics (RMSE, MAE, P@10, R@10, F1@10, NDCG@10)
  + Non-CV System Metrics (Catalog Coverage@10 & Intra-List Genre Diversity)
- Convergence Curve, 8x8 Co-Cluster Affinity Heatmap, and Case Studies (User #1 & #414)
- Interactive RoALT-styled Dark UI directly inside Google Colab via ipywidgets + HTML!
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
OUT_NB = PROJECT_ROOT / "SPR_Soft_CoClustering_MovieLens.ipynb"


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def build_notebook() -> dict:
    cells = [
        # ======================================================================
        # HEADER & GROUP IDENTITY
        # ======================================================================
        md_cell(
            r"""
# Sistem Rekomendasi Film — Model-Based Collaborative Filtering (Probabilistic Soft Co-Clustering)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tedyy1/tugas-spr-coclustering/blob/main/SPR_Soft_CoClustering_MovieLens.ipynb)

**Tugas Kelompok — Mata Kuliah Sistem Pemberi Rekomendasi (SPR)**
- **Kelas / Program Studi:** IF-11-01 · S1 Teknik Informatika
- **Institusi:** Institut Teknologi Telkom Purwokerto (Telkom University Purwokerto)
- **Dosen Pengampu:** Yesy Diah Rosita (`yesy.diah@ittelkom-pwt.ac.id`)
- **Repository GitHub:** https://github.com/Tedyy1/tugas-spr-coclustering

### Anggota Kelompok
| No | Nama Lengkap | NIM |
| :-: | :--- | :---: |
| 1 | **Tedy Permana Putra** | `103112430157` |
| 2 | **Kevin Benediktus Purba** | `103112400171` |
| 3 | **Bayu Wandana** | `103112430159` |
| 4 | **Devi Rahmawati** | `103112400088` |

---

### Ringkasan Proyek
1. **Dataset:** MovieLens Latest Small (`ml-latest-small`) — 100.836 rating, 610 pengguna aktif, 9.742 film (9.724 film dirating), *sparsity* 98,30%.
2. **Metode Model-Based CF (Selain Matrix Factorization):** **Probabilistic Soft Co-Clustering** (*Simultaneous User-Item Clustering* berbasis George & Merugu, ICDM 2005 dan Banerjee et al., JMLR 2007) — **tanpa SVD, NMF, ataupun ALS**.
3. **Evaluasi 5-Fold Cross-Validation (6 Metrik CV + Non-CV):**
   - Metrik CV: **RMSE**, **MAE**, **Precision@10**, **Recall@10**, **F1-Score@10**, dan **NDCG@10** (threshold relevan $r \ge 3.5$).
   - Metrik Sistem Non-CV: **Catalog Coverage@10** dan **Intra-List Genre Diversity**.
4. **User Interface Interaktif:** Input **Active User ID (1–610)**, filter genre, pengaturan Top-N, tampilan daftar rekomendasi beserta uraian rumus prediksi ($\mu + b_u + b_i + \Delta$), serta profil riwayat *active user* langsung di dalam Google Colab!
"""
        ),

        # ======================================================================
        # SECTION 1: SETUP & AUTOMATIC DATASET LOADER
        # ======================================================================
        md_cell(
            r"""
## 1. Setup Pustaka & Pemuatan Dataset MovieLens (`ml-latest-small`)

Sel ini secara otomatis mendeteksi lokasi dataset:
- Jika folder lokal `data/ml-latest-small/` sudah tersedia, dataset langsung dimuat dari lokal.
- Jika dijalankan di **Google Colab**, dataset `ml-latest-small` akan diunduh otomatis dari repositori GitHub proyek (atau server resmi GroupLens sebagai cadangan), sehingga seluruh sel dapat langsung dijalankan melalui **Runtime → Run all** tanpa perlu upload manual.
"""
        ),
        code_cell(
            r"""
import os
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import HTML, display
from sklearn.model_selection import KFold

# Konfigurasi visualisasi grafik
plt.rcParams.update({
    "figure.facecolor": "#141416",
    "axes.facecolor": "#141416",
    "axes.edgecolor": "#323238",
    "axes.labelcolor": "#EDEDED",
    "text.color": "#EDEDED",
    "xtick.color": "#A1A1AA",
    "ytick.color": "#A1A1AA",
    "grid.color": "#27272C",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
})

# Deteksi / unduh otomatis dataset ml-latest-small
DATA_DIR = Path("data/ml-latest-small")
if not (DATA_DIR / "ratings.csv").exists():
    print("Dataset belum ditemukan di lokal. Mengunduh MovieLens ml-latest-small...")
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR.parent / "ml-latest-small.zip"
    url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR.parent)
    print(f"Dataset berhasil diekstrak ke: {DATA_DIR.resolve()}")
else:
    print(f"Dataset ditemukan di: {DATA_DIR.resolve()}")

# Pemuatan & pra-pemrosesan data
ratings_df = pd.read_csv(DATA_DIR / "ratings.csv").dropna(subset=["userId", "movieId", "rating"]).copy()
ratings_df["userId"] = ratings_df["userId"].astype(int)
ratings_df["movieId"] = ratings_df["movieId"].astype(int)
ratings_df["rating"] = ratings_df["rating"].astype(float)

# Deduplikasi jika ada pasangan (userId, movieId) ganda
if ratings_df.duplicated(subset=["userId", "movieId"]).any():
    ratings_df = (
        ratings_df.sort_values("timestamp")
        .drop_duplicates(subset=["userId", "movieId"], keep="last")
        .reset_index(drop=True)
    )

movies_df = pd.read_csv(DATA_DIR / "movies.csv")
movies_df["movieId"] = movies_df["movieId"].astype(int)
movies_df["year"] = movies_df["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype("Int64")
movies_df["genre_list"] = movies_df["genres"].fillna("(no genres listed)").str.split("|")

tags_df = pd.read_csv(DATA_DIR / "tags.csv")

print(f"ratings.csv : {len(ratings_df):,} baris | movies.csv : {len(movies_df):,} film | tags.csv : {len(tags_df):,} tag")
display(ratings_df.head(5))
display(movies_df[["movieId", "title", "genres", "year"]].head(5))
"""
        ),

        # ======================================================================
        # SECTION 2: EXPLORATORY DATA ANALYSIS (EDA)
        # ======================================================================
        md_cell(
            r"""
## 2. Eksplorasi Data (Exploratory Data Analysis)

Kita memeriksa statistik utama dataset MovieLens `ml-latest-small`, termasuk tingkat kekosongan matriks (*sparsity*), distribusi nilai rating (skala 0,5–5,0), serta distribusi 12 genre film terbanyak.
"""
        ),
        code_cell(
            r"""
n_ratings = len(ratings_df)
n_users = ratings_df["userId"].nunique()
n_movies_catalog = movies_df["movieId"].nunique()
n_movies_rated = ratings_df["movieId"].nunique()
sparsity_pct = (1.0 - n_ratings / (n_users * n_movies_rated)) * 100.0

user_cnts = ratings_df.groupby("userId").size()
movie_cnts = ratings_df.groupby("movieId").size()
rating_dist = ratings_df["rating"].value_counts().sort_index()
genre_counts = movies_df["genres"].str.split("|").explode()
genre_counts = genre_counts[genre_counts != "(no genres listed)"].value_counts()

eda_table = pd.DataFrame([
    ("Total Interaksi Rating", f"{n_ratings:,} baris"),
    ("Jumlah Pengguna Aktif (userId)", f"{n_users:,} pengguna (min {user_cnts.min()}, median {user_cnts.median():.1f}, max {user_cnts.max():,})"),
    ("Jumlah Film (movieId)", f"{n_movies_catalog:,} katalog ({n_movies_rated:,} film dirating; median {movie_cnts.median():.1f} votes/film)"),
    ("Rata-rata & Std Rating", f"{ratings_df['rating'].mean():.4f} ± {ratings_df['rating'].std():.4f} (skala 0.5 – 5.0)"),
    ("Tingkat Kekosongan (Sparsity)", f"{sparsity_pct:.2f}% (hanya {100 - sparsity_pct:.2f}% sel matriks terisi)"),
    ("Proporsi Rating Relevan (≥ 3.5)", f"{(ratings_df['rating'] >= 3.5).mean() * 100:.2f}%"),
], columns=["Karakteristik Dataset", "Nilai Statistik"])
display(eda_table)

# Visualisasi 2-panel EDA
from matplotlib.patches import Patch

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), dpi=130)

# Panel A: Distribusi Rating
ax = axes[0]
r_keys = rating_dist.index.to_numpy()
r_vals = rating_dist.to_numpy()
bar_cols = ["#52525B" if k < 3.5 else "#4ADE80" for k in r_keys]
bars = ax.bar([f"{k:.1f}" for k in r_keys], r_vals, color=bar_cols, width=0.68)
ax.set_title("Distribusi Rating Pengguna (ml-latest-small)", fontsize=12, fontweight="bold", pad=10)
ax.set_xlabel("Nilai Rating (Skala 0.5 – 5.0)")
ax.set_ylabel("Jumlah Rating")
ax.grid(axis="y", alpha=0.6)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
for b, v in zip(bars, r_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 450, f"{v:,}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
ax.set_ylim(0, r_vals.max() * 1.16)
ax.legend(
    handles=[Patch(facecolor="#4ADE80", label="Relevan (≥ 3.5)"), Patch(facecolor="#52525B", label="Kurang Relevan (< 3.5)")],
    facecolor="#1D1D21", edgecolor="#323238", fontsize=8.5, loc="upper left",
)

# Panel B: 12 Genre Terbanyak
ax2 = axes[1]
top12 = genre_counts.head(12)[::-1]
y_pos = np.arange(len(top12))
g_cols = ["#60A5FA" if i >= 9 else "#3B82F6" if i >= 5 else "#3F3F46" for i in range(len(top12))]
bars2 = ax2.barh(y_pos, top12.values, color=g_cols, height=0.68)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(top12.index, fontsize=9)
ax2.set_title("12 Genre Film Terbanyak dalam Katalog", fontsize=12, fontweight="bold", pad=10)
ax2.set_xlabel("Jumlah Film")
ax2.grid(axis="x", alpha=0.6)
ax2.set_axisbelow(True)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
for b, v in zip(bars2, top12.values):
    ax2.text(v + 55, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=8.2, fontweight="bold")
ax2.set_xlim(0, top12.values.max() * 1.16)

plt.tight_layout(pad=1.6)
plt.show()
"""
        ),

        # ======================================================================
        # SECTION 3: MODEL-BASED COLLABORATIVE FILTERING (NON-MF)
        # ======================================================================
        md_cell(
            r"""
## 3. Implementasi Model-Based Collaborative Filtering (Non-Matrix Factorization)

Metode utama yang diimplementasikan adalah **Probabilistic Soft Co-Clustering** (*Simultaneous User-Item Clustering* berbasis George & Merugu, ICDM 2005; Banerjee et al., JMLR 2007). Metode ini **tidak menggunakan Matrix Factorization** (bukan SVD/NMF/ALS), melainkan mempartisi pengguna ke dalam distribusi probabilitas $k$ klaster $P(c_u \mid u)$ dan film ke dalam $l$ klaster $P(c_i \mid i)$ secara simultan, lalu memodelkan afinitas antar-klaster melalui matriks blok $\Delta_{c_u, c_i}$:

$$\hat{r}_{ui} = \operatorname{clip}_{[0.5,\, 5.0]}\!\left(\mu + b_u + b_i + \sum_{c_u=1}^{k} \sum_{c_i=1}^{l} P(c_u \mid u) \, \Delta_{c_u, c_i} \, P(c_i \mid i)\right)$$

Sebagai pembanding ilmiah dalam eksperimen 5-Fold Cross-Validation, kita juga mengimplementasikan:
1. `GlobalMeanRecommender` (Baseline 1)
2. `BaselineBiasRecommender` (Baseline 2: $\mu + b_u + b_i$)
3. `HardCoClusteringRecommender` (Hard Co-Clustering klasik George & Merugu, 2005)
4. `SoftCoClusteringRecommender` (Probabilistic Soft Co-Clustering dengan dekomposisi bias teregularisasi & Soft EM vektorisasi NumPy)
"""
        ),
        code_cell(
            r"""
class GlobalMeanRecommender:
    '''Baseline 1: Prediksi rata-rata rating global.'''
    def __init__(self, rating_scale=(0.5, 5.0)):
        self.rating_scale = rating_scale
        self.global_mean_ = 3.5

    def fit(self, df: pd.DataFrame):
        self.global_mean_ = float(df["rating"].mean())
        return self

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.global_mean_, dtype=np.float64)


class BaselineBiasRecommender:
    '''Baseline 2: Dekomposisi bias aditif teregularisasi (mu + b_u + b_i).'''
    def __init__(self, reg_user=5.0, reg_item=10.0, n_bias_iter=6, rating_scale=(0.5, 5.0)):
        self.reg_user = float(reg_user)
        self.reg_item = float(reg_item)
        self.n_bias_iter = int(n_bias_iter)
        self.rating_scale = rating_scale

    def fit(self, df: pd.DataFrame):
        users = np.sort(df["userId"].unique().astype(np.int64))
        items = np.sort(df["movieId"].unique().astype(np.int64))
        u2i = {int(u): idx for idx, u in enumerate(users)}
        i2i = {int(i): idx for idx, i in enumerate(items)}
        u_idx = df["userId"].map(u2i).to_numpy(dtype=np.int64)
        i_idx = df["movieId"].map(i2i).to_numpy(dtype=np.int64)
        r = df["rating"].to_numpy(dtype=np.float64)

        mu = float(np.mean(r))
        self.global_mean_ = mu
        u_cnt = np.bincount(u_idx, minlength=len(users))
        i_cnt = np.bincount(i_idx, minlength=len(items))

        bu = np.zeros(len(users), dtype=np.float64)
        bi = np.zeros(len(items), dtype=np.float64)
        for _ in range(self.n_bias_iter):
            bi = np.bincount(i_idx, weights=r - mu - bu[u_idx], minlength=len(items)) / (i_cnt + self.reg_item)
            bu = np.bincount(u_idx, weights=r - mu - bi[i_idx], minlength=len(users)) / (u_cnt + self.reg_user)

        self.user_bias_ = {int(u): float(bu[idx]) for idx, u in enumerate(users)}
        self.item_bias_ = {int(i): float(bi[idx]) for idx, i in enumerate(items)}
        return self

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        bu = df["userId"].map(self.user_bias_).fillna(0.0).to_numpy(dtype=np.float64)
        bi = df["movieId"].map(self.item_bias_).fillna(0.0).to_numpy(dtype=np.float64)
        return np.clip(self.global_mean_ + bu + bi, self.rating_scale[0], self.rating_scale[1])


class HardCoClusteringRecommender:
    '''Hard Co-Clustering klasik (George & Merugu, ICDM 2005) — Non-MF.'''
    def __init__(self, n_cltr_u=3, n_cltr_i=3, n_epochs=25, rating_scale=(0.5, 5.0), random_state=42):
        self.n_cltr_u = int(n_cltr_u)
        self.n_cltr_i = int(n_cltr_i)
        self.n_epochs = int(n_epochs)
        self.rating_scale = rating_scale
        self.random_state = int(random_state)

    def _recompute(self, u_idx, i_idx, r, g_u, h_i, raw_u_sum, raw_u_cnt, raw_i_sum, raw_i_cnt):
        k, l, mu = self.n_cltr_u, self.n_cltr_i, self.global_mean_
        ru_c, ri_c = g_u[u_idx], h_i[i_idx]
        cu_cnt = np.bincount(ru_c, minlength=k)
        cltr_u = np.where(cu_cnt > 0, np.bincount(ru_c, weights=r, minlength=k) / np.maximum(cu_cnt, 1), mu)
        ci_cnt = np.bincount(ri_c, minlength=l)
        cltr_i = np.where(ci_cnt > 0, np.bincount(ri_c, weights=r, minlength=l) / np.maximum(ci_cnt, 1), mu)
        flat = ru_c * l + ri_c
        cc_cnt = np.bincount(flat, minlength=k * l).reshape(k, l)
        cc_sum = np.bincount(flat, weights=r, minlength=k * l).reshape(k, l)
        prior_cc = cltr_u[:, None] + cltr_i[None, :] - mu
        cocltr = np.where(cc_cnt > 0, cc_sum / np.maximum(cc_cnt, 1), prior_cc)
        u_means = raw_u_sum / np.maximum(raw_u_cnt, 1)
        i_means = raw_i_sum / np.maximum(raw_i_cnt, 1)
        return cltr_u, cltr_i, cocltr, u_means, i_means

    def fit(self, df: pd.DataFrame):
        rng = np.random.default_rng(self.random_state)
        users = np.sort(df["userId"].unique().astype(np.int64))
        items = np.sort(df["movieId"].unique().astype(np.int64))
        self.user_to_idx_ = {int(u): idx for idx, u in enumerate(users)}
        self.item_to_idx_ = {int(i): idx for idx, i in enumerate(items)}
        nu, ni, k, l = len(users), len(items), self.n_cltr_u, self.n_cltr_i

        u_idx = df["userId"].map(self.user_to_idx_).to_numpy(dtype=np.int64)
        i_idx = df["movieId"].map(self.item_to_idx_).to_numpy(dtype=np.int64)
        r = df["rating"].to_numpy(dtype=np.float64)
        self.global_mean_ = float(np.mean(r))

        raw_u_sum, raw_u_cnt = np.bincount(u_idx, weights=r, minlength=nu), np.bincount(u_idx, minlength=nu)
        raw_i_sum, raw_i_cnt = np.bincount(i_idx, weights=r, minlength=ni), np.bincount(i_idx, minlength=ni)
        g_u = rng.integers(0, k, size=nu, dtype=np.int64)
        h_i = rng.integers(0, l, size=ni, dtype=np.int64)
        cltr_u, cltr_i, cocltr, u_means, i_means = self._recompute(u_idx, i_idx, r, g_u, h_i, raw_u_sum, raw_u_cnt, raw_i_sum, raw_i_cnt)

        for _ in range(self.n_epochs):
            prev_g, prev_h = g_u.copy(), h_i.copy()
            a_ui = r - u_means[u_idx] - i_means[i_idx] + cltr_i[h_i[i_idx]]
            M = cocltr - cltr_u[:, None]
            Nu, Su = np.zeros((nu, l)), np.zeros((nu, l))
            np.add.at(Nu, (u_idx, h_i[i_idx]), 1.0)
            np.add.at(Su, (u_idx, h_i[i_idx]), a_ui)
            g_u = np.argmin(Nu @ (M ** 2).T - 2.0 * (Su @ M.T), axis=1)
            cltr_u, cltr_i, cocltr, u_means, i_means = self._recompute(u_idx, i_idx, r, g_u, h_i, raw_u_sum, raw_u_cnt, raw_i_sum, raw_i_cnt)

            b_ui = r - u_means[u_idx] - i_means[i_idx] + cltr_u[g_u[u_idx]]
            W = cocltr - cltr_i[None, :]
            Ni, Si = np.zeros((ni, k)), np.zeros((ni, k))
            np.add.at(Ni, (i_idx, g_u[u_idx]), 1.0)
            np.add.at(Si, (i_idx, g_u[u_idx]), b_ui)
            h_i = np.argmin(Ni @ (W ** 2) - 2.0 * (Si @ W), axis=1)
            cltr_u, cltr_i, cocltr, u_means, i_means = self._recompute(u_idx, i_idx, r, g_u, h_i, raw_u_sum, raw_u_cnt, raw_i_sum, raw_i_cnt)
            if np.array_equal(g_u, prev_g) and np.array_equal(h_i, prev_h):
                break

        self.user_clusters_, self.item_clusters_ = g_u, h_i
        self.user_means_, self.item_means_ = u_means, i_means
        self.cltr_u_means_, self.cltr_i_means_, self.cocltr_means_ = cltr_u, cltr_i, cocltr
        return self

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        u_pos = np.array([self.user_to_idx_.get(int(u), -1) for u in df["userId"]], dtype=np.int64)
        i_pos = np.array([self.item_to_idx_.get(int(i), -1) for i in df["movieId"]], dtype=np.int64)
        preds = np.full(len(df), self.global_mean_, dtype=np.float64)
        both, only_u, only_i = (u_pos >= 0) & (i_pos >= 0), (u_pos >= 0) & (i_pos < 0), (u_pos < 0) & (i_pos >= 0)
        if np.any(both):
            up, ip = u_pos[both], i_pos[both]
            cu, ci = self.user_clusters_[up], self.item_clusters_[ip]
            preds[both] = self.cocltr_means_[cu, ci] + (self.user_means_[up] - self.cltr_u_means_[cu]) + (self.item_means_[ip] - self.cltr_i_means_[ci])
        if np.any(only_u):
            preds[only_u] = self.user_means_[u_pos[only_u]]
        if np.any(only_i):
            preds[only_i] = self.item_means_[i_pos[only_i]]
        return np.clip(preds, self.rating_scale[0], self.rating_scale[1])


class SoftCoClusteringRecommender:
    '''Model Utama: Probabilistic Soft Co-Clustering (Non-Matrix Factorization).'''
    def __init__(
        self,
        n_cltr_u=8,
        n_cltr_i=8,
        n_epochs=25,
        reg_user=5.0,
        reg_item=10.0,
        reg_cocluster=35.0,
        beta=0.6,
        n_bias_iter=6,
        rating_scale=(0.5, 5.0),
        random_state=42,
    ):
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

    def fit(self, df: pd.DataFrame):
        rng = np.random.default_rng(self.random_state)
        users = np.sort(df["userId"].unique().astype(np.int64))
        items = np.sort(df["movieId"].unique().astype(np.int64))
        self.idx_to_user_, self.idx_to_item_ = users, items
        self.user_to_idx_ = {int(u): idx for idx, u in enumerate(users)}
        self.item_to_idx_ = {int(i): idx for idx, i in enumerate(items)}

        nu, ni, k, l = len(users), len(items), self.n_cltr_u, self.n_cltr_i
        u_idx = df["userId"].map(self.user_to_idx_).to_numpy(dtype=np.int64)
        i_idx = df["movieId"].map(self.item_to_idx_).to_numpy(dtype=np.int64)
        r = df["rating"].to_numpy(dtype=np.float64)
        mu = float(np.mean(r))
        self.global_mean_ = mu
        self.user_rated_items_ = df.groupby("userId")["movieId"].apply(set).to_dict()

        u_cnt = np.bincount(u_idx, minlength=nu)
        i_cnt = np.bincount(i_idx, minlength=ni)
        self.user_counts_, self.item_counts_ = u_cnt, i_cnt
        self.item_means_raw_ = np.bincount(i_idx, weights=r, minlength=ni) / np.maximum(i_cnt, 1)

        # Tahap 1: Estimasi bias aditif teregularisasi bergantian
        bu = np.zeros(nu, dtype=np.float64)
        bi = np.zeros(ni, dtype=np.float64)
        for _ in range(self.n_bias_iter):
            bi = np.bincount(i_idx, weights=r - mu - bu[u_idx], minlength=ni) / (i_cnt + self.reg_item)
            bu = np.bincount(u_idx, weights=r - mu - bi[i_idx], minlength=nu) / (u_cnt + self.reg_user)

        base_pred = mu + bu[u_idx] + bi[i_idx]
        e = r - base_pred  # Residual interaksi murni

        # Tahap 2: Warm-start pemecah simetri + Soft EM bergantian
        P_u = np.eye(k, dtype=np.float64)[rng.integers(0, k, size=nu)]
        P_i = np.eye(l, dtype=np.float64)[rng.integers(0, l, size=ni)]

        def compute_delta(Pu, Pi):
            Pu_r, Pi_r = Pu[u_idx], Pi[i_idx]
            return ((Pu_r * e[:, None]).T @ Pi_r) / (Pu_r.T @ Pi_r + self.reg_cocluster)

        Delta = compute_delta(P_u, P_i)
        self.training_rmse_history_ = [float(np.sqrt(np.mean((r - np.clip(base_pred, *self.rating_scale)) ** 2)))]

        for ep in range(self.n_epochs):
            beta_now = 5.0 if ep < 2 else self.beta

            # Update keanggotaan probabilistik klaster pengguna P(c_u | u)
            Pi_r = P_i[i_idx]
            Nu, Su = np.zeros((nu, l)), np.zeros((nu, l))
            np.add.at(Nu, u_idx, Pi_r)
            np.add.at(Su, u_idx, Pi_r * e[:, None])
            cost_u = Nu @ (Delta ** 2).T - 2.0 * (Su @ Delta.T)
            exp_u = np.exp(np.clip(-beta_now * (cost_u - np.min(cost_u, axis=1, keepdims=True)), -50.0, 0.0))
            P_u = exp_u / np.sum(exp_u, axis=1, keepdims=True)
            Delta = compute_delta(P_u, P_i)

            # Update keanggotaan probabilistik klaster film P(c_i | i)
            Pu_r = P_u[u_idx]
            Ni, Si = np.zeros((ni, k)), np.zeros((ni, k))
            np.add.at(Ni, i_idx, Pu_r)
            np.add.at(Si, i_idx, Pu_r * e[:, None])
            cost_i = Ni @ (Delta ** 2) - 2.0 * (Si @ Delta)
            exp_i = np.exp(np.clip(-beta_now * (cost_i - np.min(cost_i, axis=1, keepdims=True)), -50.0, 0.0))
            P_i = exp_i / np.sum(exp_i, axis=1, keepdims=True)
            Delta = compute_delta(P_u, P_i)

            inter = np.sum((P_u[u_idx] @ Delta) * P_i[i_idx], axis=1)
            ep_pred = np.clip(base_pred + inter, *self.rating_scale)
            self.training_rmse_history_.append(float(np.sqrt(np.mean((r - ep_pred) ** 2))))

        self.user_bias_, self.item_bias_ = bu, bi
        self.P_u_, self.P_i_, self.Delta_ = P_u, P_i, Delta
        self.user_clusters_ = np.argmax(P_u, axis=1)
        self.item_clusters_ = np.argmax(P_i, axis=1)
        return self

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        u_pos = np.array([self.user_to_idx_.get(int(u), -1) for u in df["userId"]], dtype=np.int64)
        i_pos = np.array([self.item_to_idx_.get(int(i), -1) for i in df["movieId"]], dtype=np.int64)
        preds = np.full(len(df), self.global_mean_, dtype=np.float64)
        m_u, m_i = u_pos >= 0, i_pos >= 0
        both = m_u & m_i
        if np.any(m_u):
            preds[m_u] += self.user_bias_[u_pos[m_u]]
        if np.any(m_i):
            preds[m_i] += self.item_bias_[i_pos[m_i]]
        if np.any(both):
            preds[both] += np.sum((self.P_u_[u_pos[both]] @ self.Delta_) * self.P_i_[i_pos[both]], axis=1)
        return np.clip(preds, self.rating_scale[0], self.rating_scale[1])

    def recommend_top_n(self, user_id: int, movies_df: pd.DataFrame, top_n=10, min_item_ratings=10, genre_filter=None) -> pd.DataFrame:
        u_pos = self.user_to_idx_.get(int(user_id))
        if u_pos is None:
            raise ValueError(f"User ID {user_id} tidak ditemukan (rentang valid: 1–610).")
        p_u = self.P_u_[u_pos]
        inter_all = self.P_i_ @ (p_u @ self.Delta_)
        scores = np.clip(self.global_mean_ + self.user_bias_[u_pos] + self.item_bias_ + inter_all, *self.rating_scale)

        seen = self.user_rated_items_.get(int(user_id), set())
        cand = pd.DataFrame({
            "movieId": self.idx_to_item_,
            "predicted_rating": scores,
            "cocluster_interaction": inter_all,
            "item_bias": self.item_bias_,
            "item_cluster": self.item_clusters_ + 1,
            "item_rating_count": self.item_counts_,
            "item_mean_rating": self.item_means_raw_,
        })
        cand = cand[~cand["movieId"].isin(seen)]
        if min_item_ratings > 1:
            flt = cand[cand["item_rating_count"] >= min_item_ratings]
            if len(flt) >= top_n:
                cand = flt
        cand = cand.merge(movies_df[["movieId", "title", "genres", "year"]], on="movieId", how="left")
        if genre_filter and genre_filter != "Semua Genre":
            cand = cand[cand["genres"].fillna("").str.contains(genre_filter, regex=False)]
        cand = cand.sort_values(["predicted_rating", "cocluster_interaction", "item_rating_count"], ascending=[False, False, False]).head(top_n).reset_index(drop=True)
        cand.insert(0, "rank", np.arange(1, len(cand) + 1))
        cand["user_cluster"] = int(self.user_clusters_[u_pos]) + 1
        return cand

print("Seluruh kelas model Collaborative Filtering (Non-MF) berhasil didefinisikan.")
"""
        ),

        # ======================================================================
        # SECTION 4: METRICS (6 CV METRICS + NON-CV COVERAGE & DIVERSITY)
        # ======================================================================
        md_cell(
            r"""
## 4. Implementasi Metrik Evaluasi (6 Metrik Cross-Validation + Metrik Katalog Non-CV)

Sesuai instruksi tugas (*minimal 3 metrik pengujian dengan cross validation*), kita mendefinisikan **6 metrik CV** sekaligus:
1. **RMSE** (*Root Mean Squared Error*)
2. **MAE** (*Mean Absolute Error*)
3. **Precision@10** (batas relevan $r \ge 3.5$)
4. **Recall@10**
5. **F1-Score@10**
6. **NDCG@10** (*Normalized Discounted Cumulative Gain* dengan relevansi bertingkat)

Serta **metrik sistem Non-CV** pada model final: **Catalog Coverage@10** dan **Intra-List Genre Diversity**.
"""
        ),
        code_cell(
            r"""
def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))

def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))

def compute_ranking_metrics(test_df: pd.DataFrame, y_pred: np.ndarray, k: int = 10, threshold: float = 3.5) -> dict:
    eval_df = pd.DataFrame({
        "userId": test_df["userId"].to_numpy(),
        "true": test_df["rating"].to_numpy(dtype=np.float64),
        "pred": np.asarray(y_pred, dtype=np.float64),
    })
    precs, recs, f1s, ndcgs = [], [], [], []
    for _, grp in eval_df.groupby("userId", sort=False):
        tr, pr = grp["true"].to_numpy(), grp["pred"].to_numpy()
        order = np.argsort(-pr, kind="mergesort")
        tr_s, pr_s = tr[order], pr[order]
        top_tr, top_pr = tr_s[:k], pr_s[:k]

        n_rel = int(np.sum(tr >= threshold))
        if n_rel > 0:
            rec_mask = top_pr >= threshold
            n_rec_k = int(np.sum(rec_mask))
            n_hit = int(np.sum((top_tr >= threshold) & rec_mask))
            p_u = (n_hit / n_rec_k) if n_rec_k > 0 else 0.0
            r_u = n_hit / n_rel
            f1_u = (2.0 * p_u * r_u / (p_u + r_u)) if (p_u + r_u) > 0 else 0.0
            precs.append(p_u); recs.append(r_u); f1s.append(f1_u)

        if len(tr) >= 2:
            m = min(k, len(tr))
            disc = np.log2(np.arange(2, m + 2, dtype=np.float64))
            dcg = float(np.sum(((2.0 ** top_tr[:m]) - 1.0) / disc))
            idcg = float(np.sum(((2.0 ** np.sort(tr)[::-1][:m]) - 1.0) / disc))
            if idcg > 0:
                ndcgs.append(dcg / idcg)

    return {
        f"precision_at_{k}": float(np.mean(precs)),
        f"recall_at_{k}": float(np.mean(recs)),
        f"f1_at_{k}": float(np.mean(f1s)),
        f"ndcg_at_{k}": float(np.mean(ndcgs)),
    }

def compute_catalog_coverage(model: SoftCoClusteringRecommender, movies_df: pd.DataFrame, top_n=10, min_item_ratings=10) -> dict:
    unique_recs, pred_ratings, genre_divs = set(), [], []
    eligible = int(np.sum(model.item_counts_ >= min_item_ratings))
    for uid in model.idx_to_user_:
        recs = model.recommend_top_n(int(uid), movies_df, top_n=top_n, min_item_ratings=min_item_ratings)
        unique_recs.update(recs["movieId"].astype(int).tolist())
        pred_ratings.extend(recs["predicted_rating"].tolist())
        gset = {g for gs in recs["genres"].dropna() for g in str(gs).split("|") if g and g != "(no genres listed)"}
        genre_divs.append(len(gset))
    return {
        "unique_recommended_items": len(unique_recs),
        "eligible_catalog_items": eligible,
        "eligible_coverage_pct": len(unique_recs) / max(eligible, 1) * 100.0,
        "mean_top_n_predicted_rating": float(np.mean(pred_ratings)),
        "mean_genre_diversity": float(np.mean(genre_divs)),
    }

def evaluate_cv(model_factory, ratings_df: pd.DataFrame, n_splits=5, k=10, threshold=3.5, random_state=42) -> dict:
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = []
    t0 = time.perf_counter()
    for fidx, (tr_idx, te_idx) in enumerate(kf.split(ratings_df), start=1):
        tr_df, te_df = ratings_df.iloc[tr_idx], ratings_df.iloc[te_idx]
        ts = time.perf_counter()
        mdl = model_factory(fidx).fit(tr_df)
        preds = mdl.predict_df(te_df)
        y_true = te_df["rating"].to_numpy(dtype=np.float64)
        rk = compute_ranking_metrics(te_df, preds, k=k, threshold=threshold)
        folds.append({
            "Fold": fidx, "Train": len(tr_df), "Test": len(te_df),
            "RMSE": rmse(y_true, preds), "MAE": mae(y_true, preds),
            "Precision@10": rk["precision_at_10"], "Recall@10": rk["recall_at_10"],
            "F1@10": rk["f1_at_10"], "NDCG@10": rk["ndcg_at_10"],
            "Waktu (dtk)": round(time.perf_counter() - ts, 2),
        })
    df_folds = pd.DataFrame(folds)
    summary = {col: (df_folds[col].mean(), df_folds[col].std(ddof=1)) for col in ["RMSE", "MAE", "Precision@10", "Recall@10", "F1@10", "NDCG@10"]}
    return {"folds_df": df_folds, "summary": summary, "total_sec": round(time.perf_counter() - t0, 2)}

print("Seluruh fungsi metrik & pipeline 5-Fold Cross-Validation siap digunakan.")
"""
        ),

        # ======================================================================
        # SECTION 5: 5-FOLD CROSS-VALIDATION & MODEL COMPARISON
        # ======================================================================
        md_cell(
            r"""
## 5. Pengujian 5-Fold Cross-Validation & Perbandingan 8 Konfigurasi Model

Kita membandingkan 8 konfigurasi model pada partisi 5-Fold CV yang identik (`KFold(n_splits=5, shuffle=True, random_state=42)`):
- Baseline 1: Global Mean
- Baseline 2: User-Item Bias
- Hard Co-Clustering klasik ($k=3, l=3$)
- Probabilistic Soft Co-Clustering dengan variasi ukuran klaster: $4\times4$, $5\times5$, $6\times6$, **$8\times8$**, dan $10\times10$ ($\beta = 0.6$).
"""
        ),
        code_cell(
            r"""
configs = [
    ("Baseline: Global Mean", "baseline", lambda f: GlobalMeanRecommender()),
    ("Baseline: User-Item Bias", "baseline", lambda f: BaselineBiasRecommender(reg_user=5.0, reg_item=10.0)),
    ("Hard Co-Clustering (3×3, Klasik)", "hard", lambda f: HardCoClusteringRecommender(3, 3, 25, random_state=42 + f)),
    ("Soft Co-Clustering (4×4, β=0.6)", "soft", lambda f: SoftCoClusteringRecommender(4, 4, 25, 5.0, 10.0, 25.0, 0.6, random_state=42 + f)),
    ("Soft Co-Clustering (5×5, β=0.6)", "soft", lambda f: SoftCoClusteringRecommender(5, 5, 25, 5.0, 10.0, 25.0, 0.6, random_state=42 + f)),
    ("Soft Co-Clustering (6×6, β=0.6)", "soft", lambda f: SoftCoClusteringRecommender(6, 6, 25, 5.0, 10.0, 30.0, 0.6, random_state=42 + f)),
    ("Soft Co-Clustering (8×8, β=0.6) ★", "soft", lambda f: SoftCoClusteringRecommender(8, 8, 25, 5.0, 10.0, 35.0, 0.6, random_state=42 + f)),
    ("Soft Co-Clustering (10×10, β=0.6)", "soft", lambda f: SoftCoClusteringRecommender(10, 10, 25, 5.0, 10.0, 40.0, 0.6, random_state=42 + f)),
]

exp_rows = []
cv_results = {}
for name, kind, factory in configs:
    res = evaluate_cv(factory, ratings_df, n_splits=5, k=10, threshold=3.5, random_state=42)
    cv_results[name] = res
    s = res["summary"]
    exp_rows.append({
        "Model / Konfigurasi": name,
        "Tipe": kind,
        "RMSE": s["RMSE"][0],
        "RMSE_std": s["RMSE"][1],
        "MAE": s["MAE"][0],
        "Precision@10": s["Precision@10"][0],
        "Recall@10": s["Recall@10"][0],
        "F1@10": s["F1@10"][0],
        "NDCG@10": s["NDCG@10"][0],
        "Total 5-Fold (dtk)": res["total_sec"],
    })

comp_df = pd.DataFrame(exp_rows)
print("=== RINGKASAN PERBANDINGAN 8 MODEL (5-FOLD CROSS-VALIDATION) ===")
display(comp_df.drop(columns=["Tipe", "RMSE_std"]).style.format({
    "RMSE": "{:.4f}", "MAE": "{:.4f}", "Precision@10": "{:.4f}",
    "Recall@10": "{:.4f}", "F1@10": "{:.4f}", "NDCG@10": "{:.4f}", "Total 5-Fold (dtk)": "{:.2f}"
}))

best_name = "Soft Co-Clustering (8×8, β=0.6) ★"
best_folds_df = cv_results[best_name]["folds_df"]
print(f"\n=== DETAIL PER FOLD MODEL TERBAIK: {best_name} ===")
display(best_folds_df.style.format({
    "Train": "{:,}", "Test": "{:,}", "RMSE": "{:.4f}", "MAE": "{:.4f}",
    "Precision@10": "{:.4f}", "Recall@10": "{:.4f}", "F1@10": "{:.4f}", "NDCG@10": "{:.4f}", "Waktu (dtk)": "{:.2f}"
}))
"""
        ),
        code_cell(
            r"""
# Visualisasi: (Kiri) Stabilitas 5-Fold CV Model Terbaik | (Kanan) Perbandingan RMSE 8 Model
fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), dpi=130)

# Panel A: 5-Fold CV Stability
ax = axes[0]
flbls = [f"Fold {f}" for f in best_folds_df["Fold"]]
for col, clr, mk in [
    ("RMSE", "#FB923C", "o"), ("NDCG@10", "#4ADE80", "s"),
    ("Precision@10", "#60A5FA", "^"), ("MAE", "#C084FC", "D"), ("Recall@10", "#F87171", "v")
]:
    vals = best_folds_df[col].to_numpy()
    ax.plot(flbls, vals, marker=mk, linewidth=2.2, markersize=6, color=clr, label=f"{col} (μ={vals.mean():.4f})")
ax.set_ylim(0.46, 0.94)
ax.set_title("Stabilitas 5-Fold CV — Soft Co-Clustering (8×8)", fontsize=11.5, fontweight="bold", pad=10)
ax.set_ylabel("Nilai Metrik")
ax.grid(True, alpha=0.55)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(facecolor="#1D1D21", edgecolor="#323238", fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)

# Panel B: Model RMSE Comparison
ax2 = axes[1]
y_pos = np.arange(len(comp_df))
b_cols = [
    "#4ADE80" if "8×8" in r["Model / Konfigurasi"]
    else "#F87171" if r["Tipe"] == "baseline"
    else "#FB923C" if r["Tipe"] == "hard"
    else "#60A5FA"
    for _, r in comp_df.iterrows()
]
bars = ax2.barh(y_pos, comp_df["RMSE"], color=b_cols, height=0.62)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(comp_df["Model / Konfigurasi"], fontsize=8.8)
ax2.invert_yaxis()
ax2.set_xlim(0.78, 1.09)
ax2.set_title("Perbandingan RMSE 8 Model (Lebih Rendah = Baik)", fontsize=11.5, fontweight="bold", pad=10)
ax2.set_xlabel("Mean 5-Fold CV RMSE")
ax2.grid(axis="x", alpha=0.55)
ax2.set_axisbelow(True)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
for b, v in zip(bars, comp_df["RMSE"]):
    ax2.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.3, fontweight="bold")

plt.tight_layout(pad=1.6)
plt.show()
"""
        ),

        # ======================================================================
        # SECTION 6: FINAL MODEL, CONVERGENCE, HEATMAP & NON-CV METRICS
        # ======================================================================
        md_cell(
            r"""
## 6. Pelatihan Model Final, Kurva Konvergensi, Heatmap Co-Cluster 8×8 & Metrik Non-CV

Model terbaik **Probabilistic Soft Co-Clustering ($k=8, l=8, \beta=0.6$)** dilatih pada 100% dataset (`100.836` rating), kemudian kita visualisasikan:
1. **Kurva Konvergensi Training RMSE** selama 25 epoch (transisi *warm-start* → *Soft EM*).
2. **Heatmap Matriks Afinitas Interaksi $\Delta$ ($8 \times 8$)** yang memperlihatkan segmentasi selera antar komunitas pengguna dan kelompok film.
3. **Metrik Sistem Non-Cross-Validation**: *Catalog Coverage@10* & *Intra-List Genre Diversity* lintas seluruh 610 pengguna aktif.
"""
        ),
        code_cell(
            r"""
final_model = SoftCoClusteringRecommender(
    n_cltr_u=8, n_cltr_i=8, n_epochs=25,
    reg_user=5.0, reg_item=10.0, reg_cocluster=35.0,
    beta=0.6, random_state=42
).fit(ratings_df)

non_cv = compute_catalog_coverage(final_model, movies_df, top_n=10, min_item_ratings=10)
print("=== METRIK SISTEM NON-CROSS-VALIDATION (MODEL FINAL TOP-10) ===")
print(f"• Unique Items Recommended : {non_cv['unique_recommended_items']} film ({non_cv['eligible_coverage_pct']:.2f}% dari {non_cv['eligible_catalog_items']:,} film eligible ≥ 10 votes)")
print(f"• Rata-rata Prediksi Top-10: ★ {non_cv['mean_top_n_predicted_rating']:.3f}")
print(f"• Intra-List Genre Diversity: {non_cv['mean_genre_diversity']:.2f} genre unik per pengguna")

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=130, gridspec_kw={"width_ratios": [1.0, 1.25]})

# Panel A: Convergence Curve
ax = axes[0]
hist = final_model.training_rmse_history_
eps = list(range(len(hist)))
ax.axvline(2.5, color="#FB923C", linestyle=":", linewidth=1.4)
ax.text(2.8, min(hist) + 0.002, "Warm-Start → Soft EM (β=0.6)", fontsize=8.2, color="#FB923C", fontweight="bold")
ax.plot(eps, hist, marker="o", markersize=4.5, linewidth=2.2, color="#4ADE80", markerfacecolor="#141416", markeredgewidth=1.6)
ax.fill_between(eps, hist, min(hist) - 0.005, color="#4ADE80", alpha=0.10)
ax.set_title("Kurva Konvergensi Training RMSE (25 Epoch)", fontsize=11.5, fontweight="bold", pad=10)
ax.set_xlabel("Iterasi / Epoch")
ax.set_ylabel("Training RMSE")
ax.grid(True, alpha=0.55)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Panel B: 8x8 Co-Cluster Affinity Heatmap
ax2 = axes[1]
u_sizes = [int(np.sum(final_model.user_clusters_ == c)) for c in range(8)]
i_sizes = [int(np.sum(final_model.item_clusters_ == c)) for c in range(8)]
cmap = sns.diverging_palette(10, 145, s=75, l=48, center="dark", as_cmap=True)
sns.heatmap(
    final_model.Delta_,
    annot=True, fmt="+.2f", cmap=cmap, center=0.0, vmin=-1.05, vmax=0.65,
    xticklabels=[f"I-Cl.{c+1}\n({i_sizes[c]})" for c in range(8)],
    yticklabels=[f"U-Cl.{c+1} ({u_sizes[c]})" for c in range(8)],
    linewidths=1.0, linecolor="#141416",
    cbar_kws={"label": "Afinitas Interaksi Δ"},
    annot_kws={"size": 8.3, "weight": "bold", "color": "#FFFFFF"},
    ax=ax2,
)
ax2.set_title("Heatmap Matriks Afinitas Co-Cluster Δ (8×8)", fontsize=11.5, fontweight="bold", pad=10)
plt.yticks(rotation=0)

plt.tight_layout(pad=1.6)
plt.show()
"""
        ),

        # ======================================================================
        # SECTION 7: CASE STUDIES (USER #1 & USER #414)
        # ======================================================================
        md_cell(
            r"""
## 7. Studi Kasus Kualitatif Active User (`User #1` & `User #414`)

Kita memeriksa relevansi rekomendasi secara kualitatif pada dua *active user* dengan profil berbeda:
- **User #1** (User Cluster 7, 232 film dinilai, rata-rata rating 4,37)
- **User #414** (User Cluster 5, pengguna teraktif dengan 2.698 film dinilai — menyukai *Seven Samurai (1954)* ★ 5.0 dan mendapatkan rekomendasi klasik berkualitas termasuk *Yojimbo (1961)* secara otomatis tanpa data sutradara!)
"""
        ),
        code_cell(
            r"""
for uid in [1, 414]:
    u_pos = final_model.user_to_idx_[uid]
    u_cl = int(final_model.user_clusters_[u_pos]) + 1
    u_prob = float(np.max(final_model.P_u_[u_pos]) * 100.0)
    hist = ratings_df[ratings_df["userId"] == uid].merge(movies_df[["movieId", "title", "genres"]], on="movieId").sort_values(["rating", "timestamp"], ascending=[False, False])
    recs = final_model.recommend_top_n(uid, movies_df, top_n=8, min_item_ratings=10)

    print("=" * 88)
    print(f"ACTIVE USER #{uid} | User Cluster {u_cl} ({u_prob:.1f}%) | Total Rated: {len(hist)} | Avg Rating: ★ {hist['rating'].mean():.2f}")
    print("Top-3 Riwayat Favorit:", ", ".join(f"{r.title} (★{r.rating:.1f})" for r in hist.head(3).itertuples()))
    print("-" * 88)
    display(recs[["rank", "title", "genres", "item_cluster", "predicted_rating", "cocluster_interaction", "item_rating_count"]].rename(columns={
        "rank": "Rank", "title": "Judul Film", "genres": "Genre", "item_cluster": "Item Cl.",
        "predicted_rating": "Prediksi ★", "cocluster_interaction": "Afinitas Δ", "item_rating_count": "Votes"
    }).style.format({"Prediksi ★": "{:.3f}", "Afinitas Δ": "{:+.3f}"}))
"""
        ),

        # ======================================================================
        # SECTION 8: INTERACTIVE ROALT-STYLED UI DIRECTLY INSIDE GOOGLE COLAB!
        # ======================================================================
        md_cell(
            r"""
## 8. User Interface Interaktif (Input Active User ID & Top-N Rekomendasi)

Sel berikut menyajikan **User Interface interaktif langsung di dalam Google Colab** menggunakan `ipywidgets` dengan kartu tampilan gelap bergaya **RoALT** (`#0A0A0A` / `#141416`, badge klaster, skor afinitas $\Delta$, uraian rumus prediksi $\mu + b_u + b_i + \Delta$, serta riwayat film favorit *active user*).

> **Cara Menggunakan:** Ubah **Active User ID (1–610)**, klik tombol cepat (`#1`, `#42`, `#414`, `Random`), pilih **Filter Genre**, atau atur **Top-N** — daftar rekomendasi akan langsung diperbarui secara *real-time*!
"""
        ),
        code_cell(
            r"""
import html as _html
import random
import ipywidgets as widgets

all_genres = ["Semua Genre"] + sorted({
    g for gs in movies_df["genres"].dropna() for g in str(gs).split("|") if g and g != "(no genres listed)"
})

def render_roalt_card_html(user_id: int, top_n: int = 10, genre: str = "Semua Genre", min_votes: int = 10) -> str:
    u_pos = final_model.user_to_idx_[user_id]
    u_cl = int(final_model.user_clusters_[u_pos]) + 1
    u_prob = float(np.max(final_model.P_u_[u_pos]) * 100.0)
    u_bias = float(final_model.user_bias_[u_pos])

    hist = (
        ratings_df[ratings_df["userId"] == user_id]
        .merge(movies_df[["movieId", "title", "genres"]], on="movieId")
        .sort_values(["rating", "timestamp"], ascending=[False, False])
    )
    recs = final_model.recommend_top_n(user_id, movies_df, top_n=top_n, min_item_ratings=min_votes, genre_filter=genre)

    rows_html = ""
    for r in recs.itertuples():
        pct = min(100.0, max(0.0, (r.predicted_rating / 5.0) * 100.0))
        d_col = "#4ADE80" if r.cocluster_interaction >= 0.05 else "#A1A1AA"
        rank_bg = "#F5F5F5" if r.rank <= 3 else "#222226"
        rank_fg = "#0A0A0A" if r.rank <= 3 else "#EDEDED"
        pills = "".join(
            f'<span style="background:#222226;color:#B0B0B8;padding:2px 7px;border-radius:999px;font-size:11px;margin-right:4px;">{_html.escape(g)}</span>'
            for g in str(r.genres).split("|")[:3] if g != "(no genres listed)"
        )
        rows_html += f'''
        <div style="display:flex;align-items:center;justify-content:space-between;padding:10px 12px;border-top:1px solid rgba(255,255,255,0.08);gap:12px;">
          <div style="display:flex;align-items:center;gap:12px;min-width:0;">
            <span style="display:inline-flex;align-items:center;justify-content:center;width:28px;height:28px;border-radius:8px;background:{rank_bg};color:{rank_fg};font-family:monospace;font-weight:700;font-size:12px;flex:none;">#{r.rank}</span>
            <div style="min-width:0;">
              <div style="font-weight:600;color:#EDEDED;font-size:13.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{_html.escape(str(r.title))}</div>
              <div style="margin-top:4px;">{pills}</div>
            </div>
          </div>
          <div style="display:flex;align-items:center;gap:10px;flex:none;">
            <span style="background:rgba(96,165,250,0.14);color:#60A5FA;padding:2px 8px;border-radius:999px;font-family:monospace;font-size:11px;">Item Cl. {r.item_cluster}</span>
            <span style="background:rgba(74,222,128,0.12);color:{d_col};padding:2px 8px;border-radius:999px;font-family:monospace;font-size:11px;">Δ {r.cocluster_interaction:+.2f}</span>
            <div style="text-align:right;min-width:96px;">
              <div style="font-family:monospace;font-weight:700;color:#4ADE80;font-size:14px;">★ {r.predicted_rating:.2f}</div>
              <div style="background:#26262C;height:4px;border-radius:999px;overflow:hidden;margin-top:3px;"><div style="width:{pct:.1f}%;height:100%;background:#4ADE80;"></div></div>
            </div>
          </div>
        </div>'''

    # Formula breakdown for #1 movie
    fb_html = ""
    if len(recs) > 0:
        r0 = recs.iloc[0]
        fb_html = f'''
        <div style="margin-top:12px;padding:10px 14px;border-radius:10px;background:#1C1C20;border:1px solid rgba(255,255,255,0.08);font-family:monospace;font-size:12px;color:#D4D4D8;">
          <span style="color:#82828D;">Rumus Prediksi #1 ({_html.escape(str(r0['title']))}):</span><br>
          μ ({final_model.global_mean_:.3f}) + b_u ({u_bias:+.3f}) + b_i ({r0['item_bias']:+.3f}) + Δ ({r0['cocluster_interaction']:+.3f})
          = <strong style="color:#4ADE80;">★ {r0['predicted_rating']:.3f}</strong>
        </div>'''

    hist_html = "".join(
        f'<div style="display:flex;justify-content:space-between;padding:6px 0;border-top:1px solid rgba(255,255,255,0.07);font-size:12px;"><span style="color:#D4D4D8;">{_html.escape(str(h.title))}</span><span style="color:#4ADE80;font-family:monospace;font-weight:700;">★ {h.rating:.1f}</span></div>'
        for h in hist.head(6).itertuples()
    )

    return f'''
    <div style="background:#0A0A0A;color:#EDEDED;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;padding:18px;border-radius:16px;border:1px solid rgba(255,255,255,0.10);max-width:1050px;">
      <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
        <div>
          <span style="background:#F5F5F5;color:#0A0A0A;padding:3px 10px;border-radius:999px;font-weight:700;font-size:11.5px;margin-right:8px;">SPR·Rec</span>
          <span style="font-size:17px;font-weight:700;">Top-{len(recs)} Rekomendasi untuk Active User #{user_id}</span>
        </div>
        <div style="display:flex;gap:8px;font-family:monospace;font-size:11.5px;">
          <span style="background:rgba(74,222,128,0.14);color:#4ADE80;padding:4px 10px;border-radius:999px;">● User Cluster {u_cl} ({u_prob:.1f}%)</span>
          <span style="background:#19191D;color:#B0B0B8;padding:4px 10px;border-radius:999px;border:1px solid rgba(255,255,255,0.08);">{len(hist)} rated · Avg ★ {hist['rating'].mean():.2f}</span>
        </div>
      </div>

      <div style="display:grid;grid-template-columns:1.65fr 1fr;gap:14px;align-items:start;">
        <div style="background:#141416;border-radius:12px;border:1px solid rgba(255,255,255,0.08);overflow:hidden;">
          <div style="padding:10px 14px;font-size:12px;font-weight:600;color:#A1A1AA;background:#18181B;">Daftar Rekomendasi — Soft Co-Clustering (8×8, β=0.6)</div>
          {rows_html or '<div style="padding:20px;color:#82828D;">Tidak ada film yang cocok dengan filter.</div>'}
          <div style="padding:0 12px 12px;">{fb_html}</div>
        </div>

        <div style="background:#141416;border-radius:12px;border:1px solid rgba(255,255,255,0.08);padding:14px;">
          <div style="font-size:12px;font-weight:700;color:#A1A1AA;text-transform:uppercase;letter-spacing:0.04em;margin-bottom:8px;">Riwayat Film Favorit User #{user_id}</div>
          {hist_html}
        </div>
      </div>
    </div>'''

# Kontrol interaktif ipywidgets (berfungsi penuh di Google Colab & Jupyter)
w_uid = widgets.BoundedIntText(value=1, min=1, max=610, step=1, description="User ID:", layout=widgets.Layout(width="180px"))
w_topn = widgets.IntSlider(value=10, min=5, max=20, step=1, description="Top-N:", layout=widgets.Layout(width="240px"))
w_genre = widgets.Dropdown(options=all_genres, value="Semua Genre", description="Genre:", layout=widgets.Layout(width="240px"))
w_minv = widgets.IntSlider(value=10, min=1, max=50, step=1, description="Min Votes:", layout=widgets.Layout(width="240px"))

btn_u1 = widgets.Button(description="User #1", layout=widgets.Layout(width="85px"))
btn_u42 = widgets.Button(description="User #42", layout=widgets.Layout(width="85px"))
btn_u414 = widgets.Button(description="User #414", layout=widgets.Layout(width="90px"))
btn_rand = widgets.Button(description="🎲 Random", button_style="info", layout=widgets.Layout(width="100px"))

out_ui = widgets.Output()

def _refresh(*_):
    with out_ui:
        out_ui.clear_output(wait=True)
        display(HTML(render_roalt_card_html(w_uid.value, w_topn.value, w_genre.value, w_minv.value)))

btn_u1.on_click(lambda _: setattr(w_uid, "value", 1))
btn_u42.on_click(lambda _: setattr(w_uid, "value", 42))
btn_u414.on_click(lambda _: setattr(w_uid, "value", 414))
btn_rand.on_click(lambda _: setattr(w_uid, "value", random.randint(1, 610)))

for w in (w_uid, w_topn, w_genre, w_minv):
    w.observe(_refresh, names="value")

display(widgets.VBox([
    widgets.HBox([w_uid, btn_u1, btn_u42, btn_u414, btn_rand]),
    widgets.HBox([w_topn, w_genre, w_minv]),
    out_ui,
]))
_refresh()
"""
        ),
        code_cell(
            r"""
# Pratinjau statis kartu rekomendasi bergaya RoALT (Active User #1 & #414) agar langsung terlihat di GitHub/Colab
display(HTML(render_roalt_card_html(414, 10, "Semua Genre", 10)))
"""
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "name": "SPR_Soft_CoClustering_MovieLens.ipynb",
                "provenance": [],
                "include_colab_link": True,
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
        },
        "cells": cells,
    }


def main() -> None:
    nb = build_notebook()
    OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Built notebook -> {OUT_NB} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
