# Sistem Rekomendasi Film — Model-Based Collaborative Filtering (Soft Co-Clustering)

Proyek ini merupakan implementasi **Model-Based Recommender System (Non-Matrix Factorization)** menggunakan algoritma **Probabilistic Soft Co-Clustering** (*Simultaneous User-Item Clustering* berbasis George & Merugu, 2005 dan Banerjee et al., 2007) pada dataset **MovieLens `ml-latest-small`** (100.836 rating, 610 pengguna, 9.742 film).

## Fitur Utama

1. **Model-Based Collaborative Filtering (Non-Matrix Factorization)**
   - Implementasi lengkap *from scratch* dengan NumPy/SciPy tanpa menggunakan Matrix Factorization (SVD/NMF/ALS).
   - Mencakup **Hard Co-Clustering** klasik (George & Merugu, 2005) dan **Probabilistic Soft Co-Clustering** dengan dekomposisi bias teregularisasi serta keanggotaan klaster probabilistik $P(c_u \mid u)$ dan $P(c_i \mid i)$.
   - Dilengkapi pembanding **Baseline Global Mean** dan **Baseline User-Item Bias**.
2. **Evaluasi 5-Fold Cross-Validation dengan 6 Metrik + Metrik Katalog Non-CV**
   - Metrik Cross-Validation (5-Fold): **RMSE**, **MAE**, **Precision@10**, **Recall@10**, **F1-Score@10**, dan **NDCG@10**.
   - Metrik Sistem Non-CV: **Catalog Coverage@10** dan **Intra-List Genre Diversity**.
3. **User Interface Interaktif Bergaya RoALT (Starlette + Uvicorn)**
   - Desain monokrom gelap (`#0a0a0a` / `#111111`, lengkap dengan *Dark/Light Theme Toggle*), **Floating Dynamic Island** di *titlebar*, **Telemetry Strip**, **Colored-Dot Filter Chips**, dan **Master-Detail Inspector**.
   - **Halaman `Recommend`**: Input **Active User ID** (1–610), jumlah rekomendasi (**Top-N**), filter genre, batas minimum dukungan rating, daftar film rekomendasi + afinitas co-cluster ($\Delta$) + **dekomposisi rumus prediksi** ($\mu + b_u + b_i + \Delta$), serta *Active User Inspector* (`Overview`, `History`, `Clusters`).
   - **Halaman `Users`**: Direktori 610 pengguna dengan pencarian `Ctrl+F` dan filter 8 klaster.
   - **Halaman `Evaluation` & `Clusters`**: Dasbor 5-Fold Cross-Validation dan matriks afinitas co-cluster 8×8 interaktif.
4. **Generator Laporan PDF Otomatis**
   - Laporan lengkap siap kumpul dalam format PDF di [report/Laporan_Tugas_SPR_CoClustering.pdf](report/Laporan_Tugas_SPR_CoClustering.pdf).
   - Identitas kelompok dan link *source code* dapat diubah kapan saja melalui [report_config.json](report_config.json) lalu di-render ulang dengan satu perintah.

---

## Struktur Direktori

```text
Tugas Kelompok SPR/
├── app.py                        # Backend API & Server Web (Starlette + Uvicorn)
├── ui/                           # Frontend Antarmuka Bergaya RoALT
│   ├── index.html                # Struktur Dynamic Island & 4 Halaman Utama
│   ├── styles.css                # Token Desain RoALT (Dark/Light Monochrome)
│   └── app.js                    # Kontroler Interaktif, SVG Charts & Heatmap 8×8
├── capture_screenshots.py        # Skrip otomatis pengambil screenshot UI
├── generate_report.py            # Skrip pembuat laporan HTML & PDF
├── report_config.json            # Konfigurasi Nama Kelompok, Anggota, & Link Source Code
├── requirements.txt              # Daftar pustaka Python
├── data/
│   └── ml-latest-small/          # Dataset MovieLens (ratings.csv, movies.csv, tags.csv, links.csv)
├── src/
│   ├── data_loader.py            # Pemuatan & statistik eksploratif dataset
│   ├── coclustering.py           # Model Soft & Hard Co-Clustering + Baselines
│   ├── metrics.py                # RMSE, MAE, Precision@K, Recall@K, F1@K, NDCG@K, Coverage
│   └── evaluate.py               # Pipeline 5-Fold CV, tuning klaster, simpan model & grafik
├── outputs/
│   ├── metrics_summary.json      # Ringkasan angka hasil evaluasi
│   ├── models/                   # Model terlatih (.pkl)
│   ├── charts/                   # Grafik evaluasi 300 DPI (.png)
│   └── screenshots/              # Screenshot UI Streamlit aktual (.png)
└── report/
    ├── Laporan_Tugas_SPR_CoClustering.html
    └── Laporan_Tugas_SPR_CoClustering.pdf
```

---

## Cara Menjalankan

### 1. Instalasi Dependensi
Jika menggunakan `uv` (direkomendasikan) atau `pip`:

```powershell
# Opsi A: Menggunakan virtual environment yang sudah ada (.venv)
.\.venv\Scripts\activate

# Opsi B: Membuat environment baru dengan pip
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Menjalankan Evaluasi 5-Fold Cross-Validation & Melatih Model
```powershell
python src/evaluate.py
```
Skrip ini akan:
- Mengevaluasi seluruh model menggunakan **5-Fold Cross-Validation**;
- Melatih model terbaik (**Soft Co-Clustering $k=8, l=8, \beta=0.6$**) pada 100% dataset dan menyimpannya ke `outputs/models/coclustering_model.pkl`;
- Menghasilkan 5 grafik analisis (300 DPI) di `outputs/charts/` dan menyimpan seluruh hasil di `outputs/metrics_summary.json`.

### 3. Menjalankan Aplikasi User Interface (RoALT-Style Web UI)
```powershell
python app.py
```
Buka browser ke alamat `http://127.0.0.1:8501` (atau ganti port: `python app.py 8080`).

### 4. Memperbarui Data Kelompok / Link Source Code & Generate Ulang Laporan PDF
1. Edit file `report_config.json` (isi `nama_kelompok`, `kelas`, `program_studi`, daftar `anggota` + NIM, dan `link_source_code`).
2. Pastikan akses repository/folder *source code* sudah dibagikan ke **`yesy.diah@ittelkom-pwt.ac.id`**.
3. Jalankan perintah berikut untuk membuat ulang file PDF:
   ```powershell
   python generate_report.py
   ```
   Hasil PDF terbaru akan tersimpan di `report/Laporan_Tugas_SPR_CoClustering.pdf`.
