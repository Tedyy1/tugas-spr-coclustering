"""Safely update Speaker Notes (Catatan Presenter) on all 12 slides of the existing PPTX.

Preserves 100% of any manual slide edits made by the user in PowerPoint.
If PowerPoint currently has the file open, updates the notes live through COM
automation and saves; otherwise updates in-place with python-pptx.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from pptx import Presentation

PROJECT_ROOT = Path(__file__).resolve().parent
PPTX_PATH = PROJECT_ROOT / "presentation" / "Presentasi_SPR_Soft_CoClustering.pptx"
NOTES_JSON = PROJECT_ROOT / "presentation" / "speaker_notes.json"

SPEAKER_NOTES: list[str] = [
    # ==========================================================================
    # SLIDE 1 — COVER
    # ==========================================================================
    (
        "[PEMBUKAAN — Estimasi 45 detik]\n"
        "Assalamu'alaikum warahmatullahi wabarakatuh, selamat pagi/siang Ibu Yesy Diah Rosita selaku dosen pengampu mata kuliah Sistem Pemberi Rekomendasi, serta rekan-rekan kelas IF-11-01 S1 Teknik Informatika.\n\n"
        "Pada kesempatan ini, kelompok kami yang beranggotakan:\n"
        "1. Tedy Permana Putra (103112430157),\n"
        "2. Kevin Benediktus Purba (103112400171),\n"
        "3. Bayu Wandana (103112430159), dan\n"
        "4. Devi Rahmawati (103112400088),\n"
        "akan mempresentasikan proyek tugas kelompok berjudul: \"Sistem Rekomendasi Film Berbasis Probabilistic Soft Co-Clustering\".\n\n"
        "Sesuai instruksi tugas, sistem ini menerapkan pendekatan Model-Based Collaborative Filtering SELAIN Matrix Factorization pada dataset MovieLens ml-latest-small berisi 100.836 rating. Model diuji menggunakan 5-Fold Cross-Validation dengan 6 metrik pengujian sekaligus — yaitu RMSE, MAE, Precision@10, Recall@10, F1-Score@10, dan NDCG@10 — dan telah kami lengkapi dengan aplikasi antarmuka web interaktif yang seluruh source code-nya dapat diakses pada tautan GitHub di layar.\n\n"
        "[TRANSISI]: Mari kita mulai dari latar belakang permasalahan dan tujuan aplikasi di slide berikutnya."
    ),
    # ==========================================================================
    # SLIDE 2 — LATAR BELAKANG & TUJUAN APLIKASI
    # ==========================================================================
    (
        "[LATAR BELAKANG & TUJUAN — Estimasi 1 menit]\n"
        "Ada tiga tantangan utama yang melatarbelakangi pembangunan sistem rekomendasi ini.\n"
        "Pertama, masalah Information Overload: di dalam katalog MovieLens saja terdapat hampir 10 ribu judul film, sehingga pengguna kesulitan menemukan film yang benar-benar sesuai seleranya tanpa bantuan sistem rekomendasi.\n"
        "Kedua, Extreme Sparsity: dari hampir 6 juta kemungkinan pasangan pengguna dan film, 98,30% sel matriks kosong — hanya 1,70% yang memiliki rating. Bahkan setengah dari seluruh film hanya pernah dinilai oleh 3 pengguna atau kurang.\n"
        "Ketiga, keterbatasan metode Memory-Based seperti KNN, yang harus menghitung ulang kemiripan antar-pengguna atau antar-film setiap kali prediksi diminta sehingga kurang efisien saat skala data membesar.\n\n"
        "Untuk menjawab tantangan tersebut, kami membangun solusi Model-Based Collaborative Filtering non-Matrix Factorization menggunakan Probabilistic Soft Co-Clustering (berbasis George & Merugu 2005 dan Banerjee et al. 2007). Model ini dilatih secara offline, divalidasi secara ketat menggunakan 5-Fold Cross-Validation dengan 6 metrik sekaligus, dan menghasilkan performa unggulan dengan RMSE 0,8617 serta Precision@10 sebesar 76,28%. Di akhir, kami juga membangun antarmuka web agar pengguna dapat memasukkan Active User ID 1 sampai 610 dan langsung memperoleh daftar rekomendasi Top-N.\n\n"
        "[TRANSISI]: Sebelum masuk ke algoritma, mari kita lihat dulu karakteristik dataset MovieLens yang kami gunakan."
    ),
    # ==========================================================================
    # SLIDE 3 — EKSPLORASI DATASET MOVIELENS
    # ==========================================================================
    (
        "[EKSPLORASI DATASET — Estimasi 1 menit]\n"
        "Dataset yang kami gunakan adalah MovieLens ml-latest-small dengan total 100.836 interaksi rating dari 610 pengguna terhadap 9.742 judul film — di mana 9.724 film memiliki minimal satu rating. Skala penilaian berkisar dari 0,5 hingga 5,0 bintang dengan inkremen setengah bintang, rata-rata global 3,5016, dan standar deviasi 1,04.\n\n"
        "Dari grafik sebelah kiri (Distribusi Rating), terlihat jelas adanya positivity bias: sekitar 61,2% rating berada pada nilai 3,5 ke atas, dengan modus tertinggi di bintang 4,0 sebanyak 26.818 rating. Oleh karena itu, dalam evaluasi ranking Top-N nanti, nilai 3,5 kami tetapkan sebagai batas (threshold) item yang dianggap relevan atau disukai pengguna.\n\n"
        "Di grafik sebelah kanan (10 Genre Terbanyak), genre Drama (4.361 film) dan Comedy (3.756 film) mendominasi katalog, disusul Thriller, Action, dan Romance.\n\n"
        "Temuan terpenting untuk perancangan model ada di bagian atas dan bawah kanan: aktivitas pengguna sangat bervariasi dari minimal 20 hingga maksimal 2.698 film, sementara dukungan rating per film memiliki efek long-tail yang ekstrem dengan median hanya 3 rating per film. Fakta inilah yang nantinya membuat regularisasi dan Bayesian shrinkage menjadi krusial agar model tidak overfitting pada film-film langka.\n\n"
        "[TRANSISI]: Berdasarkan temuan data tersebut, mari kita bahas metode Probabilistic Soft Co-Clustering yang kami terapkan."
    ),
    # ==========================================================================
    # SLIDE 4 — METODE PROBABILISTIC SOFT CO-CLUSTERING
    # ==========================================================================
    (
        "[PENJELASAN METODE — Estimasi 1,5 menit]\n"
        "Metode yang kami pilih adalah Probabilistic Soft Co-Clustering, yang merupakan pengembangan dari algoritma Simultaneous User-Item Co-Clustering oleh George & Merugu (ICDM 2005) dan kerangka Soft Bregman Co-Clustering oleh Banerjee et al. (JMLR 2007).\n\n"
        "Penting kami tegaskan terlebih dahulu: mengapa metode ini BUKAN Matrix Factorization? Pada Matrix Factorization seperti SVD, NMF, atau ALS, matriks rating difaktorkan menjadi perkalian vektor laten kontinu sembarang R ≈ U·Vᵀ yang dimensinya sulit diinterpretasikan. Sebaliknya, Soft Co-Clustering secara eksplisit mempartisi pengguna ke dalam distribusi probabilitas k klaster (Σ P = 1, P ≥ 0) dan film ke dalam l klaster secara simultan, lalu menghubungkannya lewat matriks afinitas blok Δ berukuran k×l.\n\n"
        "Cara kerjanya terdiri dari tiga tahap terintegrasi:\n"
        "• Tahap 1 — Dekomposisi Bias Teregularisasi: kami pisahkan dulu rata-rata global μ, bias kemurahan hati pengguna b_u (regularisasi λ_u = 5), dan bias kualitas film b_i (regularisasi λ_i = 10) secara iteratif bergantian. Hasilnya adalah residual e_ui = r_ui − (μ + b_u + b_i) yang murni mencerminkan kecocokan selera tanpa efek penghitungan ganda (double-counting).\n"
        "• Tahap 2 — Soft EM Klaster Probabilistik: alih-alih memaksa satu film masuk satu klaster keras seperti Hard Co-Clustering klasik yang rentan overfitting pada film ber-rating sedikit, setiap pengguna dan film diberi probabilitas keanggotaan P(c_u|u) dan P(c_i|i) melalui fungsi softmax atas ekspektasi Sum of Squared Errors (SSE) dengan parameter penghalusan β = 0,6.\n"
        "• Tahap 3 — Matriks Afinitas Co-Cluster Δ: rata-rata residual pada tiap blok 8×8 diestimasi dengan Bayesian shrinkage (λ_c = 35).\n\n"
        "Sehingga seperti terlihat di kotak persamaan tengah, prediksi rating akhir r̂(u,i) adalah penjumlahan μ + b_u + b_i ditambah ekspektasi afinitas co-cluster, lalu di-clip ke rentang valid [0,5; 5,0].\n\n"
        "[ANTISIPASI Q&A]: Jika ditanya mengapa tidak memakai Hard Co-Clustering standar saja — jawabannya ada di kotak kanan bawah: Hard Co-Clustering klasik menghasilkan RMSE 0,9142 karena overfitting pada film langka, sedangkan Soft Co-Clustering memangkas error sebesar 5,75% menjadi 0,8617."
    ),
    # ==========================================================================
    # SLIDE 5 — ARSITEKTUR & TAHAPAN PROGRAM + KONVERGENSI
    # ==========================================================================
    (
        "[ARSITEKTUR & IMPLEMENTASI — Estimasi 1 menit]\n"
        "Program kami susun secara modular ke dalam lima tahap yang terbagi menjadi dua fase besar: tahap offline dan tahap online.\n\n"
        "Pada tahap offline:\n"
        "1. Modul src/data_loader.py membaca berkas CSV MovieLens, memastikan tidak ada missing value, menghapus duplikasi interaksi jika ada, serta mengekstrak tahun rilis dan daftar genre.\n"
        "2. Modul src/coclustering.py melatih model Soft Co-Clustering (8×8) beserta pembanding Hard Co-Clustering dan baseline.\n"
        "3. Modul src/evaluate.py bersama src/metrics.py menjalankan 5-Fold Cross-Validation untuk 8 konfigurasi model dan menghasilkan seluruh metrik serta grafik evaluasi.\n\n"
        "Pada tahap online:\n"
        "4. Model terbaik disimpan ke folder outputs/ dalam format pickle (.pkl) beserta ringkasan metrik JSON.\n"
        "5. Server web app.py (berbasis Starlette dan Uvicorn) memuat model tersebut satu kali di memori dan melayani permintaan UI web secara instan di bawah 20 milidetik per pengguna.\n\n"
        "Dari sisi efisiensi, seluruh pembaruan SSE klaster dan matriks Δ kami vektorisasi penuh menggunakan operasi matriks NumPy dan np.add.at, sehingga total 5-Fold Cross-Validation pada ~80 ribu rating per fold selesai hanya dalam 8 detik (~1,6 detik/fold). Pada grafik kanan bawah terlihat kurva konvergensi Training RMSE: 2 epoch awal adalah fase warm-start (β = 5,0) untuk memecah simetri inisialisasi acak, lalu mulai epoch 3 hingga epoch 25 Soft EM (β = 0,6) menurunkan Training RMSE secara mulus hingga konvergen di 0,7889.\n\n"
        "[TRANSISI]: Selanjutnya mari kita lihat skema pengujian dan definisi metrik evaluasi yang kami gunakan."
    ),
    # ==========================================================================
    # SLIDE 6 — DESAIN PENGUJIAN: 5-FOLD CV & METRIK EVALUASI
    # ==========================================================================
    (
        "[METODOLOGI PENGUJIAN — Estimasi 1 menit]\n"
        "Untuk memastikan hasil evaluasi objektif dan tidak bergantung pada satu kali pembagian data acak, kami menerapkan 5-Fold Cross-Validation (KFold dengan n_splits=5, shuffle=True, random_state=42). Seperti ilustrasi di kiri, seluruh 100.836 rating dibagi menjadi 5 bagian setara; secara bergantian 4 bagian (~80.669 rating atau 80%) menjadi data latih dan 1 bagian (~20.167 rating atau 20%) menjadi data uji, sehingga setiap rating pasti pernah diuji tepat satu kali.\n\n"
        "Sesuai instruksi tugas yang mensyaratkan minimal 3 metrik dengan cross-validation, kami menggunakan 6 metrik sekaligus di setiap fold:\n"
        "1. RMSE (Root Mean Squared Error) untuk mengukur besar error prediksi rating dengan penalti lebih berat pada kesalahan besar.\n"
        "2. MAE (Mean Absolute Error) untuk melihat rata-rata selisih absolut langsung dalam satuan bintang.\n"
        "3. Precision@10, yakni proporsi film di daftar Top-10 rekomendasi (prediksi ≥ 3,5) yang benar-benar relevan (rating aktual ≥ 3,5).\n"
        "4. Recall@10, yakni proporsi seluruh film relevan milik pengguna di data uji yang berhasil tertangkap pada daftar Top-10.\n"
        "5. F1-Score@10 sebagai rata-rata harmonik yang menyeimbangkan Precision@10 dan Recall@10.\n"
        "6. NDCG@10 (Normalized Discounted Cumulative Gain) yang menilai kualitas urutan peringkat menggunakan relevansi bertingkat (rating asli), sehingga film bintang 5 yang muncul di posisi #1 mendapat skor jauh lebih tinggi dibanding di posisi #10.\n\n"
        "Selain 6 metrik cross-validation tersebut, kami juga menambahkan dua metrik sistem Non-CV pada model final, yaitu Catalog Coverage@10 dan Intra-List Genre Diversity.\n\n"
        "[TRANSISI]: Mari kita lihat angka hasil pengujiannya di slide ketujuh."
    ),
    # ==========================================================================
    # SLIDE 7 — HASIL 5-FOLD CV MODEL TERBAIK (8x8)
    # ==========================================================================
    (
        "[HASIL PENGUJIAN 5-FOLD CV — Estimasi 1 menit]\n"
        "Berikut adalah hasil rinci 5-Fold Cross-Validation untuk model terbaik kami, yaitu Probabilistic Soft Co-Clustering dengan 8 klaster pengguna, 8 klaster item, dan β = 0,6.\n\n"
        "Pada bagian tabel kiri dan enam kartu KPI di atas, terlihat hasil rata-rata lintas 5 fold:\n"
        "• RMSE sebesar 0,8617 dengan standar deviasi ±0,0079 (berkisar sangat sempit antara 0,8510 di Fold 3 hingga 0,8699 di Fold 1).\n"
        "• MAE sebesar 0,6620 ± 0,0049, yang secara intuitif berarti rata-rata tebakan sistem hanya meleset sekitar 0,66 bintang pada skala 0,5 sampai 5,0.\n"
        "• Precision@10 mencapai 0,7628 (±0,0066), artinya rata-rata 76,28% film dalam daftar Top-10 rekomendasi memang benar disukai pengguna.\n"
        "• Recall@10 sebesar 0,5307 (±0,0051) dan F1-Score@10 sebesar 0,5644 (±0,0057). Perlu dicatat bahwa rata-rata pengguna di data uji memiliki sekitar 20 film relevan, sehingga ketika daftar dibatasi maksimal K=10, nilai Recall 53% sudah tergolong sangat baik.\n"
        "• NDCG@10 mencapai 0,8057 (±0,0063), menunjukkan urutan ranking yang sangat akurat.\n\n"
        "Dari grafik garis sebelah kanan, seluruh kurva metrik nyaris mendatar dari Fold 1 sampai Fold 5. Standar deviasi di bawah 0,008 ini membuktikan model kami sangat stabil dan mampu menggeneralisasi pola pada data tak terlihat.\n\n"
        "[TRANSISI]: Namun apakah angka ini benar-benar lebih baik dibanding baseline atau ukuran klaster lain? Mari kita lihat analisis perbandingannya di slide berikutnya."
    ),
    # ==========================================================================
    # SLIDE 8 — ANALISA PERBANDINGAN 8 MODEL & TRADE-OFF KLASTER
    # ==========================================================================
    (
        "[ANALISIS KOMPARATIF — Estimasi 1,5 menit]\n"
        "Pada slide ini kami membandingkan 8 konfigurasi model pada partisi 5-Fold yang sama persis: dua baseline (Global Mean dan User-Item Bias), satu Hard Co-Clustering klasik (3×3), serta lima ukuran klaster Soft Co-Clustering dari 4×4 hingga 10×10.\n\n"
        "Ada tiga temuan analitis utama yang ingin kami soroti:\n"
        "Pertama, keunggulan atas seluruh pembanding. Dibanding Baseline Global Mean (RMSE 1,0425), Soft Co-Clustering 8×8 menurunkan RMSE sebesar 17,34% dan menaikkan Precision@10 lebih dari 22 poin persentase (dari 0,5343 ke 0,7628). Bahkan terhadap Baseline User-Item Bias (RMSE 0,8719) yang terkenal sangat kuat di MovieLens, Soft Co-Clustering 8×8 tetap unggul konsisten di seluruh 6 metrik sekaligus — menurunkan RMSE ke 0,8617 dan menaikkan Precision@10 sebesar +1,64 poin persentase.\n\n"
        "Kedua, penjelasan mengapa Hard Co-Clustering klasik (bar jingga, RMSE 0,9142) justru kalah dari User-Item Bias pada RMSE: karena dengan sparsity 98,30% dan median hanya 3 rating per film, penetapan klaster keras memaksa film langka masuk ke satu klaster berdasarkan sedikit sampel latih sehingga terjadi overfitting. Pendekatan Soft EM (β = 0,6) mengatasi masalah ini sehingga menurunkan RMSE sebesar 5,75%.\n\n"
        "Ketiga, trade-off bias-variance pada ukuran klaster (k, l). Dari 4×4 (0,8641) ke 8×8 (0,8617), akurasi terus membaik karena model menangkap sub-komunitas selera yang lebih kaya. Namun saat dinaikkan lagi ke 10×10, jumlah observasi per blok co-cluster makin menipis sehingga variansi meningkat dan RMSE kembali naik ke 0,8649. Maka 8×8 terbukti merupakan titik keseimbangan paling optimal.\n\n"
        "[TRANSISI]: Sekarang mari kita bedah seperti apa pola selera yang berhasil dipelajari di dalam matriks 8×8 tersebut."
    ),
    # ==========================================================================
    # SLIDE 9 — HEATMAP CO-CLUSTER 8x8 & STUDI KASUS USER #414
    # ==========================================================================
    (
        "[INTERPRETASI CO-CLUSTER & STUDI KASUS — Estimasi 1,5 menit]\n"
        "Salah satu kelebihan utama Co-Clustering dibanding model black-box adalah interpretabilitasnya. Heatmap di sebelah kiri menampilkan matriks afinitas interaksi Δ berukuran 8×8 yang dipelajari pada keseluruhan data: warna hijau menandakan afinitas positif kuat (klaster pengguna menyukai klaster film jauh di atas ekspektasi biasa), sedangkan warna merah menandakan ketidaksukaan kuat.\n\n"
        "Terlihat polarisasi selera yang sangat kontras: misalnya User Cluster 3 (39 pengguna) memiliki afinitas positif tinggi terhadap Item Cluster 4 (Δ = +0,59) dan menolak keras Item Cluster 6 (Δ = −0,89). Sebaliknya, User Cluster 8 (66 pengguna) justru memberi penalti paling dalam terhadap Item Cluster 4 (Δ = −1,09). Ini membuktikan algoritma benar-benar membentuk segmen komunitas penonton yang bermakna.\n\n"
        "Untuk validasi kualitatif, di kanan atas kami ambil studi kasus Active User #414 — pengguna teraktif dengan 2.698 film dinilai yang tergabung di User Cluster 5 (probabilitas 100%). Pada riwayat tontonannya, User #414 memberi bintang 5,0 untuk film klasik seperti Seven Samurai (1954), Band of Brothers, dan The Revenant. Hasil rekomendasi sistem menempatkan Life Is Beautiful (4,28; Δ +0,28), 12 Angry Men (4,26; Δ +0,29), Psycho, The Third Man, hingga Yojimbo (1961) di peringkat #8. Hal yang sangat menarik: Yojimbo adalah film karya sutradara yang sama dengan Seven Samurai (Akira Kurosawa), padahal model Co-Clustering sama sekali tidak menggunakan metadata sutradara ataupun sinopsis — murni dari sinyal kolaboratif User Cluster 5 × Item Cluster 7!\n\n"
        "Terakhir, di kanan bawah terlihat hasil metrik Non-CV pada model final: lintas 610 pengguna, sistem mencakup 108 film unik (4,76% katalog eligible ≥10 votes) dengan rata-rata prediksi bintang 4,296 dan keragaman genre tinggi yaitu 10,61 genre unik per daftar Top-10.\n\n"
        "[TRANSISI]: Berikutnya kami perlihatkan implementasi antarmuka pengguna (UI) yang telah kami bangun."
    ),
    # ==========================================================================
    # SLIDE 10 — DEMO UI HALAMAN RECOMMEND
    # ==========================================================================
    (
        "[DEMO UI — HALAMAN RECOMMEND — Estimasi 1 menit]\n"
        "Untuk memenuhi kebutuhan antarmuka pengguna input Active User ID dan tampilan item rekomendasi, kami membangun aplikasi web interaktif berbasis Starlette + Uvicorn dengan gaya desain dark monochrome modern terinspirasi dari RoALT.\n\n"
        "Seperti terlihat pada tangkapan layar utama di sebelah kiri:\n"
        "1. Di bagian paling atas terdapat Floating Dynamic Island untuk berpindah antar 4 halaman (Recommend, Users, Evaluation, Clusters), disertai kapsul status model 8×8, jumlah 610 active users, serta tombol Dark/Light Mode di pojok kanan atas. Di bawahnya ada Telemetry Strip yang menampilkan ringkasan live RMSE, MAE, Precision@10, dan NDCG@10.\n"
        "2. Di baris kontrol utama, pengguna dapat langsung mengetik atau menaik-turunkan Active User ID (1 sampai 610), memfilter judul dengan pintasan Ctrl+F, memilih jumlah Top-N (5 sampai 20), mengatur batas minimum votes, atau mengeklik chip filter genre ber-titik warna.\n"
        "3. Pada panel kiri ditampilkan daftar Top-N film rekomendasi lengkap dengan peringkat, genre, klaster film, skor afinitas Δ, dan prediksi bintang. Keunggulan tambahannya, saat film mana pun diklik, muncul kotak Prediksi Rating Breakdown di bagian bawah — contohnya untuk The Godfather pada User #1: Global Mean 3,502 + User Bias +0,716 + Item Bias +0,763 + Soft Co-Cluster Δ +0,057 = prediksi akhir ★ 5,000.\n"
        "4. Di panel kanan terdapat Active User Inspector yang memuat profil klaster, tombol pindah cepat user, grafik genre favorit, serta tab History dan probabilitas 8 klaster.\n\n"
        "[TRANSISI]: Mari kita lihat tiga halaman lainnya yang melengkapi aplikasi web ini."
    ),
    # ==========================================================================
    # SLIDE 11 — EKSPLORASI 4 HALAMAN UI
    # ==========================================================================
    (
        "[FITUR LENGKAP UI — Estimasi 45 detik]\n"
        "Slide ini merangkum empat tampilan interaktif lainnya di dalam aplikasi web kami yang semuanya berjalan mulus tanpa reload halaman:\n"
        "• Kiri atas — Personalisasi pada Active User #414: begitu User ID diganti dari #1 ke #414, seluruh daftar rekomendasi, profil klaster (pindah ke User Cluster 5), dan uraian rumus prediksi langsung beradaptasi menampilkan rekomendasi klasik dengan kontribusi Δ positif kuat (+0,21 sampai +0,29).\n"
        "• Kanan atas — Halaman Active Users (610 Users): pengguna dapat menelusuri, mengurutkan, atau memfilter seluruh 610 pengguna berdasarkan 8 klaster pengguna, menginspeksi ringkasannya di panel kanan, lalu langsung melompat ke halaman rekomendasi dengan satu klik.\n"
        "• Kiri bawah — Halaman Evaluation: menampilkan 6 kartu metrik 5-Fold CV, grafik kestabilan lintas fold, grafik perbandingan 8 model, dan tabel detail per fold langsung di dalam aplikasi.\n"
        "• Kanan bawah — Halaman Clusters: menampilkan matriks afinitas 8×8 yang interaktif; saat salah satu sel diklik (misalnya User Cl. 5 × Item Cl. 7), Co-Cluster Block Inspector di sebelah kanan otomatis menampilkan nilai Δ, rata-rata rating blok, dan daftar film representatif dari Item Cluster tersebut.\n\n"
        "[TRANSISI]: Akhirnya, mari kita masuk ke kesimpulan dan penutup."
    ),
    # ==========================================================================
    # SLIDE 12 — KESIMPULAN, KETERBATASAN & AKSES SOURCE CODE
    # ==========================================================================
    (
        "[KESIMPULAN & PENUTUP — Estimasi 1 menit]\n"
        "Sebagai penutup, dapat kami simpulkan tiga hal utama dari pengerjaan proyek ini:\n"
        "Pertama, metode Model-Based Collaborative Filtering non-Matrix Factorization menggunakan Probabilistic Soft Co-Clustering (8×8, β = 0,6) terbukti efektif pada dataset MovieLens ml-latest-small dan mengungguli seluruh pembanding baik Baseline Global Mean, User-Item Bias, maupun Hard Co-Clustering klasik.\n"
        "Kedua, berdasarkan pengujian 5-Fold Cross-Validation, model mencapai performa yang akurat dan sangat stabil dengan RMSE 0,8617 ± 0,0079, MAE 0,6620 ± 0,0049, Precision@10 sebesar 76,28%, Recall@10 53,07%, F1@10 56,44%, dan NDCG@10 0,8057.\n"
        "Ketiga, sistem telah dilengkapi antarmuka web modern yang intuitif dan transparan dengan waktu respon di bawah 20 milidetik.\n\n"
        "Kami juga menyadari keterbatasan Collaborative Filtering murni, yaitu masalah cold-start untuk pengguna atau film baru tanpa riwayat rating serta konsentrasi popularitas (catalog coverage 4,76%). Ke depan, sistem ini dapat dikembangkan ke arah hybrid dengan memanfaatkan metadata genre dan tags.csv serta teknik diversifikasi re-ranking.\n\n"
        "Seluruh source code, hasil evaluasi, dan panduan menjalankan demo (cukup pip install -r requirements.txt lalu python app.py) telah kami unggah ke GitHub pada tautan https://github.com/Tedyy1/tugas-spr-coclustering dan akses diberikan kepada Ibu Yesy Diah Rosita (yesy.diah@ittelkom-pwt.ac.id).\n\n"
        "Demikian presentasi dari kelompok kami. Mohon maaf apabila ada kekurangan. Terima kasih atas perhatiannya, selanjutnya kami buka sesi diskusi dan tanya jawab. Wassalamu'alaikum warahmatullahi wabarakatuh."
    ),
]


def try_update_via_live_powerpoint(pptx_path: Path, notes: list[str]) -> bool:
    """Update notes inside an already-open PowerPoint window via COM and save."""
    NOTES_JSON.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
    ps_script = rf"""
$ErrorActionPreference = "Stop"
$target = (Resolve-Path "{pptx_path}").Path.ToLowerInvariant()
$notes = Get-Content -Raw -Encoding UTF8 "{NOTES_JSON}" | ConvertFrom-Json
$ppt = [System.Runtime.InteropServices.Marshal]::GetActiveObject("PowerPoint.Application")
$found = $null
foreach ($p in $ppt.Presentations) {{
    if ($p.FullName.ToLowerInvariant() -eq $target) {{
        $found = $p
        break
    }}
}}
if ($null -eq $found) {{
    Write-Output "NOT_OPEN_IN_PPT"
    exit 2
}}
for ($i = 0; $i -lt $notes.Count; $i++) {{
    $sl = $found.Slides.Item($i + 1)
    $sl.NotesPage.Shapes.Placeholders.Item(2).TextFrame.TextRange.Text = $notes[$i]
}}
$found.Save()
Write-Output "UPDATED_LIVE_PPT_AND_SAVED"
"""
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0 and "UPDATED_LIVE_PPT_AND_SAVED" in res.stdout:
        print("Updated Speaker Notes LIVE inside open PowerPoint and saved cleanly!")
        return True
    print(f"Live PowerPoint COM check: rc={res.returncode} stdout={res.stdout.strip()} stderr={res.stderr.strip()}")
    return False


def update_via_python_pptx(pptx_path: Path, notes: list[str]) -> None:
    """Update ONLY slide notes in-place via python-pptx, preserving all slide edits."""
    prs = Presentation(str(pptx_path))
    if len(prs.slides) != len(notes):
        raise ValueError(f"Slide count mismatch: {len(prs.slides)} vs {len(notes)}")
    for slide, text in zip(prs.slides, notes):
        tf = slide.notes_slide.notes_text_frame
        tf.text = text
    prs.save(str(pptx_path))
    print(f"Updated Speaker Notes in-place via python-pptx -> {pptx_path}")


def main() -> None:
    if not PPTX_PATH.exists():
        raise FileNotFoundError(f"Missing {PPTX_PATH}")

    # Safety backup before touching anything
    backup_dir = PROJECT_ROOT / ".git"
    tmp_backup = Path(r"C:\Users\tedyp\.gemini\antigravity\brain\4daab1f3-29ae-456e-9a9c-59e90df69237\scratch\backup_before_notes.pptx")
    tmp_backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PPTX_PATH, tmp_backup)

    # First try updating live in PowerPoint (in case user has it open right now!)
    updated_live = try_update_via_live_powerpoint(PPTX_PATH, SPEAKER_NOTES)
    if not updated_live:
        update_via_python_pptx(PPTX_PATH, SPEAKER_NOTES)

    # Verify by reading back from disk
    prs_check = Presentation(str(PPTX_PATH))
    print("\nVerification of saved PPTX:")
    s1_texts = " ".join(sh.text_frame.text for sh in prs_check.slides[0].shapes if sh.has_text_frame)
    print(f"  Slide 1 user edits preserved ('Tedy Permana Putra' present): {'Tedy Permana Putra' in s1_texts}")
    for i, sl in enumerate(prs_check.slides, 1):
        nt = sl.notes_slide.notes_text_frame.text
        words = len(nt.split())
        print(f"  Slide {i:2d} Notes: {words:3d} words | {nt.splitlines()[0]}")


if __name__ == "__main__":
    main()
