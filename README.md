# KoinDoeloe: Sistem Klasifikasi & Ensiklopedia Uang Koin Jadul Indonesia

**KoinDoeloe** adalah aplikasi *Computer Vision* dan web ensiklopedia numismatik untuk mengidentifikasi uang koin jadul Indonesia secara otomatis dari foto unggahan, kamera, maupun hasil pemotongan (*crop*). Sistem memadukan pipeline ekstraksi fitur **80 dimensi** (`HSV + GLCM + Geometri Tepi + Cincin Radial + Uniform LBP + ORB-BoVW + RootSIFT-BoVW`), klasifier **Hybrid SVM-RBF + K-Nearest Neighbors (KNN)**, gerbang penolak gambar non-koin (*Out-of-Distribution*), backend **FastAPI**, serta antarmuka web **React 19 + TypeScript + Vite 6 + Tailwind CSS v4**.

---

## 1. Kelas Koin & Dataset Aktif

Model saat ini dilatih pada **245 citra valid** (`0` gagal segmentasi) yang dikelompokkan menjadi **60 grup `coin_id`** bebas kebocoran data (*group-aware split*: `200` citra latih / `49` grup, `45` citra uji hold-out / `11` grup).

| Folder Dataset | Slug Web | Nama Koin | Emisi | Material | Jumlah Citra |
|---|---|---|---|---|---:|
| `50 komodo` | `50-komodo` | 50 Rupiah - Komodo | 1991 | Aluminium-Perunggu (kuning keemasan) | 100 |
| `50 cendrawasih` | `50-cendrawasih` | 50 Rupiah - Cendrawasih | 1971 | Kupronikel (putih keperakan) | 81 |
| `1000 kelapasawit` | `1000-kelapa-sawit` | 1000 Rupiah - Kelapa Sawit | 1993 | Dwi-Logam / Bimetal (cincin Kupronikel + inti Aluminium-Perunggu) | 64 |

> Catatan: Loader dataset dan indeks backend memindai folder secara rekursif (`rglob`), sehingga foto yang berada di dalam subfolder kelas (misalnya `1000 kelapasawit/uang 1000 kelapasawit/`) dibaca otomatis.

---

## 2. Fitur Utama Aplikasi

- **Identifikasi Koin Otomatis (`/identifikasi`)**: Mendukung unggah berkas (`JPG`, `PNG`, `WEBP`, maks 10 MB, min `64x64 px`), pengambilan langsung dari kamera perangkat, serta contoh asli dataset sekali klik.
- **Editor Pemotongan Interaktif (`ImageCropper`)**: Mendukung mode rasio `1:1 PERSEGI (KOIN)` dan `BEBAS`, rotasi `90°`, penggeseran bebas distorsi *letterbox* untuk foto potret maupun lanskap, serta pemrosesan ulang langsung dari pratinjau.
- **Validasi Non-Koin Otomatis**: Menolak foto bukan koin (wajah/selfie, tangkapan layar UI, benda persegi, gambar kosong/buram tanpa relief, atau warna non-logam) dengan peringatan `BUKAN UANG KOIN`.
- **Ensiklopedia Numismatik 16 Blok**: Menampilkan tingkat keyakinan, distribusi probabilitas 3 kelas, identitas resmi, spesifikasi fisik logam, perbandingan desain obverse/reverse, cerita relief, konteks sejarah, status hukum Bank Indonesia (termasuk dasar PBI & status penukaran), varian tahun cetak, kisaran harga kolektor per *grade* (`UNC`, `XF`, `VF`, `F`), tips perawatan, fakta unik, perbandingan koin mirip, analisis teknis fitur + *k* tetangga terdekat KNN, serta ekspor kartu hasil ke `PNG`.
- **Katalog, Metodologi & Riwayat Lokal**:
  - `/katalog` & `/katalog/:slug`: Daftar koin lengkap dengan filter nominal (`SEMUA`, `RP 50`, `RP 1000`).
  - `/metodologi`: Laporan evaluasi live dari `models/metadata.json` (akurasi hold-out, Macro-F1, confusion matrix, kurva bias-variance `F1 vs k`, dan tabel benchmark Level 1-3).
  - `/riwayat`: Riwayat identifikasi tersimpan lokal di browser (`localStorage`), sementara foto unggahan diproses di memori server tanpa disimpan permanen.

---

## 3. Arsitektur Pipeline Machine Learning

1. **Segmentasi Koin Tahan Vignette & Dwi-Logam (`coin_classifier/segmentation.py`)**:
   - Menggabungkan jarak CIE Lab lokal, kromatisitas `(a, b)` terhadap latar, dan gradien Sobel untuk memisahkan koin pada latar polos maupun kain tenun bergaris.
   - Ekspansi cincin luar dwi-logam (`_refine_bimetal_mask`) untuk memastikan koin bimetal **1000 Kelapa Sawit** tidak terpotong hanya di bagian inti kuningnya.
   - Jalur fallback *Hough Circle* (untuk bayangan berat) dan deteksi *close-up* (untuk hasil crop sangat rapat maupun crop persegi panjang dengan rasio minimal `0.35`).
2. **Preprocessing Kanonik (`coin_classifier/preprocessing.py`)**:
   - Koreksi *White Balance* adaptif berbasis latar, rektifikasi perspektif 1:1 (`192x192` -> `256x256` & `128x128`), restorasi ketajaman adaptif (*multi-scale unsharp masking*) untuk foto agak buram, dan *Smart CLAHE* pada kanal `V`.
3. **Ekstraksi Fitur 80 Dimensi (`coin_classifier/features.py`)**:
   - **HSV Sirkular (6D)**: `H_mean`, `H_std`, `S_mean`, `S_std`, `V_mean`, `V_std` di dalam mask.
   - **GLCM (4D)**: `contrast`, `correlation`, `energy`, `homogeneity` (16 level, 4 sudut, invarian rotasi).
   - **Geometri Tepi (3D)**: korda tepi dalam & rasio gradien radial/tangensial.
   - **3 Cincin Radial Konsentris (9D)**: kepadatan gradien, rasio radial/tangensial, dan deviasi per cincin (inti, tengah, luar).
   - **Uniform LBP (10D)**: histogram mikro-tekstur lokal invarian rotasi.
   - **ORB-BoVW (16D)** & **RootSIFT-BoVW (32D)**: *Bag of Visual Words* keypoint relief di dalam mask.
4. **Klasifikasi & Anti-Leakage (`coin_classifier/pipeline.py`)**:
   - Foto *burst* dikelompokkan dalam `coin_id` yang sama (`burst_gap_seconds = 4`) untuk validasi silang `5-Fold StratifiedGroupKFold` dan split hold-out tanpa kebocoran data.
   - Augmentasi rotasi kardinal (`90°`, `180°`, `270°`) hanya pada data latih (`200 -> 800` sampel fit) disertai pemisahan sub-kelas sisi depan/belakang.
   - Pipeline `StandardScaler` -> `BlockWeightTransformer` -> `FisherWeightTransformer` -> ensemble **Hybrid SVM-RBF + KNN** ditambah sub-pipeline khusus foto *close-up* interior.

---

## 4. Hasil Evaluasi Model Terkini

Diambil langsung dari [models/metadata.json](models/metadata.json) (pelatihan `2026-11-29`, `n_train = 200`, `n_test = 45`):

- **Parameter KNN Terbaik**: `k = 15`, `metric = euclidean`, `weights = distance`
- **5-Fold Group-CV Macro-F1**: `97.09%` (KNN) / `98.14%` (Hybrid SVM + KNN) / `100.00%` (SVM-RBF)
- **Hold-out Test Accuracy**: **`100.00%`** (`45 / 45`)
- **Hold-out Test Macro-F1**: **`100.00%`** (`1.0000`)

### Benchmark Multi-Level (Hold-out Test, `n = 45`)

| Level | Set Fitur | Klasifier | Group-CV Macro-F1 | Test Akurasi | Test Macro-F1 |
|---|---|---|---:|---:|---:|
| Level 1 | HSV + GLCM + Edge + Radial + LBP (32D) | KNN | 84.71% | 93.33% | 93.53% |
| Level 1 | HSV + GLCM + Edge + Radial + LBP (32D) | SVM (RBF) | 98.14% | 97.78% | 97.76% |
| Level 1 | HSV + GLCM + Edge + Radial + LBP (32D) | Random Forest | 100.00% | 100.00% | 100.00% |
| Level 1 | HSV + GLCM + Edge + Radial + LBP (32D) | Hybrid (SVM + KNN) | 94.60% | 97.78% | 97.76% |
| Level 2 | ORB + RootSIFT BoVW (48D) | KNN | 78.10% | 75.56% | 75.23% |
| Level 2 | ORB + RootSIFT BoVW (48D) | SVM (RBF) | 86.00% | 88.89% | 88.70% |
| Level 2 | ORB + RootSIFT BoVW (48D) | Random Forest | 84.89% | 80.00% | 78.17% |
| Level 2 | ORB + RootSIFT BoVW (48D) | Hybrid (SVM + KNN) | 84.16% | 88.89% | 88.70% |
| Level 3 | Fusion Kalibrasi Penuh (80D) | KNN | 97.09% | 100.00% | 100.00% |
| Level 3 | Fusion Kalibrasi Penuh (80D) | SVM (RBF) | 100.00% | 100.00% | 100.00% |
| Level 3 | Fusion Kalibrasi Penuh (80D) | Random Forest | 99.10% | 100.00% | 100.00% |
| Level 3 | Fusion Kalibrasi Penuh (80D) | **Hybrid (SVM + KNN)** | **98.14%** | **100.00%** | **100.00%** |

---

## 5. Teknologi yang Digunakan

- **Machine Learning & Computer Vision (Python)**: `opencv-python`, `scikit-image`, `scikit-learn (<1.6)`, `numpy`, `pandas`, `joblib`, `matplotlib`
- **Backend API**: `FastAPI`, `Uvicorn`, `python-multipart`
- **Frontend Web**: `React 19`, `TypeScript 5.8`, `Vite 6`, `Tailwind CSS v4`, `React Router v7`, `Zod`, `Lucide React`

---

## 6. Struktur Proyek

```text
klasifikasi uang jadul/
├── coin_classifier/              # Paket ML inti (segmentasi, preprocessing, fitur 80D, pipeline Hybrid)
│   ├── config.py                 # Konfigurasi terpusat, daftar kelas, slug, hyperparameter
│   ├── segmentation.py           # Segmentasi CIE Lab, bimetal, Hough circle, dan jalur close-up
│   ├── preprocessing.py          # White balance, crop 1:1, adaptive deblur, smart CLAHE
│   ├── features.py               # Ekstraktor HSV, GLCM, EdgeRim, RadialRing, LBP, ORB/RootSIFT BoVW
│   ├── feature_extractor.py      # Orkestrasi ekstraksi fitur per citra
│   ├── dataset.py                # Loader rekursif, coin_id anti-leakage, group-aware split
│   ├── pipeline.py               # Training, evaluasi, OOD gating, prediksi, save/load artefak
│   └── evaluation.py             # Confusion matrix, kurva F1 vs k, benchmark Level 1-3
├── backend/                      # REST API FastAPI & basis pengetahuan numismatik
│   ├── main.py                   # Endpoint API & penyajian SPA (frontend/dist)
│   └── data/coin_catalog.json    # Ensiklopedia 16 blok untuk 3 koin aktif
├── frontend/                     # Aplikasi web React + TypeScript + Vite + Tailwind v4
│   ├── src/pages/                # HomePage, IdentifyPage, CatalogPage, CoinDetailPage, MethodologyPage, HistoryPage
│   ├── src/features/identify/    # ImageCropper & tampilan hasil 16 blok
│   └── dist/                     # Hasil build produksi frontend
├── data uang jadul/              # Dataset citra koin (satu subfolder per kelas)
├── models/                       # Artefak model terlatih (knn_model.joblib, scaler.joblib, metadata.json, CSV, plot)
├── tests/                        # Pengujian terintegrasi pipeline ML & HTTP API
├── model_trainer.py              # CLI pelatihan ulang model & benchmark
├── inference.py                  # CLI prediksi citra tunggal
└── requirements.txt              # Daftar dependensi Python
```

---

## 7. Instalasi & Cara Menjalankan

### Prasyarat
- Python 3.10+ (disarankan 3.11/3.12)
- Node.js 18+ dan npm (untuk membangun/mengembangkan frontend)

### 1) Instalasi Dependensi

```powershell
# Dependensi Python (ML + Backend FastAPI)
pip install -r requirements.txt

# Dependensi Frontend
cd frontend
npm install
npm run build
cd ..
```

### 2) Menjalankan Aplikasi Web (Mode Terpadu)

Backend FastAPI langsung menyajikan REST API sekaligus halaman web dari `frontend/dist`:

```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Buka browser di `http://127.0.0.1:8000`.

### 3) Menjalankan Mode Pengembangan (Hot Reload)

Terminal 1 (Backend API di port `8000`):
```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"
python -m uvicorn backend.main:app --reload --port 8000
```

Terminal 2 (Frontend Vite HMR di port `5173`):
```powershell
cd frontend
npm run dev
```

Buka browser di `http://localhost:5173`.

### 4) Melatih Ulang Model (Setelah Menambah/Mengubah Dataset)

```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"
python model_trainer.py --dataset "data uang jadul\data uang jadul" --model-dir models
```

### 5) Prediksi Lewat CLI (`inference.py`)

```powershell
python inference.py "data uang jadul\data uang jadul\50 komodo\IMG_20261005_191704.jpg"
python inference.py "data uang jadul\data uang jadul\1000 kelapasawit\uang 1000 kelapasawit\IMG_20261129_211803.jpg" --json
```

### 6) Menjalankan Pengujian End-to-End

```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"
python tests/test_pipeline_and_api.py
```

---

## 8. Referensi Endpoint REST API

| Method | Endpoint | Deskripsi |
|---|---|---|
| `GET` | `/api/health` | Status kesehatan server, versi model aktif, dan jumlah kelas terload. |
| `POST` | `/api/predict` | Klasifikasi gambar koin (`multipart/form-data`, field `image`). Opsional query `include_artifacts=true&include_neighbors=true`. |
| `GET` | `/api/coins` | Ringkasan seluruh koin dalam katalog (`50-komodo`, `50-cendrawasih`, `1000-kelapa-sawit`). |
| `GET` | `/api/coins/{slug}` | Detail ensiklopedia 16 blok untuk satu koin berdasarkan `slug`. |
| `GET` | `/api/model` | Metadata model, parameter terbaik, metrik evaluasi hold-out, confusion matrix, kurva `F1 vs k`, dan tabel benchmark. |
| `GET` | `/api/samples/{slug}` | Foto sampel resolusi tinggi (`768 px`). Query `side=default|obverse|reverse`. |
| `GET` | `/api/thumbnails/{filename}` | Thumbnail koin ter-crop (`240 px`) untuk tampilan tetangga terdekat KNN. |
