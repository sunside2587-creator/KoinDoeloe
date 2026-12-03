# KoinDoeloe: Sistem Klasifikasi & Ensiklopedia Uang Koin Jadul Indonesia

**KoinDoeloe** adalah aplikasi *Computer Vision* dan web ensiklopedia numismatik untuk mengidentifikasi uang koin jadul Indonesia secara otomatis dari foto unggahan, kamera perangkat, maupun hasil pemotongan (*crop*). Sistem memadukan pipeline ekstraksi fitur **80 dimensi** (`HSV + GLCM + Geometri Tepi + Cincin Radial + Uniform LBP + ORB-BoVW + RootSIFT-BoVW`), klasifier **Hybrid SVM-RBF + K-Nearest Neighbors (KNN)**, gerbang penolak gambar non-koin (*Out-of-Distribution*), backend **FastAPI**, serta antarmuka web **React 19 + TypeScript + Vite 6 + Tailwind CSS v4**.

---

## 1. Kelas Koin & Dataset Aktif

Model saat ini dilatih pada **244 citra valid** (`0` gagal segmentasi) yang dikelompokkan menjadi **59 grup `coin_id`** bebas kebocoran data (*group-aware split*: `198` citra latih / `48` grup, `46` citra uji hold-out / `11` grup).

| Folder Dataset | Slug Web | Nama Koin | Emisi | Material | Jumlah Citra |
|---|---|---|---|---|---:|
| `50 komodo` | `50-komodo` | 50 Rupiah - Komodo | 1991 | Aluminium-Perunggu (kuning keemasan) | 99 |
| `50 cendrawasih` | `50-cendrawasih` | 50 Rupiah - Cendrawasih | 1971 | Kupronikel (putih keperakan) | 81 |
| `1000 kelapasawit` | `1000-kelapa-sawit` | 1000 Rupiah - Kelapa Sawit | 1993 | Dwi-Logam / Bimetal (cincin Kupronikel + inti Aluminium-Perunggu) | 64 |

> Catatan: Loader dataset dan indeks backend memindai folder secara rekursif (`rglob`), sehingga foto yang berada di dalam subfolder kelas (misalnya `1000 kelapasawit/uang 1000 kelapasawit/`) dibaca otomatis.

---

## 2. Fitur Utama Aplikasi

- **Identifikasi Koin Otomatis (`/identifikasi`)**: Mendukung unggah berkas (`JPG`, `PNG`, `WEBP`, maks 10 MB, min `64x64 px`), pengambilan langsung dari kamera perangkat, serta contoh asli dataset sekali klik.
- **Editor Pemotongan Interaktif (`ImageCropper`)**: Mendukung mode rasio `1:1 PERSEGI (KOIN)` dan `BEBAS`, rotasi `90°`, penggeseran presisi 1:1 bebas distorsi *letterbox* untuk foto potret maupun lanskap, serta pemrosesan ulang langsung dari pratinjau.
- **Validasi Non-Koin Otomatis**: Menolak foto bukan koin (wajah/selfie, tangkapan layar UI, benda persegi, gambar kosong/buram tanpa relief, atau warna non-logam) dengan peringatan `BUKAN UANG KOIN`.
- **Ensiklopedia Numismatik 16 Blok**: Menampilkan tingkat keyakinan, distribusi probabilitas 3 kelas, identitas resmi, spesifikasi fisik logam, perbandingan desain obverse/reverse, cerita relief, konteks sejarah, status hukum Bank Indonesia (termasuk dasar PBI & status penukaran), varian tahun cetak, kisaran harga kolektor per *grade* (`UNC`, `XF`, `VF`, `F`), tips perawatan, fakta unik, perbandingan koin mirip, analisis teknis fitur + *k* tetangga terdekat KNN, serta ekspor kartu hasil ke `PNG`.
- **Matriks Evaluasi 5 Skor Interaktif di Frontend (`/` & `/metodologi`)**:
  - Menampilkan 5 skor evaluasi lengkap (**Akurasi, Presisi, Recall, Spesifisitas, dan F1-Score**) di halaman beranda dan halaman `/metodologi`.
  - Dilengkapi tombol pengalih interaktif antara **Hold-out Testing Set (`n = 46`)** dan **5-Fold Group-CV Out-of-Fold (`n = 198`)**, tabel rincian `TP, TN, FP, FN` per kelas + *Macro/Weighted Average*, *Confusion Matrix* dengan total baris/kolom, kurva *bias-variance* `F1 vs k`, dan tabel benchmark 5 skor untuk seluruh metode.
- **Katalog & Riwayat Lokal**:
  - `/katalog` & `/katalog/:slug`: Daftar koin lengkap dengan filter nominal (`SEMUA`, `RP 50`, `RP 1000`).
  - `/riwayat`: Riwayat identifikasi tersimpan lokal di browser (`localStorage`), sementara foto unggahan diproses di memori server tanpa disimpan permanen.

---

## 3. Arsitektur Pipeline Machine Learning

1. **Segmentasi Koin Tahan Vignette & Dwi-Logam (`coin_classifier/segmentation.py`)**:
   - Menggabungkan jarak CIE Lab lokal, kromatisitas `(a, b)` terhadap latar, dan gradien Sobel untuk memisahkan koin pada latar polos maupun kain tenun bergaris.
   - Ekspansi cincin luar dwi-logam (`_refine_bimetal_mask`) agar koin bimetal **1000 Kelapa Sawit** tidak terpotong hanya di bagian inti kuningnya.
   - Jalur fallback *Hough Circle* (untuk bayangan berat) dan deteksi *close-up* (untuk hasil crop rapat maupun crop persegi panjang dengan rasio minimal `0.35`).
2. **Preprocessing Kanonik (`coin_classifier/preprocessing.py`)**:
   - Koreksi *White Balance* adaptif berbasis latar, rektifikasi perspektif 1:1 (`192x192` -> `256x256` & `128x128`), restorasi ketajaman adaptif (*multi-scale unsharp masking*), dan *Smart CLAHE* pada kanal `V`.
3. **Ekstraksi Fitur 80 Dimensi (`coin_classifier/features.py`)**:
   - **HSV Sirkular (6D)**: `H_mean`, `H_std`, `S_mean`, `S_std`, `V_mean`, `V_std` di dalam mask.
   - **GLCM (4D)**: `contrast`, `correlation`, `energy`, `homogeneity` (16 level, 4 sudut, invarian rotasi).
   - **Geometri Tepi (3D)**: korda tepi dalam & rasio gradien radial/tangensial.
   - **3 Cincin Radial Konsentris (9D)**: kepadatan gradien, rasio radial/tangensial, dan deviasi per cincin (inti, tengah, luar).
   - **Uniform LBP (10D)**: histogram mikro-tekstur lokal invarian rotasi (`P=8, R=1`).
   - **ORB-BoVW (16D)** & **RootSIFT-BoVW (32D)**: *Bag of Visual Words* keypoint relief di dalam mask.
4. **Klasifikasi & Anti-Leakage (`coin_classifier/pipeline.py`)**:
   - Foto *burst* dikelompokkan dalam `coin_id` yang sama (`burst_gap_seconds = 4`) untuk validasi silang `5-Fold StratifiedGroupKFold` dan split hold-out tanpa kebocoran data.
   - Augmentasi rotasi kardinal (`90°`, `180°`, `270°`) hanya pada data latih (`198 -> 792` sampel fit) disertai pemisahan sub-kelas sisi depan/belakang.
   - Pipeline `StandardScaler` -> `BlockWeightTransformer` -> `FisherWeightTransformer` -> ensemble **Hybrid SVM-RBF + KNN** ditambah sub-pipeline khusus foto *close-up* interior.

---

## 4. Hasil Evaluasi Model Terkini

Diambil langsung dari [models/metadata.json](models/metadata.json) dan [models/evaluation_matrix_full.csv](models/evaluation_matrix_full.csv) (pelatihan `2026-12-03`, `n_train = 198`, `n_test = 46`):

- **Parameter KNN Terbaik**: `k = 13`, `metric = euclidean`, `weights = distance`
- **Ringkasan 5 Skor Evaluasi Utama**:
  - **Hold-out Testing Set (`n = 46`, KNN murni)**: Akurasi **`97.83%`**, Macro Presisi **`98.15%`**, Macro Recall **`97.62%`**, Macro Spesifisitas **`98.85%`**, Macro F1-Score **`97.81%`**
  - **Hold-out Testing Set (`n = 46`, Hybrid SVM + KNN Level 3)**: Akurasi **`100.00%`**, Macro Presisi **`100.00%`**, Macro Recall **`100.00%`**, Macro Spesifisitas **`100.00%`**, Macro F1-Score **`100.00%`**
  - **5-Fold StratifiedGroupKFold OOF (`n = 198`)**: Akurasi **`99.49%`**, Macro Presisi **`99.60%`**, Macro Recall **`99.50%`**, Macro Spesifisitas **`99.71%`**, Macro F1-Score **`99.55%`**

### Matriks Evaluasi Per Kelas (Hold-out Test `n = 46`)

| Kelas Koin | TP | TN | FP | FN | Akurasi | Presisi | Recall | Spesifisitas | F1-Score | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 Rupiah (Kelapa Sawit) | 15 | 31 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 15 |
| 50 Rupiah (Cendrawasih) | 13 | 32 | 0 | 1 | 97.83% | 100.00% | 92.86% | 100.00% | 96.30% | 14 |
| 50 Rupiah (Komodo) | 17 | 28 | 1 | 0 | 97.83% | 94.44% | 100.00% | 96.55% | 97.14% | 17 |
| **Macro Average** | - | - | - | - | **97.83%** | **98.15%** | **97.62%** | **98.85%** | **97.81%** | **46** |
| **Weighted Average** | - | - | - | - | **97.83%** | **97.95%** | **97.83%** | **98.72%** | **97.82%** | **46** |

### Benchmark Multi-Level 5 Metrik (Hold-out Test, `n = 46`)

| Level | Set Fitur | Klasifier | Group-CV F1 | Akurasi | Presisi | Recall | Spesifisitas | Macro-F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Level 1 | HSV + GLCM + Edge + Radial + LBP (32D) | KNN | 83.98% | 95.65% | 96.49% | 95.40% | 97.70% | 95.76% |
| Level 1 | HSV + GLCM + Edge + Radial + LBP (32D) | SVM (RBF) | 97.52% | 97.83% | 98.15% | 97.62% | 98.85% | 97.81% |
| Level 1 | HSV + GLCM + Edge + Radial + LBP (32D) | Random Forest | 98.62% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Level 1 | HSV + GLCM + Edge + Radial + LBP (32D) | Hybrid (SVM + KNN) | 96.35% | 97.83% | 98.15% | 97.62% | 98.85% | 97.81% |
| Level 2 | ORB + RootSIFT BoVW (48D) | KNN | 86.28% | 78.26% | 81.25% | 77.67% | 88.88% | 78.46% |
| Level 2 | ORB + RootSIFT BoVW (48D) | SVM (RBF) | 91.33% | 78.26% | 81.48% | 77.93% | 88.95% | 78.69% |
| Level 2 | ORB + RootSIFT BoVW (48D) | Random Forest | 87.90% | 78.26% | 78.84% | 78.67% | 88.91% | 78.71% |
| Level 2 | ORB + RootSIFT BoVW (48D) | Hybrid (SVM + KNN) | 91.13% | 82.61% | 84.26% | 82.69% | 91.10% | 83.24% |
| Level 3 | Fusion Kalibrasi Penuh (80D) | KNN | 97.60% | 97.83% | 98.15% | 97.62% | 98.85% | 97.81% |
| Level 3 | Fusion Kalibrasi Penuh (80D) | SVM (RBF) | 99.55% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Level 3 | Fusion Kalibrasi Penuh (80D) | Random Forest | 98.19% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Level 3 | Fusion Kalibrasi Penuh (80D) | **Hybrid (SVM + KNN)** | **98.11%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** |

---

## 5. Dokumentasi Akademis & Hitungan Manual

Repositori ini juga menyertakan dokumen laporan lengkap dan perhitungan manual seluruh tahapan:

- **[LAPORAN_PROYEK_KOINDOELOE.md](LAPORAN_PROYEK_KOINDOELOE.md)**: Laporan proyek terstruktur (Cover, Abstrak, Bab 1 Pendahuluan s.d. Bab 5 Kesimpulan & Saran, Daftar Pustaka IEEE, dan Lampiran log eksekusi).
- **[HITUNGAN_MANUAL_LENGKAP_KOINDOELOE.xlsx](HITUNGAN_MANUAL_LENGKAP_KOINDOELOE.xlsx)**: Workbook Microsoft Excel (`12` worksheet, `767` rumus hidup `=...`) berisi hitungan manual langkah demi langkah dari pra-pemrosesan piksel, ekstraksi fitur (`HSV`, `GLCM`, `EdgeRim`, `RadialRing`, `Uniform LBP`, `ORB`, `RootSIFT`, `BoVW`), *Fisher Discriminant Weighting*, klasifikasi (`KNN`, `OOD Gate`, `SVM-RBF`, `Random Forest`, `Hybrid`), matriks evaluasi 5 skor, hingga vektor 80 dimensi asli model.
- **[HITUNGAN_MANUAL_FITUR.md](HITUNGAN_MANUAL_FITUR.md)**: Penjabaran rumus matematis ekstraksi fitur dalam format Markdown.
- **[models/evaluation_matrix_full.csv](models/evaluation_matrix_full.csv)**: Tabel CSV matriks evaluasi `TP, TN, FP, FN, Akurasi, Presisi, Recall, Spesifisitas, F1-Score` untuk *Hold-out Test* dan *5-Fold OOF*.

---

## 6. Teknologi yang Digunakan

- **Machine Learning & Computer Vision (Python)**: `opencv-python`, `scikit-image`, `scikit-learn (<1.6)`, `numpy`, `pandas`, `joblib`, `matplotlib`
- **Backend API**: `FastAPI`, `Uvicorn`, `python-multipart`
- **Frontend Web**: `React 19`, `TypeScript 5.8`, `Vite 6`, `Tailwind CSS v4`, `React Router v7`, `Zod`, `Lucide React`

---

## 7. Struktur Proyek

```text
klasifikasi uang jadul/
├── coin_classifier/                      # Paket ML inti (segmentasi, preprocessing, fitur 80D, pipeline Hybrid)
│   ├── config.py                         # Konfigurasi terpusat, daftar kelas, slug, hyperparameter
│   ├── segmentation.py                   # Segmentasi CIE Lab, bimetal, Hough circle, dan jalur close-up
│   ├── preprocessing.py                  # White balance, crop 1:1, adaptive deblur, smart CLAHE
│   ├── features.py                       # Ekstraktor HSV, GLCM, EdgeRim, RadialRing, LBP, ORB/RootSIFT BoVW
│   ├── feature_extractor.py              # Orkestrasi ekstraksi fitur per citra
│   ├── dataset.py                        # Loader rekursif, coin_id anti-leakage, group-aware split
│   ├── pipeline.py                       # Training, evaluasi, OOD gating, prediksi, save/load artefak
│   └── evaluation.py                     # Confusion matrix, 5 metrik evaluasi, OOF CV, benchmark Level 1-3
├── backend/                              # REST API FastAPI & basis pengetahuan numismatik
│   ├── main.py                           # Endpoint API & penyajian SPA (frontend/dist)
│   └── data/coin_catalog.json            # Ensiklopedia 16 blok untuk 3 koin aktif
├── frontend/                             # Aplikasi web React + TypeScript + Vite + Tailwind v4
│   ├── src/pages/                        # HomePage, IdentifyPage, CatalogPage, CoinDetailPage, MethodologyPage, HistoryPage
│   ├── src/features/identify/            # ImageCropper & tampilan hasil 16 blok
│   └── dist/                             # Hasil build produksi frontend
├── data uang jadul/                      # Dataset citra koin lokal (diabaikan di Git karena ukuran berkas)
├── models/                               # Artefak model terlatih (joblib, metadata.json, evaluation_matrix_full.csv, plot)
├── tests/                                # Pengujian terintegrasi pipeline ML & HTTP API
├── LAPORAN_PROYEK_KOINDOELOE.md          # Laporan akademis proyek Bab 1-5
├── HITUNGAN_MANUAL_LENGKAP_KOINDOELOE.xlsx # Workbook Excel hitungan manual end-to-end (12 sheet)
├── HITUNGAN_MANUAL_FITUR.md              # Catatan rumus manual ekstraksi fitur
├── model_trainer.py                      # CLI pelatihan ulang model & benchmark
├── inference.py                          # CLI prediksi citra tunggal
└── requirements.txt                      # Daftar dependensi Python
```

---

## 8. Instalasi & Cara Menjalankan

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

## 9. Referensi Endpoint REST API

| Method | Endpoint | Deskripsi |
|---|---|---|
| `GET` | `/api/health` | Status kesehatan server, versi model aktif, dan jumlah kelas terload. |
| `POST` | `/api/predict` | Klasifikasi gambar koin (`multipart/form-data`, field `image`). Opsional query `include_artifacts=true&include_neighbors=true`. |
| `GET` | `/api/coins` | Ringkasan seluruh koin dalam katalog (`50-komodo`, `50-cendrawasih`, `1000-kelapa-sawit`). |
| `GET` | `/api/coins/{slug}` | Detail ensiklopedia 16 blok untuk satu koin berdasarkan `slug`. |
| `GET` | `/api/model` | Metadata model, parameter terbaik, 5 metrik evaluasi (*Hold-out* & *5-Fold OOF*), confusion matrix, kurva `F1 vs k`, dan tabel benchmark. |
| `GET` | `/api/samples/{slug}` | Foto sampel resolusi tinggi (`768 px`). Query `side=default|obverse|reverse`. |
| `GET` | `/api/thumbnails/{filename}` | Thumbnail koin ter-crop (`240 px`) untuk tampilan tetangga terdekat KNN. |
