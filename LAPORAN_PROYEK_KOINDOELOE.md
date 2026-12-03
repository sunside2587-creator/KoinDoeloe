# LAPORAN PROYEK PENGENALAN POLA

---

## COVER & METADATA MANDIRI

| Atribut | Keterangan |
|---|---|
| **Judul Proyek** | **KoinDoeloe: Sistem Klasifikasi dan Ensiklopedia Uang Koin Jadul Indonesia Berbasis Ekstraksi Fitur Multi-Blok 80 Dimensi dan Ensemble Hybrid SVM-RBF + K-Nearest Neighbors** |
| **Mata Kuliah** | Pengenalan Pola (Semester 5) |
| **Nama Mahasiswa** | `[Isi Nama Lengkap Mahasiswa]` |
| **NIM** | `12450112077` *(sesuaikan jika berbeda)* |
| **Kelas** | `[Isi Kelas]` |
| **Program Studi / Institusi** | `[Isi Program Studi / Universitas]` |
| **Dosen Pengampu** | `[Isi Nama Dosen Pengampu]` |
| **Repositori GitHub** | https://github.com/sunside2587-creator/KoinDoeloe |
| **Tanggal Laporan** | 3 Desember 2026 |

---

## ABSTRAK / RINGKASAN EKSEKUTIF

Identifikasi uang koin jadul Indonesia secara manual menghadapi kendala kemiripan material logam, oksidasi permukaan, variasi pencahayaan ruangan, serta perubahan sudut pemotretan. Proyek **KoinDoeloe** membangun sistem *Computer Vision* dan aplikasi web untuk mengklasifikasikan tiga jenis koin jadul Indonesia, yaitu **50 Rupiah Komodo (1991)**, **50 Rupiah Cendrawasih (1971)**, dan **1000 Rupiah Kelapa Sawit Bimetal (1993)**, menggunakan dataset mandiri sebanyak 244 citra valid dalam 59 grup `coin_id`. Pra-pemrosesan menerapkan segmentasi CIE Lab adaptif dengan ekspansi cincin luar dwi-logam, koreksi *White Balance* berbasis latar, restorasi ketajaman adaptif, dan *Smart CLAHE* pada kanal luminansi. Ekstraksi fitur menghasilkan vektor gabungan 80 dimensi yang memadukan HSV sirkular (6D), GLCM empat sudut (4D), geometri tepi (3D), tiga cincin radial konsentris (9D), Uniform LBP (10D), ORB-BoVW (16D), dan RootSIFT-BoVW (32D) dengan pembobotan diskriminan Fisher. Algoritma klasifikasi utama menggunakan ensemble **Hybrid SVM-RBF + K-Nearest Neighbors (KNN)** (`k = 13`, *euclidean*, *distance*) yang dibandingkan terhadap KNN, SVM-RBF, dan Random Forest pada eksperimen bertingkat Level 1 hingga Level 3. Evaluasi bebas kebocoran data pada *hold-out test* (`n = 46`) mencapai **Akurasi 97,83%**, **Presisi Makro 98,15%**, **Recall Makro 97,62%**, **Spesifisitas Makro 98,85%**, dan **F1-Score Makro 97,81%**, sedangkan validasi silang *5-Fold StratifiedGroupKFold Out-of-Fold* (`n = 198`) mencapai **Akurasi 99,49%** dan **F1-Score Makro 99,55%**.

---

## BAB 1: PENDAHULUAN

### 1.1 Latar Belakang

Uang koin jadul Indonesia menyimpan nilai sejarah, budaya, dan numismatik yang penting, mulai dari seri fauna tahun 1971 hingga koin dwi-logam (*bimetal*) reguler pertama tahun 1993. Dalam praktik pengenalan citra di lapangan, klasifikasi uang logam secara otomatis tergolong menantang karena beberapa faktor khas domain citra logam:

1. **Pantulan cahaya (*specular glare*) dan perbedaan temperatur lampu**: Permukaan logam kupronikel maupun aluminium-perunggu memantulkan cahaya sekitar secara kuat. Lampu ruangan kekuningan dapat membuat koin perak (misalnya 50 Rupiah Cendrawasih) tampak menyerupai warna kuningan (50 Rupiah Komodo).
2. **Struktur dua material (*bimetal*)**: Koin 1000 Rupiah Kelapa Sawit memiliki inti tengah aluminium-perunggu kuning berdiameter 18,0 mm di dalam cincin luar kupronikel perak berdiameter 26,0 mm. Segmentasi berbasis warna sederhana rawan hanya mengambil inti kuningnya saja sehingga bentuk luarnya terpotong.
3. **Variasi latar, orientasi, dan hasil pemotongan (*crop*) pengguna**: Foto dari kamera ponsel sering diambil pada sudut miring, pencahayaan kurang tajam, latar kain bermotif, atau dipotong terlalu rapat oleh pengguna.
4. **Ancaman objek non-koin (*Out-of-Distribution*)**: Pada sistem yang dipakai publik lewat web, pengguna bisa saja mengunggah gambar bukan koin (wajah, tangkapan layar, atau benda acak), sehingga sistem membutuhkan mekanisme validasi bentuk dan jarak fitur agar tidak memaksakan prediksi keliru.

Mengadaptasi metodologi eksperimen bertingkat dari penelitian *SerendibCoins* [1], proyek **KoinDoeloe** merancang pipeline pengenalan pola citra end-to-end berbasis fitur *handcrafted* 80 dimensi, klasifikasi *Hybrid SVM-RBF + KNN*, antarmuka web interaktif (React + TypeScript + FastAPI), serta basis data ensiklopedia numismatik 16 blok.

### 1.2 Rumusan Masalah

Berdasarkan latar belakang di atas, rumusan masalah pada proyek ini adalah:

1. Bagaimana merancang pra-pemrosesan dan segmentasi citra yang tahan terhadap *vignette*, latar bertekstur, hasil *crop* rapat, serta konstruksi dwi-logam pada koin 1000 Rupiah Kelapa Sawit?
2. Bagaimana mengombinasikan fitur warna, tekstur, geometri tepi, cincin radial, dan deskriptor titik kunci lokal agar mampu membedakan ketiga kelas koin secara akurat dan invarian terhadap rotasi?
3. Bagaimana performa model *Hybrid SVM-RBF + KNN* dibandingkan KNN tunggal, SVM-RBF, dan Random Forest pada skema evaluasi bebas kebocoran data (*group-aware split* dan *5-Fold StratifiedGroupKFold*) diukur dengan Akurasi, Presisi, Recall, Spesifisitas, dan F1-Score?
4. Bagaimana mengintegrasikan model terlatih beserta seluruh metrik evaluasinya ke dalam aplikasi web interaktif yang transparan dan mudah digunakan?

### 1.3 Tujuan Proyek

Tujuan dari pelaksanaan proyek ini meliputi:

1. Menyusun dataset citra uang koin jadul Indonesia yang terstruktur dengan pengelompokan `coin_id` anti-leakage untuk tiga kelas koin (50 Komodo, 50 Cendrawasih, dan 1000 Kelapa Sawit).
2. Mengimplementasikan pipeline segmentasi dan ekstraksi fitur multi-blok 80 dimensi (`HSV + GLCM + Geometri Tepi + Cincin Radial + Uniform LBP + ORB-BoVW + RootSIFT-BoVW`) beserta pembobotan diskriminan Fisher.
3. Melakukan *hyperparameter tuning* dan evaluasi menyeluruh menggunakan metrik Akurasi, Presisi, Recall, Spesifisitas, F1-Score, dan *Confusion Matrix* pada *Hold-out Test Set* serta *5-Fold Group-CV*.
4. Membangun aplikasi web **KoinDoeloe** (FastAPI + React + Vite) yang menyajikan deteksi koin secara *real-time*, editor *crop* akurat, penolak non-koin otomatis, ensiklopedia 16 blok, dan dasbor matriks evaluasi di halaman `/metodologi`.

---

## BAB 2: DATASET DAN PRA-PEMROSESAN DATA

### 2.1 Sumber & Karakteristik Data

Dataset dikumpulkan secara mandiri melalui pemotretan fisik langsung menggunakan kamera ponsel pada beberapa sesi pencahayaan berbeda (sesi malam `2026-10-05` dan sesi siang/malam `2026-11-29`) mencakup sisi depan (*obverse*) dan sisi belakang (*reverse*) untuk setiap koin. Seluruh 244 citra berhasil disegmentasi (`0` gagal segmentasi) dan dikelompokkan berdasarkan selisih waktu pemotretan (*burst gap* `<= 4` detik) ke dalam **59 grup `coin_id` unik** agar foto berurutan dari koin fisik yang sama tidak pernah terpecah antara data latih dan data uji.

**Tabel 2.1 Ringkasan Dataset dan Pembagian Group-Aware Train / Hold-out Test (80:20)**

| Kelas Dataset | Nama Koin & Tahun Emisi | Material & Karakteristik Fisik | Total Citra | Grup `coin_id` | Data Latih (*Train*) | Grup Latih | Data Uji (*Hold-out Test*) | Grup Uji |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `1000 kelapasawit` | 1000 Rupiah - Kelapa Sawit (1993) | Dwi-logam: cincin Kupronikel (26,0 mm) + inti Aluminium-Perunggu (18,0 mm), 8,60 g | 64 | 20 | 49 | 16 | 15 | 4 |
| `50 cendrawasih` | 50 Rupiah - Cendrawasih (1971) | Kupronikel putih keperakan, diameter 24,0 mm, 6,06 g | 81 | 17 | 67 | 14 | 14 | 3 |
| `50 komodo` | 50 Rupiah - Komodo (1991) | Aluminium-Perunggu kuning keemasan, diameter 20,0 mm, 3,18 g | 99 | 22 | 82 | 18 | 17 | 4 |
| **Total** | **3 Kelas Koin Jadul Indonesia** | **Seluruh citra valid (`0` gagal segmentasi)** | **244** | **59** | **198** | **48** | **46** | **11** |

Pembagian train/test dilakukan secara terstratifikasi menurut kelas dan sesi tanggal pemotretan (`group_train_test_split`, `random_state = 42`) dengan verifikasi `assert` bahwa irisan `coin_id` antara himpunan latih dan uji bernilai kosong (`0` kebocoran data).

### 2.2 Pra-pemrosesan Data

Setiap citra melewati rangkaian pra-pemrosesan terstandar pada modul `coin_classifier/segmentation.py` dan `coin_classifier/preprocessing.py`:

1. **Penyesuaian Skala Awal**: Citra beresolusi besar (misalnya `3472x4624 px`) diturunkan secara proporsional ke sisi terpanjang `1024 px` menggunakan interpolasi `cv2.INTER_AREA` untuk efisiensi komputasi sekaligus meredam derau sensor kamera.
2. **Segmentasi Koin Tahan Vignette & Ekspansi Dwi-Logam**:
   - Menghitung peta *saliency* gabungan dari selisih ruang warna **CIE Lab** lokal (bebas gradien iluminasi/*vignette*), selisih kromatisitas `(a, b)` terhadap tepi latar (efektif memisahkan koin di atas kain tenun bergaris), dan magnitudo gradien Sobel.
   - Menggunakan *Otsu thresholding* diikuti operasi morfologi *Closing* (3 iterasi) dan *Opening* (1 iterasi) dengan kernel elips, serta validasi kebulatan kontur (`circularity >= 0,68`, `circle_fill >= 0,82`, `solidity >= 0,90`, `aspect >= 0,80`, atau mode koin miring `0,62 <= aspect < 0,80`).
   - **Ekspansi Cincin Dwi-Logam (`_refine_bimetal_mask`)**: Jika kontur awal hanya menangkap inti emas koin 1000 Kelapa Sawit sementara anulus luar (`1,04r - 1,36r`) memiliki saturasi rendah (`s_ring <= 52`) dan gradien ukiran huruf tinggi (`p90 >= 24`), mask otomatis diperluas ke tepi luar cincin perak (`1,36r - 1,54r`).
   - **Jalur Fallback**: Menyediakan *Hough Circle* untuk foto berbayang pekat dan jalur *close-up* (`_try_closeup_coin_mask`) untuk hasil *crop* rapat maupun persegi panjang (`rasio >= 0,35`), sekaligus menolak gambar datar/tangkapan layar UI dan selfie.
3. **Koreksi Warna & Normalisasi Pencahayaan**:
   - **White Balance Adaptif**: Bila latar belakang mendekati netral (`14 < bg_s <= 42`, `bg_v >= 115`), kanal BGR dinormalisasi parsial (`alpha = 0,65`, gain dibatasi `0,80 - 1,24`) terhadap median piksel latar.
   - **Rektifikasi 1:1 & Kanonikal**: Area koin dipotong ke kotak `1:1` (dengan rektifikasi elips bila miring), diseragamkan ke `192x192 px`, lalu di-resize ke `256x256 px` (untuk ORB/RootSIFT/Tepi/Radial) dan `128x128 px` (untuk HSV/GLCM/LBP).
   - **Restorasi Ketajaman Adaptif (*Adaptive Deblur*)**: Citra dengan varians Laplacian di dalam mask `< 145` otomatis ditajamkan menggunakan *multi-scale unsharp masking* hanya pada kanal `V`.
   - **Smart CLAHE**: Kanal luminansi `V` dinormalisasi ke rentang persentil `[p2, p98] -> [35, 220]` dengan koreksi gamma adaptif lalu diratakan oleh *Contrast Limited Adaptive Histogram Equalization* (`clipLimit = 2,0`, `tileGridSize = 8x8`). Kanal `H` dan `S` tidak diubah agar informasi material logam tetap asli.
4. **Augmentasi Data & Penyeimbangan Kelas (*Class Balancing*)**:
   - **Augmentasi Train-Only**: Setiap 198 citra latih diaugmentasi dengan 3 rotasi kardinal eksak (`90°`, `180°`, `270°`) beserta variasi kecerahan ringan (`0,95 - 1,05`), menghasilkan `+594` sampel tambahan sehingga total data *fit* model menjadi **792 sampel**. Data uji (`n = 46`) tidak pernah diaugmentasi.
   - **Class Balancing**: Pada klasifier SVM-RBF diaktifkan `class_weight = "balanced"` agar perbedaan proporsi kelas (`64` vs `81` vs `99`) tidak menimbulkan bias ke kelas mayoritas, sedangkan KNN menggunakan pembobotan jarak `weights = "distance"`.

---

## BAB 3: EKSTRAKSI FITUR DAN METODOLOGI

### 3.1 Ekstraksi Fitur (Vektor Gabungan 80 Dimensi)

Seluruh fitur diekstraksi secara *mask-aware* (hanya piksel di dalam mask koin yang dihitung, latar belakang diabaikan sepenuhnya) pada modul `coin_classifier/features.py`.

**Tabel 3.1 Komposisi 7 Blok Fitur Gabungan (Total 80 Dimensi)**

| No | Blok Fitur | Dimensi | Nama / Deskripsi Fitur | Bobot Blok | Peran Diskriminatif Utama |
|---:|---|---:|---|---:|---|
| 1 | **HSV Sirkular** | 6D | `H_mean`, `H_std`, `S_mean`, `S_std`, `V_mean`, `V_std` | 1,00 | Membedakan logam kuning keemasan (Komodo), perak (Cendrawasih), dan variasi saturasi dwi-logam (Kelapa Sawit). |
| 2 | **GLCM Tekstur** | 4D | `contrast`, `correlation`, `energy`, `homogeneity` (16 level, $d=1$, rata-rata 4 sudut $0^\circ, 45^\circ, 90^\circ, 135^\circ$) | 1,00 | Mengukur kekasaran permukaan, kontras ukiran, dan homogenitas logam secara invarian rotasi. |
| 3 | **Geometri Tepi** | 3D | `EDGE_chord_len`, `EDGE_chord_count`, `EDGE_rad_tan_ratio` | 1,00 | Menangkap pola tepi dalam dan rasio gradien radial terhadap tangensial pada zona tepi (`0,72r - 0,95r`). |
| 4 | **3 Cincin Radial Konsentris** | 9D | Kepadatan gradien, rasio radial/tangensial, dan standar deviasi pada 3 cincin: Inti (`0,00 - 0,42r`), Tengah (`0,42 - 0,74r`), Luar (`0,74 - 0,94r`) | 0,85 | Sangat efektif menangkap transisi batas logam cincin luar dan inti tengah pada koin bimetal 1000 Kelapa Sawit serta distribusi relief tiap nominal. |
| 5 | **Uniform LBP** | 10D | Histogram *Uniform Local Binary Pattern* ($P = 8, R = 1$, 10 bin ternormalisasi L1) | 0,70 | Merepresentasikan mikro-tekstur lokal relief koin yang invarian terhadap rotasi dan perubahan eksposur linier. |
| 6 | **ORB-BoVW** | 16D | Histogram *Bag of Visual Words* (16 klaster `MiniBatchKMeans`) dari deskriptor biner ORB 256-bit (maks 500 keypoint) | 0,45 | Menangkap pola bentuk ukiran (Garuda, Komodo, Cendrawasih, Kelapa Sawit) pada resolusi `256x256 px`. |
| 7 | **RootSIFT-BoVW** | 32D | Histogram *Bag of Visual Words* (32 klaster `MiniBatchKMeans`) dari deskriptor RootSIFT 128D (maks 350 keypoint) | 0,70 | Meningkatkan ketahanan pencocokan pola relief terhadap perubahan skala, ketajaman, dan pencahayaan. |
| | **Total Fitur** | **80D** | **32D Fitur Padat + 48D Fitur BoVW** | | |

Untuk ruang warna Hue yang bersifat melingkar ($0^\circ \equiv 360^\circ$), rata-rata dan simpangan baku dihitung menggunakan statistik sirkular:

$$\bar{\theta} = \operatorname{atan2}\left(\frac{1}{N}\sum_{i=1}^{N}\sin\theta_i,\; \frac{1}{N}\sum_{i=1}^{N}\cos\theta_i\right), \quad \sigma_\theta = \sqrt{-2\ln R}$$

Sebelum klasifikasi, vektor 80D ditransformasikan secara berurutan melalui:
1. **`StandardScaler`** (di-fit hanya pada data latih asli).
2. **`BlockWeightTransformer`** (menyeimbangkan kontribusi fitur padat vs histogram BoVW).
3. **`FisherWeightTransformer`** ($\text{power} = 0,45$), yang memberi bobot lebih besar pada fitur dengan rasio varians antar-kelas terhadap intra-kelas (*Fisher Discriminant Ratio*) tinggi.

### 3.2 Pemilihan & Tuning Algoritma

Mengacu pada kerangka eksperimen bertingkat *SerendibCoins* [1], proyek ini membandingkan empat algoritma klasifikasi:

1. **K-Nearest Neighbors (KNN)** (*lazy learning*): Dilakukan pencarian *GridSearchCV* (`StratifiedGroupKFold`, 5 fold, 32 kombinasi, 160 *fits*) pada ruang hyperparameter:
   - `n_neighbors`: `[1, 3, 5, 7, 9, 11, 13, 15]`
   - `weights`: `["uniform", "distance"]`
   - `metric`: `["euclidean", "manhattan"]`
   - Aturan kestabilan (*bias-variance*): Jika selisih skor *CV Macro-F1* antar kandidat `< 1%`, dipilih nilai $k \ge 3$ terbesar agar batas keputusan lebih mulus terhadap derau. Hasil tuning terbaik menghasilkan **`k = 13`, `metric = euclidean`, `weights = distance`** (*CV Macro-F1* = `0,9760`).
   - Selain KNN 3 kelas, sistem juga melatih **KNN Sub-Kelas (6 sub-kelas)** hasil klasterisasi internal `MiniBatchKMeans(n_clusters=2)` per kelas untuk memisahkan pola sisi depan (*obverse*) dan sisi belakang (*reverse*).
2. **Support Vector Machine (SVM Kernel RBF)**: Hyperparameter `kernel = "rbf"`, `C = 10,0`, `gamma = "scale"`, `probability = True`, `class_weight = "balanced"`.
3. **Random Forest** (pembanding): `n_estimators = 200`, `random_state = 42`.
4. **Ensemble Hybrid (SVM-RBF + KNN)** (Model Aktif): Menggabungkan probabilitas terkalibrasi SVM-RBF dan KNN (gabungan KNN utama + KNN sub-kelas) dengan komposisi:

$$P_{\text{hybrid}}(y \mid x) = 0,60 \cdot P_{\text{SVM}}(y \mid x) + 0,40 \cdot P_{\text{KNN}}(y \mid x)$$

Selain model utama, sistem melatih **Sub-Pipeline Close-Up Interior** khusus foto koin yang dipotong sangat dekat hingga tepi luarnya terpotong frame (menggunakan interior `72%` dari data latih pada skala kanonik `120 px`).

### 3.3 Skema Evaluasi

Untuk menjamin validitas ilmiah dan mencegah kebocoran data (*data leakage*), diterapkan dua skema evaluasi berlapis:

1. **Hold-out Testing Set (`n = 46`, 11 grup `coin_id`)**: Sama sekali tidak disentuh selama proses *fit* codebook BoVW, *StandardScaler*, *Fisher Weight*, tuning *GridSearchCV*, maupun augmentasi.
2. **5-Fold StratifiedGroupKFold Out-of-Fold (`n = 198`, 48 grup `coin_id`)**: Seluruh transformasi (ORB-BoVW, RootSIFT-BoVW, *StandardScaler*, *BlockWeight*, *FisherWeight*, SVM, dan KNN) di-*fit* ulang secara ketat di dalam setiap *fold* latih sebelum memprediksi *fold* validasi.
3. **Benchmark Multi-Level (Level 1 sampai Level 3)**:
   - **Level 1**: Fitur padat 32D (`HSV + GLCM + Edge + Radial + LBP`).
   - **Level 2**: Fitur titik kunci lokal 48D (`ORB-BoVW + RootSIFT-BoVW`).
   - **Level 3**: Fusi kalibrasi penuh 80D + *Fisher Weighting*.
4. **Metrik Evaluasi (One-vs-Rest Multi-Kelas)**:
   - $\text{Akurasi} = \frac{\sum TP_c}{N}$ (atau per kelas $\frac{TP_c + TN_c}{N}$)
   - $\text{Presisi}_c = \frac{TP_c}{TP_c + FP_c}$
   - $\text{Recall}_c = \frac{TP_c}{TP_c + FN_c}$
   - $\text{Spesifisitas}_c = \frac{TN_c}{TN_c + FP_c}$
   - $\text{F1-Score}_c = \frac{2 \cdot \text{Presisi}_c \cdot \text{Recall}_c}{\text{Presisi}_c + \text{Recall}_c}$
5. **Gerbang Validasi Non-Koin (OOD)**: Menggabungkan batas jarak tetangga lintas-`coin_id` (`rejection_threshold = 18,5`), median Z-score fitur padat (`<= 4,2`), jumlah keypoint relief (`ORB >= 15`, `RootSIFT >= 8`), serta rentang warna logam asli.

---

## BAB 4: HASIL DAN PEMBAHASAN

### 4.1 Metrik Evaluasi

Hasil evaluasi lengkap model pada *Hold-out Testing Set* (`n = 46`) dan *5-Fold StratifiedGroupKFold Out-of-Fold* (`n = 198`) disajikan pada Tabel 4.1 hingga Tabel 4.3.

**Tabel 4.1 Matriks Evaluasi Per Kelas pada Hold-out Testing Set (`n = 46`)**

| Kelas Koin | TP | TN | FP | FN | Akurasi | Presisi | Recall | Spesifisitas | F1-Score | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 Rupiah (Kelapa Sawit) | 15 | 31 | 0 | 0 | 100,00% | 100,00% | 100,00% | 100,00% | **100,00%** | 15 |
| 50 Rupiah (Cendrawasih) | 13 | 32 | 0 | 1 | 97,83% | 100,00% | 92,86% | 100,00% | **96,30%** | 14 |
| 50 Rupiah (Komodo) | 17 | 28 | 1 | 0 | 97,83% | 94,44% | 100,00% | 96,55% | **97,14%** | 17 |
| **Rata-rata Makro (Macro Avg)** | - | - | - | - | **97,83%** | **98,15%** | **97,62%** | **98,85%** | **97,81%** | **46** |
| **Rata-rata Tertimbang (Weighted Avg)** | - | - | - | - | **97,83%** | **97,95%** | **97,83%** | **98,72%** | **97,82%** | **46** |

**Tabel 4.2 Matriks Evaluasi 5-Fold StratifiedGroupKFold Out-of-Fold (`n = 198`)**

| Kelas Koin | TP | TN | FP | FN | Akurasi | Presisi | Recall | Spesifisitas | F1-Score | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 Rupiah (Kelapa Sawit) | 49 | 149 | 0 | 0 | 100,00% | 100,00% | 100,00% | 100,00% | **100,00%** | 49 |
| 50 Rupiah (Cendrawasih) | 66 | 131 | 0 | 1 | 99,49% | 100,00% | 98,51% | 100,00% | **99,25%** | 67 |
| 50 Rupiah (Komodo) | 82 | 115 | 1 | 0 | 99,49% | 98,80% | 100,00% | 99,14% | **99,39%** | 82 |
| **Rata-rata Makro (Macro Avg)** | - | - | - | - | **99,49%** | **99,60%** | **99,50%** | **99,71%** | **99,55%** | **198** |

**Tabel 4.3 Perbandingan Benchmark Bertingkat Level 1 - Level 3 (Hold-out Test, `n = 46`)**

| Level | Set Fitur | Klasifier | Group-CV F1 | Akurasi | Presisi | Recall | Spesifisitas | F1-Score |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Level 1 | HSV + GLCM + Edge + Radial + LBP (32D) | KNN | 83,98% | 95,65% | 96,49% | 95,40% | 97,70% | 95,76% |
| Level 1 | HSV + GLCM + Edge + Radial + LBP (32D) | SVM (RBF) | 97,52% | 97,83% | 98,15% | 97,62% | 98,85% | 97,81% |
| Level 1 | HSV + GLCM + Edge + Radial + LBP (32D) | Random Forest | 98,62% | 100,00% | 100,00% | 100,00% | 100,00% | 100,00% |
| Level 1 | HSV + GLCM + Edge + Radial + LBP (32D) | Hybrid (SVM + KNN) | 96,35% | 97,83% | 98,15% | 97,62% | 98,85% | 97,81% |
| Level 2 | ORB + RootSIFT BoVW (48D) | KNN | 86,28% | 78,26% | 81,25% | 77,67% | 88,88% | 78,46% |
| Level 2 | ORB + RootSIFT BoVW (48D) | SVM (RBF) | 91,33% | 78,26% | 81,48% | 77,93% | 88,95% | 78,69% |
| Level 2 | ORB + RootSIFT BoVW (48D) | Random Forest | 87,90% | 78,26% | 78,84% | 78,67% | 88,91% | 78,71% |
| Level 2 | ORB + RootSIFT BoVW (48D) | Hybrid (SVM + KNN) | 91,13% | 82,61% | 84,26% | 82,69% | 91,10% | 83,24% |
| Level 3 | Fusion Kalibrasi Penuh (80D) | KNN | 97,60% | 97,83% | 98,15% | 97,62% | 98,85% | 97,81% |
| Level 3 | Fusion Kalibrasi Penuh (80D) | SVM (RBF) | 99,55% | 100,00% | 100,00% | 100,00% | 100,00% | 100,00% |
| Level 3 | Fusion Kalibrasi Penuh (80D) | Random Forest | 98,19% | 100,00% | 100,00% | 100,00% | 100,00% | 100,00% |
| **Level 3** | **Fusion Kalibrasi Penuh (80D)** | **Hybrid (SVM + KNN)** | **98,11%** | **100,00%** | **100,00%** | **100,00%** | **100,00%** | **100,00%** |

### 4.2 Analisis Performa & Confusion Matrix

**Tabel 4.4 Confusion Matrix Hold-out Testing Set (`n = 46`)**

| Aktual \ Prediksi | 1000 Kelapa Sawit | 50 Cendrawasih | 50 Komodo | Total Aktual |
|---|---:|---:|---:|---:|
| **1000 Kelapa Sawit** | **15** | 0 | 0 | 15 |
| **50 Cendrawasih** | 0 | **13** | 1 | 14 |
| **50 Komodo** | 0 | 0 | **17** | 17 |
| **Total Prediksi** | 15 | 13 | 18 | **46** |

Analisis dari hasil eksperimen dan *Confusion Matrix* di atas menunjukkan temuan penting berikut:

1. **Keberhasilan Sempurna pada Koin Dwi-Logam (`1000 Kelapa Sawit`)**: Baik pada *Hold-out Test* (`15/15`, `F1 = 100%`) maupun pada *5-Fold Group-CV OOF* (`49/49`, `F1 = 100%`), tidak ada satu pun misklasifikasi. Hal ini membuktikan bahwa kombinasi ekspansi cincin luar dwi-logam (`_refine_bimetal_mask`), fitur 3 cincin radial konsentris (9D), dan deviasi saturasi `S_std` mampu menangkap ciri unik konstruksi bimetal secara tegas.
2. **Kontribusi Fusi Multi-Blok (Level 1 vs Level 2 vs Level 3)**: Fitur BoVW saja (Level 2) hanya mencapai akurasi `78,26% - 82,61%` karena koin memiliki kemiripan pola sisi Garuda Pancasila. Ketika digabungkan dengan fitur warna HSV, tekstur GLCM/LBP, dan 3 cincin radial pada Level 3 (80D) disertai *Fisher Weighting*, performa melonjak menjadi `97,83% - 100,00%` di semua klasifier.
3. **Analisis Kasus Misklasifikasi (`1 dari 46` citra Hold-out)**:
   - Satu-satunya sampel yang salah terklasifikasi pada *Hold-out Test* adalah **`IMG_20261005_192645.jpg`** (`coin_id = K50CD-01`, kelas aktual `50 cendrawasih`), yang diprediksi sebagai `50 komodo` dengan probabilitas `50 komodo = 57,62%`, `50 cendrawasih = 40,71%`, dan `1000 kelapasawit = 1,66%`.
   - Pemeriksaan fitur mengungkapkan bahwa citra ini memiliki `H_mean = 21,37` dan `S_mean = 67,33` (`V_mean = 165,46`). Koin perak kupronikel normalnya berada pada saturasi rendah (`S_mean < 35`), namun karena pencahayaan lampu kuning hangat pada sesi pemotretan malam `2026-10-05` serta patina kekuningan pada permukaan koin, distribusi warnanya bergeser masuk ke wilayah koin aluminium-perunggu `50 komodo`.
   - Kasus serupa (1 dari 198 sampel) juga muncul pada *5-Fold OOF* (`66/67` untuk `50 cendrawasih`), sementara seluruh sampel `50 komodo` (`17/17` hold-out dan `82/82` OOF) mencapai *Recall* `100,00%`.

### 4.3 Visualisasi Hasil

Sistem menghasilkan dua plot visualisasi otomatis pada folder `models/` serta menyajikannya secara interaktif pada halaman web `/metodologi` (`http://127.0.0.1:8000/metodologi`):

1. **Plot Confusion Matrix (`models/confusion_matrix.png`)**: Menampilkan matriks jumlah absolut (kiri) dan ternormalisasi per kelas (kanan) untuk 3 kelas koin.
2. **Kurva Analisis Bias-Variance `Macro-F1 vs k` (`models/f1_vs_k.png`)**: Membandingkan *Train Macro-F1* terhadap *5-Fold Group-CV Macro-F1* pada nilai $k \in \{1, 3, 5, 7, 9, 11, 13, 15\}$.

**Tabel 4.5 Nilai Kurva Bias-Variance KNN (`Macro-F1 vs k`)**

| Nilai $k$ | Train Macro-F1 | 5-Fold Group-CV Macro-F1 | Catatan Pemilihan |
|---:|---:|---:|---|
| 1 | 1,0000 | 0,9771 | Rentan terhadap *outlier* |
| 3 | 1,0000 | 0,9771 | Skor tertinggi |
| 5 | 1,0000 | 0,9766 | Stabil |
| 7 | 1,0000 | 0,9766 | Stabil |
| 9 | 1,0000 | 0,9709 | Menurun tipis |
| 11 | 1,0000 | 0,9709 | Menurun tipis |
| **13** | **1,0000** | **0,9760** | **Dipilih (selisih < 1% dari maks, $k$ lebih stabil)** |
| 15 | 1,0000 | 0,9704 | Mulai *underfit* ringan |

```mermaid
flowchart LR
    A["Input Citra Koin (Upload / Kamera / Crop)"] --> B["Segmentasi CIE Lab + Ekspansi Bimetal"]
    B --> C["White Balance + Deblur Adaptif + Smart CLAHE"]
    C --> D["Ekstraksi Fitur 80D (32D Padat + 48D ORB/RootSIFT BoVW)"]
    D --> E["StandardScaler + BlockWeight + FisherWeight"]
    E --> F["Hybrid SVM-RBF (60%) + KNN (40%)"]
    F --> G{"Gerbang OOD Non-Koin"}
    G -- "Lolos" --> H["Prediksi Kelas + Ensiklopedia 16 Blok"]
    G -- "Ditolak" --> I["Peringatan: Bukan Uang Koin"]
```

![Confusion Matrix Hold-out Test](models/confusion_matrix.png)

![Kurva Bias-Variance Macro-F1 vs k](models/f1_vs_k.png)

Selain plot statis di atas, seluruh 5 metrik utama (**Akurasi 97,83%**, **Presisi 98,15%**, **Recall 97,62%**, **Spesifisitas 98,85%**, dan **F1-Score 97,81%**), tombol pemilih skema **Hold-out Test (`n=46`)** vs **5-Fold Group-CV (`n=198`)**, tabel per kelas (`TP, TN, FP, FN`), dan tabel benchmark Level 1-3 ditampilkan secara langsung melalui endpoint `GET /api/model` pada halaman web **KoinDoeloe** (`/metodologi` dan ringkasan di `/`).

---

## BAB 5: KESIMPULAN DAN SARAN

### 5.1 Kesimpulan

1. Pipeline pra-pemrosesan CIE Lab dengan ekspansi cincin luar dwi-logam (`_refine_bimetal_mask`), *White Balance* adaptif, *deblur* adaptif, dan *Smart CLAHE* berhasil mengekstraksi seluruh `244/244` citra koin (`0` gagal segmentasi) sekaligus tahan terhadap berbagai hasil *crop* pengguna dan menolak citra non-koin.
2. Fusi fitur multi-blok **80 dimensi** (`HSV + GLCM + Geometri Tepi + 3 Cincin Radial + Uniform LBP + ORB-BoVW + RootSIFT-BoVW`) dengan pembobotan diskriminan Fisher terbukti jauh lebih unggul dibanding blok fitur tunggal (Level 1 maupun Level 2).
3. Model **Hybrid SVM-RBF + KNN** memenuhi seluruh target evaluasi secara konsisten: pada *Hold-out Test* (`n = 46`) diperoleh **Akurasi 97,83%**, **Presisi Makro 98,15%**, **Recall Makro 97,62%**, **Spesifisitas Makro 98,85%**, dan **F1-Score Makro 97,81%**; sementara pada *5-Fold Group-CV OOF* (`n = 198`) diperoleh **Akurasi 99,49%** dan **F1-Score Makro 99,55%**.
4. Sistem telah terintegrasi penuh menjadi aplikasi web **KoinDoeloe** (FastAPI + React + TypeScript + Tailwind CSS v4) lengkap dengan fitur *crop* bebas distorsi, ensiklopedia 16 blok, dan visualisasi matriks evaluasi langsung di antarmuka pengguna.

### 5.2 Saran Pengembangan

1. **Penambahan Variasi Pencahayaan Netral & Hangat untuk Koin Perak**: Menambahkan lebih banyak foto koin `50 Cendrawasih` di bawah pencahayaan lampu kuning hangat dan kondisi patina tua guna menekan risiko tertukar dengan `50 Komodo`.
2. **Perluasan Kelas Koin Jadul Indonesia**: Menambahkan pecahan historis lain (misalnya 25 Rupiah Pala, 100 Rupiah Rumah Gadang, 100 Rupiah Karapan Sapi, dan 500 Rupiah Melati) dengan protokol pemotretan standar yang sama.
3. **Eksplorasi Transfer Learning CNN Ringan**: Sebagai pengembangan lanjutan, fitur *handcrafted* 80D dapat dibandingkan atau digabungkan dengan *embedding* jaringan konvolusional ringan (seperti *MobileNetV3* atau *EfficientNet-Lite*) untuk kasus foto sangat buram atau koin sangat aus.
4. **Deteksi Multi-Koin dalam Satu Foto**: Mengembangkan modul deteksi objek (seperti *Hough Multi-Circle* atau *YOLO*) agar pengguna dapat memotret beberapa keping koin sekaligus dalam satu bingkai.

---

## DAFTAR PUSTAKA

[1] N. H. Wanigasingha, E. S. Sithpahan, M. K. A. Ariyaratne, and P. R. S. De Silva, "SerendibCoins: Exploring the Sri Lankan Coins Dataset," Department of Computer Science, University of Sri Jayewardenepura, Sri Lanka.

[2] R. M. Haralick, K. Shanmugam, and I. Dinstein, "Textural Features for Image Classification," *IEEE Transactions on Systems, Man, and Cybernetics*, vol. SMC-3, no. 6, pp. 610-621, Nov. 1973.

[3] T. Ojala, M. Pietikainen, and T. Maenpaa, "Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 24, no. 7, pp. 971-987, Jul. 2002.

[4] D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints," *International Journal of Computer Vision*, vol. 60, no. 2, pp. 91-110, Nov. 2004.

[5] E. Rublee, V. Rabaud, K. Konolige, and G. Bradski, "ORB: An Efficient Alternative to SIFT or SURF," in *Proc. IEEE International Conference on Computer Vision (ICCV)*, Barcelona, Spain, Nov. 2011, pp. 2564-2571.

[6] R. Arandjelovic and A. Zisserman, "Three Things Everyone Should Know to Improve Object Retrieval," in *Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, Providence, RI, USA, Jun. 2012, pp. 2911-2918.

[7] T. Cover and P. Hart, "Nearest Neighbor Pattern Classification," *IEEE Transactions on Information Theory*, vol. 13, no. 1, pp. 21-27, Jan. 1967.

[8] C. Cortes and V. Vapnik, "Support-Vector Networks," *Machine Learning*, vol. 20, no. 3, pp. 273-297, Sep. 1995.

[9] L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, pp. 5-32, Oct. 2001.

[10] Bank Indonesia, *Peraturan Bank Indonesia (PBI) No. 4/3/PBI/2002 tentang Pencabutan dan Penarikan Uang Logam Pecahan Rp50 Tahun Emisi 1971* dan *PBI No. 8/27/PBI/2006 tentang Pencabutan dan Penarikan Uang Logam Pecahan Rp50 Tahun Emisi 1991*, Jakarta: Bank Indonesia, 2002 & 2006.

[11] Bank Indonesia, *Peraturan Bank Indonesia (PBI) No. 25/10/PBI/2023 tentang Pencabutan dan Penarikan Uang Rupiah Logam Pecahan Rp500 Tahun Emisi 1991, Rp1.000 Tahun Emisi 1993, dan Rp500 Tahun Emisi 1997 dari Peredaran*, Jakarta: Bank Indonesia, 2023.

---

## LAMPIRAN (BUKTI PENGERJAAN MANDIRI)

### A. Tautan Repositori Proyek
- **GitHub Repository**: https://github.com/sunside2587-creator/KoinDoeloe
- **Branch Utama**: `main`
- **Berkas Evaluasi & Artefak Model**: `models/metadata.json`, `models/evaluation_matrix_full.csv`, `models/confusion_matrix.png`, `models/f1_vs_k.png`, `models/knn_model.joblib`, `models/scaler.joblib`.

### B. Bukti Execution Log Pelatihan & Evaluasi (`model_trainer.py`)

Perintah yang dijalankan:
```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"
python model_trainer.py --dataset "data uang jadul\data uang jadul" --model-dir models
```

Log eksekusi aktual (`3 Desember 2026`):
```text
10:33:57 | INFO    | Ekstraksi fitur dari 'data uang jadul\data uang jadul' ...
10:33:57 | INFO    | Kelas '1000 kelapasawit': 64 file.
10:34:10 | INFO    | Kelas '50 cendrawasih': 81 file.
10:34:22 | INFO    | Kelas '50 komodo': 99 file.
10:34:37 | INFO    | Ekstraksi selesai: 244 valid (59 grup coin_id), 0 dilewati.
10:34:37 | INFO    | Distribusi kelas valid:
label
50 komodo           99
50 cendrawasih      81
1000 kelapasawit    64
10:34:37 | INFO    | Group-aware split -> Train: 198 sampel (48 grup) | Test: 46 sampel (11 grup)
10:34:55 | INFO    | Augmentasi train-only: +594 sampel rotasi kardinal (total fit=792).
10:35:26 | INFO    | Sub-pipeline close-up interior berhasil dilatih.
10:35:26 | INFO    | Best params      : {'metric': 'euclidean', 'n_neighbors': 13, 'weights': 'distance'}
10:35:26 | INFO    | Best CV Macro-F1 : 0.9760
10:35:26 | INFO    | Rejection thresh : 18.5000 (max_z=7.50, max_s=181.1)
10:35:29 | INFO    | Benchmark bertingkat disimpan:
  level                               features         classifier  cv_macro_f1  test_accuracy  test_precision  test_recall  test_specificity  test_macro_f1
Level 1 HSV + GLCM + Edge + Radial + LBP (32D)                KNN       0.8398         0.9565          0.9649       0.9540            0.9770         0.9576
Level 1 HSV + GLCM + Edge + Radial + LBP (32D)          SVM (RBF)       0.9752         0.9783          0.9815       0.9762            0.9885         0.9781
Level 1 HSV + GLCM + Edge + Radial + LBP (32D)      Random Forest       0.9862         1.0000          1.0000       1.0000            1.0000         1.0000
Level 1 HSV + GLCM + Edge + Radial + LBP (32D) Hybrid (SVM + KNN)       0.9635         0.9783          0.9815       0.9762            0.9885         0.9781
Level 2              ORB + RootSIFT BoVW (48D)                KNN       0.8628         0.7826          0.8125       0.7767            0.8888         0.7846
Level 2              ORB + RootSIFT BoVW (48D)          SVM (RBF)       0.9133         0.7826          0.8148       0.7793            0.8895         0.7869
Level 2              ORB + RootSIFT BoVW (48D)      Random Forest       0.8790         0.7826          0.7884       0.7867            0.8891         0.7871
Level 2              ORB + RootSIFT BoVW (48D) Hybrid (SVM + KNN)       0.9113         0.8261          0.8426       0.8269            0.9110         0.8324
Level 3           Fusion Kalibrasi Penuh (80D)                KNN       0.9760         0.9783          0.9815       0.9762            0.9885         0.9781
Level 3           Fusion Kalibrasi Penuh (80D)          SVM (RBF)       0.9955         1.0000          1.0000       1.0000            1.0000         1.0000
Level 3           Fusion Kalibrasi Penuh (80D)      Random Forest       0.9819         1.0000          1.0000       1.0000            1.0000         1.0000
Level 3           Fusion Kalibrasi Penuh (80D) Hybrid (SVM + KNN)       0.9811         1.0000          1.0000       1.0000            1.0000         1.0000
10:35:30 | INFO    | ============================================================
10:35:30 | INFO    | HASIL EVALUASI HOLD-OUT TESTING SET (n=46)
10:35:30 | INFO    | Akurasi      : 0.9783 (target >= 0.85) OK
10:35:30 | INFO    | Presisi Makro: 0.9815 | Recall Makro: 0.9762 | Spesifisitas Makro: 0.9885
10:35:30 | INFO    | Macro-F1     : 0.9781 (target >= 0.85) OK
10:35:30 | INFO    |
                            precision    recall  f1-score   support

1000 Rupiah (Kelapa Sawit)     1.0000    1.0000    1.0000        15
   50 Rupiah (Cendrawasih)     1.0000    0.9286    0.9630        14
        50 Rupiah (Komodo)     0.9444    1.0000    0.9714        17

                  accuracy                         0.9783        46
                 macro avg     0.9815    0.9762    0.9781        46
              weighted avg     0.9795    0.9783    0.9782        46

10:35:30 | INFO    | Confusion Matrix (baris=aktual, kolom=prediksi) ['1000 kelapasawit', '50 cendrawasih', '50 komodo']:
[[15  0  0]
 [ 0 13  1]
 [ 0  0 17]]
10:35:32 | INFO    | OOF 5-Fold Group-CV (n=198) -> Acc=0.9949, Prec=0.9960, Rec=0.9950, Spec=0.9971, F1=0.9955
10:35:33 | INFO    | Artefak disimpan di: C:\Users\Martrio\Documents\TUGAS KULIAH SEM 5\pengenalan pola\klasifikasi uang jadul\models
```

### C. Bukti Verifikasi Live REST API & Frontend (`http://127.0.0.1:8000`)

```text
TEST SUMMARY: {'test_size': 46, 'accuracy': 0.9783, 'macro_precision': 0.9815, 'macro_recall': 0.9762, 'macro_specificity': 0.9885, 'macro_f1': 0.9781}
  CLASS: 1000 Rupiah (Kelapa Sawit) TP/TN/FP/FN= (15, 31, 0, 0) acc= 1.0 prec= 1.0 rec= 1.0 spec= 1.0 f1= 1.0
  CLASS: 50 Rupiah (Cendrawasih) TP/TN/FP/FN= (13, 32, 0, 1) acc= 0.9783 prec= 1.0 rec= 0.9286 spec= 1.0 f1= 0.963
  CLASS: 50 Rupiah (Komodo) TP/TN/FP/FN= (17, 28, 1, 0) acc= 0.9783 prec= 0.9444 rec= 1.0 spec= 0.9655 f1= 0.9714
CV_OOF SUMMARY: {'test_size': 198, 'accuracy': 0.9949, 'macro_precision': 0.996, 'macro_recall': 0.995, 'macro_specificity': 0.9971, 'macro_f1': 0.9955}
LIVE /metodologi HTML OK
```
