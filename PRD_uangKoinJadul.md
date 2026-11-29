# Product Requirements Document (PRD)

**Nama Proyek:** Sistem Klasifikasi Uang Koin Jadul (Numismatic CV)  
**Versi Dokumen:** 5.0 (Penyesuaian dengan Jurnal Rujukan)  
**Platform/Bahasa:** Python 3.x  
**Metode Klasifikasi Utama:** K-Nearest Neighbors (KNN) — *lazy learning*  
**Jurnal Rujukan:** Wanigasingha, N.H., Sithpahan, E.S., Ariyaratne, M.K.A., & De Silva, P.R.S. *"SerendibCoins: Exploring the Sri Lankan Coins Dataset."* Department of Computer Science, University of Sri Jayewardenepura (berkas `ds-paper-932.pdf`).  
**Status:** Ready for Development  

---

## Riwayat Revisi

| Versi | Perubahan Utama |
|-------|-----------------|
| 3.0 | Klasifikasi menggunakan SVM Kernel RBF, tuning `C` & `gamma`. |
| 4.0 | Model diganti menjadi **KNN**. Tuning `n_neighbors`, `weights`, `metric`. Aturan anti *data leakage*, opsi *rejection*, contoh hitung manual KNN. |
| 5.0 | **Disesuaikan dengan jurnal rujukan:** (1) Kelas disesuaikan dengan dataset nyata — **4 kelas = 2 nominal × 2 versi/emisi**, mengikuti skema *denomination × old/new* pada jurnal. (2) Protokol akuisisi citra & **metadata per koin** (ID unik, tahun, kondisi, berat, diameter). (3) Tambahan **fitur ORB** (*Oriented FAST and Rotated BRIEF*) seperti Level 1 jurnal. (4) **Data augmentation** (rotasi 20°, brightness, zoom). (5) Desain eksperimen **bertingkat (multi-level)** dengan KNN sebagai model utama serta SVM & Random Forest sebagai pembanding. (6) Metrik per kelas (accuracy, precision, recall, F1) seperti jurnal. |

---

## 1. Tujuan & Ruang Lingkup

Membangun sistem *Computer Vision* berbasis *Machine Learning* untuk mengklasifikasikan uang koin jadul Indonesia secara otomatis. Sistem menggabungkan **fitur warna (HSV)**, **fitur tekstur (GLCM)**, dan **fitur titik kunci/relief (ORB)** — mengadopsi Level 1 jurnal rujukan — lalu mengklasifikasikannya dengan **K-Nearest Neighbors (KNN)**.

Mengikuti jurnal, proyek ini juga diposisikan sebagai **kontribusi dataset koin regional** (koin jadul Indonesia) yang terdokumentasi dengan baik dan dapat direproduksi.

### 1.1 Target Kelas (Classes)

Mengikuti struktur jurnal (*denomination × version*: Rs1/Rs2/Rs5/Rs10 × Old/New), kelas disusun sebagai **2 nominal × 2 versi desain**:

| Kode Folder | Nominal | Versi / Relief | Catatan Karakteristik Visual |
|-------------|---------|----------------|------------------------------|
| `50 komodo` | 50 Rupiah | Komodo | Warna kuning keemasan (seri emisi 1991). Pasangan paling rawan tertukar dengan `100 karapan sapi` karena warna & material serupa. |
| `50 cendrawasih` | 50 Rupiah | Burung Cendrawasih | Relief burung; warna keperakan. |
| `100 koin` | 100 Rupiah | Rumah Gadang | Relief bangunan Rumah Gadang; warna keperakan. *(Disarankan rename folder → `100 rumah gadang` agar konsisten.)* |
| `100 karapan sapi` | 100 Rupiah | Karapan Sapi | Warna kuning keemasan (seri emisi 1991). |

> [!NOTE]
> Tahun emisi dan material setiap koin **wajib diverifikasi dan dicatat di metadata** (Bagian 2.3), bukan diasumsikan, sebagaimana jurnal mencatat *year of minting* dan kondisi tiap koin.

### 1.2 Di Luar Ruang Lingkup (Out of Scope)
* **Custom CNN** (Level 3 jurnal) — tidak dikerjakan karena fokus mata kuliah adalah pengenalan pola dengan fitur *handcrafted* + KNN. Dicatat sebagai *future work*.
* Deteksi koin palsu dan klasifikasi multi-koin dalam satu citra.

---

## 2. Kebutuhan Data & Akuisisi Citra (Mengadopsi Metode Ilmiah Jurnal)

Jurnal menerapkan 4 tahap sistematis: **Selection of Coin → Imaging Methodology → Metadata Documentation → Data Validation & Quality Control.** PRD ini mengadopsi keempatnya.

### 2.1 Seleksi Koin (Selection of Coin)
* Setiap kelas **minimal 5–10 koin fisik berbeda** (bukan banyak foto dari 1 koin yang sama).
* Variasi kondisi wajib terwakili, mengikuti Figure 2 jurnal: **baru/bersih, aus (*worn*), berkarat/teroksidasi (*rusted/corroded*), penyok/tergores (*dented*)**.
* Target jumlah: **≥ 100 citra asli per kelas** sebelum augmentasi.

### 2.2 Protokol Pemotretan (Imaging Methodology)
| Parameter | Ketentuan (diadaptasi dari jurnal) |
|-----------|-----------------------------------|
| Kamera | Kamera/HP yang **sama** untuk seluruh dataset, resolusi ≥ 12 MP, fokus tetap. Hindari sumber lain (misal: gambar terkompresi WhatsApp `IMG-...-WA00xx.jpg`). |
| Jarak | **Jarak kamera–koin tetap** untuk seluruh foto (gunakan tripod/penyangga). Wajib jika fitur ukuran (Bagian 3, Fitur D) dipakai. |
| Pencahayaan | **Diffused lighting** (lightbox) untuk meminimalkan bayangan dan pantulan. |
| Latar | Netral, **tidak memantulkan cahaya** (*non-reflective*), kontras dengan koin (hitam matte/hijau polos). |
| Rasio citra | **1:1** (persegi) agar dimensi seragam. |
| Sisi koin | **Obverse (depan) dan reverse (belakang)** untuk setiap koin fisik. Sudut miring (*tilted*) ringan boleh ditambahkan untuk variasi tekstur. *Side view (tebal koin) tidak dipakai* karena pipeline segmentasi mengasumsikan koin tampak melingkar. |
| Ukuran koin di frame | Koin boleh tidak memenuhi frame demi menjaga ketajaman fokus (sesuai jurnal), namun **area koin ≥ 10% citra**. *Saat ini 6 citra `50 cendrawasih` gagal segmentasi karena area koin hanya 3–4% citra.* |

### 2.3 Dokumentasi Metadata (Metadata Documentation)
Setiap citra dicatat dalam `metadata_dataset.csv`:

| Kolom | Contoh | Fungsi |
|-------|--------|--------|
| `file` | `IMG_20261005_192444.jpg` | Nama berkas |
| `coin_id` | `K100-03` | **ID unik koin fisik** (dipakai sebagai `group_id` anti-leakage) |
| `label` | `100 karapan sapi` | Kelas |
| `denomination` | `100` | Nominal |
| `version` | `karapan_sapi` | Versi desain |
| `year` | `1991` | Tahun emisi tertera di koin |
| `side` | `obverse` / `reverse` | Sisi koin |
| `condition` | `baru` / `aus` / `karat` / `penyok` | Kondisi fisik |
| `weight_g` | `4.37` | Berat (timbangan presisi) — opsional |
| `diameter_mm` | `24.9` | Diameter (jangka sorong/caliper) — opsional |
| `session_id` | `S03` | Sesi pemotretan |

### 2.4 Validasi & Kontrol Kualitas (Data Validation & QC)
* Buang/ulangi foto blur, *overexposed*, atau terpotong.
* Hapus duplikat persis (hash berkas) dan tandai foto *burst* hampir-identik dengan `coin_id`/`session_id` yang sama.
* Citra yang **Gagal Segmentasi** otomatis wajib di-*crop* manual (jurnal melakukan *manual cropping* untuk seluruh citra) atau difoto ulang.
* Laporan QC: jumlah citra per kelas, per kondisi, per sisi, dan per `coin_id`.

### 2.5 Struktur Direktori Dataset (Mengikuti Figure 4 Jurnal)
```text
dataset/
├── raw/                          # Citra asli, satu subfolder per kelas
│   ├── 50 komodo/
│   ├── 50 cendrawasih/
│   ├── 100 rumah gadang/
│   └── 100 karapan sapi/
├── metadata_dataset.csv
└── splits/
    ├── train.csv                 # Daftar file + coin_id (hasil group-aware split)
    └── test.csv                  # Hold-out test, tidak disentuh saat tuning
```

### 2.6 Pembagian Data (Anti Data Leakage — Wajib untuk KNN)
* **Hold-out Test Set (20%)** dipisah **berdasarkan `coin_id`** (`StratifiedGroupKFold`/*group shuffle split*): satu koin fisik hanya muncul di *train* **atau** *test*.
* **Stratified Group K-Fold (k=5)** pada data latih untuk tuning hyperparameter.
* Alasan: KNN memprediksi berdasarkan kemiripan langsung. Foto *burst* dari koin yang sama di *train* dan *test* membuat model "menyontek". Hasil uji internal pada `features.csv`: Macro-F1 KNN turun dari **~98%** (split acak) menjadi **~86%** (split per sesi foto).

---

## 3. Alur Kerja Sistem (System Pipeline)

```mermaid
flowchart LR
    A["Citra Koin"] --> B["Preprocessing & Segmentasi"]
    B --> C["Augmentasi (train saja)"]
    C --> D1["Fitur A: HSV (6)"]
    C --> D2["Fitur B: GLCM (4)"]
    C --> D3["Fitur C: ORB-BoVW (K)"]
    D1 --> E["Feature Fusion + Scaling"]
    D2 --> E
    D3 --> E
    E --> F["KNN"]
    F --> G["Label + Confidence + k Tetangga"]
```

### Tahap 1: Preprocessing & Segmentasi
Jurnal menerapkan: *resizing, grayscale conversion, contrast adjustment, background removal*, dan *cropping*.

1. **Downscale awal:** Citra besar diperkecil (sisi terpanjang 1024 px) demi kecepatan.
2. **Background Removal (Masking):** *Otsu's Thresholding* + *Morphological Operations* (Opening → Closing) → kontur terbesar diisi penuh menjadi *binary mask*.
3. **Contrast Adjustment:** CLAHE pada channel *Value* (HSV) untuk meratakan pantulan cahaya (*glare*) pada permukaan logam.
4. **Cropping (otomatis, fallback manual):** Potong koin berdasarkan *bounding box* mask, dibuat **persegi (1:1)**. Bila segmentasi gagal, gunakan *crop* manual seperti jurnal.
5. **Resizing:** Ke **128×128 px** untuk HSV & GLCM (sama dengan ukuran input jurnal), dan **256×256 px** untuk ORB (lihat catatan Fitur C).
6. **Grayscale Conversion:** Untuk GLCM dan ORB.

### Tahap 2: Data Augmentation (Mengadopsi Figure 3 Jurnal)
Diterapkan **hanya pada data latih, setelah split**, dan setiap citra hasil augmentasi **mewarisi `coin_id`** citra asalnya.

| Teknik | Parameter | Tujuan |
|--------|-----------|--------|
| Rotasi | Kelipatan **20°** (0°, 20°, …, 340°) | Variasi orientasi koin & teks pada koin |
| Brightness | Acak, faktor **0.7–1.3** | Simulasi cahaya terang/redup |
| Zoom In / Zoom Out | Acak, skala **0.9–1.1** | Simulasi koin tidak terpusat / sedikit tidak fokus |
| Flip | **Tidak dipakai** | Membalik relief/teks koin menghasilkan desain yang tidak ada di dunia nyata |

> [!WARNING]
> **Augmentasi sebelum split dilarang.** Untuk KNN, salinan hasil rotasi dari citra uji yang masuk ke data latih akan menjadi tetangga terdekatnya sendiri sehingga akurasi palsu mendekati 100%.

> [!NOTE]
> Fitur HSV (statistik global) dan GLCM (rata-rata 4 sudut) hampir invarian terhadap rotasi, sehingga manfaat rotasi terutama pada fitur ORB. Augmentasi **brightness** paling berdampak bagi ketahanan fitur warna `V_mean`/`V_std`. Bidang kosong akibat rotasi diisi warna latar dan tetap dikenai mask.

### Tahap 3: Ekstraksi Fitur (Hanya pada Area Mask)

**Fitur A: Warna & Material (HSV) — 6 dimensi** *(dipertahankan dari v4.0)*
* `H_mean`, `H_std` — Membedakan material (kuning keemasan vs keperakan). Dihitung secara **sirkular** (0° = 180° pada OpenCV).
* `S_mean`, `S_std` — Tingkat oksidasi/karat.
* `V_mean`, `V_std` — Kecerahan akibat keausan/kotoran.

**Fitur B: Tekstur & Relief (GLCM) — 4 dimensi** *(dipertahankan dari v4.0)*
* Parameter: $d=1$, sudut $0^\circ, 45^\circ, 90^\circ, 135^\circ$, *gray levels* = 16.
* `Contrast`, `Correlation`, `Energy`, `Homogeneity` (rata-rata 4 sudut).

**Fitur C: Titik Kunci & Pola Relief (ORB + Bag of Visual Words) — K dimensi** *(BARU, Level 1 jurnal)*
* **Alasan adopsi:** Jurnal memakai ORB untuk membedakan nominal berdasarkan *"unique patterns and textures"*. Pada proyek ini, ORB dibutuhkan untuk memisahkan pasangan **berwarna sama** — `50 komodo` vs `100 karapan sapi` — yang tidak dapat dibedakan oleh HSV, karena perbedaannya ada pada **bentuk relief** (hewan komodo vs sapi & joki, angka 50 vs 100).
* **Proses:**
  1. Deteksi keypoint & descriptor ORB pada citra grayscale 256×256, **dibatasi oleh mask koin** (`orb.detectAndCompute(gray, mask)`).
  2. Parameter awal: `nfeatures=500`, `scaleFactor=1.2`, `nlevels=8`, `edgeThreshold=15`, `patchSize=15`.
  3. Descriptor biner 32 byte di-*unpack* menjadi vektor 256 bit (0/1).
  4. **Codebook (visual vocabulary):** `MiniBatchKMeans` dengan **K = 64** cluster (di-*tuning*: 32/64/128), **dilatih hanya pada data latih** di setiap fold.
  5. Setiap citra direpresentasikan sebagai **histogram frekuensi visual word (K dimensi)**, dinormalisasi L1.
  6. Citra dengan 0 keypoint → histogram nol + dicatat di laporan ekstraksi.
* **Catatan implementasi:**
  * Jurnal hanya menyebut descriptor ORB *"converted into fixed-size feature vectors"* tanpa merinci caranya. PRD ini memilih **Bag of Visual Words (BoVW)** sebagai teknik standar yang terdokumentasi luas.
  * ORB tidak dijalankan di 128×128: dengan nilai default `edgeThreshold=31`, area deteksi hanya tersisa ±66 px di tengah sehingga relief tepi koin (angka nominal, tulisan) terbuang.
  * ORB bersifat **invarian rotasi** — cocok untuk koin yang difoto dengan orientasi acak.

**Fitur D: Ukuran Koin — 1 dimensi** *(OPSIONAL, terinspirasi pencatatan diameter di jurnal)*
* `diameter_px` = diameter ekuivalen kontur mask (sebelum resize).
* **Hanya valid** bila seluruh foto diambil pada **jarak kamera tetap** (Bagian 2.2). Jika tidak, fitur ini wajib dimatikan karena menyesatkan.

### Tahap 4: Feature Fusion, Scaling & Klasifikasi (KNN)

1. **Feature Fusion:** `[HSV (6) | GLCM (4) | ORB-BoVW (K)]` → total **10 + K** dimensi (default 74). Urutan fitur **wajib** identik antara training dan inference.

2. **Feature Scaling (KRITIS untuk KNN):** `StandardScaler` per fitur. Tanpa scaling, rentang `V_mean` (±162–208) akan mendominasi `GLCM_energy` (±0,14–0,72). *Hasil uji internal: Macro-F1 KNN turun dari 95,0% menjadi 89,2% tanpa scaling.*

3. **Block Weighting (wajib saat fusion):** Karena blok ORB-BoVW (64 dimensi) jauh lebih banyak dari blok HSV+GLCM (10 dimensi), tanpa penyeimbangan jarak Euclidean akan didominasi ORB. Setiap blok dikalikan $1/\sqrt{d_{blok}}$ setelah scaling sehingga kontribusi tiap blok terhadap jarak setara. Alternatif: **PCA** (`n_components=0.95`) setelah scaling.

4. **Pipeline tunggal (anti-leakage):** Codebook, scaler, block weighting, dan KNN dibungkus dalam satu `sklearn.pipeline.Pipeline` agar seluruh proses `fit` hanya memakai data latih di setiap fold.

5. **Model Klasifikasi Utama: K-Nearest Neighbors** (`KNeighborsClassifier`).
   * **Lazy learning:** `fit()` hanya menyimpan vektor fitur latih + label; seluruh komputasi terjadi saat prediksi.
   * **Prediksi:** hitung jarak citra uji ke semua sampel latih → ambil $k$ terdekat → *voting* → kelas terbanyak = prediksi, proporsi suara = *confidence*.
   * **Dukungan jurnal:** KNN diuji pada Level 1 (ORB) dengan akurasi ±0,88 dan F1 0,84–0,96, serta Level 2 (MobileNetV2) dengan klasifikasi sempurna.

6. **Hyperparameter Tuning:** `GridSearchCV` (CV = `StratifiedGroupKFold`, k=5, `scoring="f1_macro"`):

   | Parameter | Kandidat | Keterangan |
   |-----------|----------|------------|
   | `bovw__n_clusters` | `[32, 64, 128]` | Ukuran codebook ORB |
   | `knn__n_neighbors` | `[1, 3, 5, 7, 9, 11, 13, 15]` | Ganjil, batas atas ≈ $\sqrt{n_{train}}$ |
   | `knn__weights` | `["uniform", "distance"]` | `distance` membantu memecah seri |
   | `knn__metric` | `["euclidean", "manhattan"]` | Manhattan lebih tahan *outlier* |

   * Bila skor CV setara (selisih < 1%), pilih **$k$ yang lebih besar** (lebih stabil).
   * Simpan kurva **Macro-F1 vs $k$** sebagai analisis *bias–variance*.

7. **(Opsional) Rejection koin asing:** Jika rata-rata jarak ke $k$ tetangga > persentil ke-95 jarak *intra-class* data latih → label **"Tidak Dikenali"**.

### Tahap 5: Desain Eksperimen Bertingkat (Mengadopsi Struktur 3-Level Jurnal)

Jurnal membandingkan beberapa teknik ekstraksi fitur dengan klasifier yang sama. PRD ini mengadopsi pola tersebut dengan **KNN sebagai model utama** dan **SVM (RBF) & Random Forest sebagai pembanding**, seluruhnya dievaluasi dengan split dan metrik yang identik.

| Level | Fitur | Klasifier | Status |
|-------|-------|-----------|--------|
| **Level 1** | HSV + GLCM (10D) — *baseline proyek* | **KNN**, SVM, RF | Wajib |
| **Level 2** | ORB-BoVW (K D) — *replikasi Level 1 jurnal* | **KNN**, SVM, RF | Wajib |
| **Level 3** | HSV + GLCM + ORB-BoVW (10+K D) — *fusion* | **KNN**, SVM, RF | Wajib (kandidat model final) |
| Level 4 | MobileNetV2 *feature extractor* (pre-trained ImageNet, tanpa *classification head*, *global average pooling* → 1280D) — *replikasi Level 2 jurnal* | **KNN**, SVM, RF | Opsional |

* **Model final** = konfigurasi KNN dengan Macro-F1 CV tertinggi (biasanya Level 3).
* Hasil Level 2 dibandingkan dengan temuan jurnal (KNN ±0,88; SVM ±0,92; RF ±0,74 pada fitur ORB).
* Level 4 butuh TensorFlow/PyTorch (berat & berisiko diblokir Windows Smart App Control seperti scikit-learn sebelumnya) — jalankan di Google Colab bila perlu.

### Tahap 6: Penyimpanan Artefak & Inference
* **Artefak:**
  * `knn_model.joblib` — `Pipeline` lengkap (codebook ORB + Scaler + block weighting + KNN). *Karena lazy learner, file berisi seluruh data latih.*
  * `metadata.json` — daftar kelas, urutan fitur, konfigurasi ekstraktor (termasuk parameter ORB), hyperparameter terbaik, skor CV, hasil tiap level eksperimen, dan ambang *rejection* (bila dipakai).
* **Inference:** Mengembalikan label, *confidence* (`predict_proba`), dan **daftar $k$ tetangga terdekat** (nama file, `coin_id`, jarak) sebagai penjelasan.

---

## 4. Metrik Evaluasi (Success Metrics)

Mengikuti jurnal (*accuracy, precision, recall, F1-score* per kelas + *confusion matrix*), dievaluasi pada **Hold-out Test Set yang dipisah per `coin_id`**:

| Metrik | Target | Keterangan |
|--------|--------|------------|
| **Macro F1-Score** | **≥ 85%** | Metrik utama (setara rentang F1 KNN pada jurnal: 0,84–0,96) |
| **Akurasi keseluruhan** | **≥ 85%** | Pembanding: KNN jurnal Level 1 ±0,88 |
| **Precision, Recall, F1 per kelas** | Tiap kelas ≥ 80% | Divisualisasikan sebagai grafik batang per kelas seperti Figure 6 jurnal |
| **Confusion Matrix** | — | Fokus pasangan rawan: `50 komodo` ↔ `100 karapan sapi` (sama-sama kuning) dan `50 cendrawasih` ↔ `100 rumah gadang` (sama-sama perak) |

**Analisis tambahan:**
* **Tabel perbandingan Level 1–3 (dan 4)** × **KNN/SVM/RF**.
* **Analisis tetangga salah klasifikasi:** tampilkan $k$ tetangga terdekat untuk setiap kesalahan prediksi.
* **Analisis per kondisi koin** (baru/aus/karat/penyok) menggunakan kolom `condition` di metadata.
* **Validasi kewajaran:** Akurasi ~100% wajib dicek ulang terhadap kebocoran `coin_id` atau augmentasi.

---

## 5. Kebutuhan Library Python (Dependencies)

```text
# requirements.txt
opencv-python>=4.5.0      # Preprocessing, segmentasi, CLAHE, ORB (cv2.ORB_create), augmentasi
scikit-image>=0.19.0      # GLCM (graycomatrix/graycoprops)
scikit-learn>=1.0.0,<1.6  # KNeighborsClassifier, SVC, RandomForest, MiniBatchKMeans (codebook BoVW),
                          # StandardScaler, PCA, Pipeline, GridSearchCV, StratifiedGroupKFold, metrik
numpy>=1.21.0             # Manipulasi array numerik
pandas>=1.3.0             # Metadata dataset & pelaporan metrik
joblib>=1.1.0             # Save/load pipeline KNN
matplotlib>=3.4.0         # Confusion matrix, grafik metrik per kelas, kurva F1 vs k

# Opsional (Level 4 - MobileNetV2), disarankan di Google Colab:
# tensorflow>=2.10
```

---

## 6. Pemetaan Jurnal Rujukan → PRD

| Aspek di Jurnal | Status di PRD | Keterangan |
|-----------------|---------------|------------|
| Struktur kelas *denomination × old/new* | ✅ Diadopsi | 2 nominal (50, 100) × 2 versi desain |
| Seleksi koin beragam kondisi (baru, aus, karat, penyok) | ✅ Diadopsi | Bagian 2.1 |
| Kamera tetap, jarak tetap, cahaya difus, latar non-reflektif, rasio 1:1 | ✅ Diadopsi | Bagian 2.2 |
| Foto obverse, reverse, tilted | ✅ Diadopsi sebagian | *Side view* tidak dipakai (tidak kompatibel dengan segmentasi melingkar) |
| Metadata: ID unik, tahun, kondisi, berat, dimensi | ✅ Diadopsi | Bagian 2.3; `coin_id` sekaligus dipakai untuk split anti-leakage |
| Preprocessing: resize, grayscale, contrast, background removal | ✅ Diadopsi | Tahap 1 |
| Manual cropping | 🔄 Diadaptasi | Crop otomatis berbasis mask, manual hanya sebagai fallback |
| Augmentasi: rotasi 20°, brightness, zoom | ✅ Diadopsi | Tahap 2 |
| Augmentasi: flipping | ❌ Tidak diadopsi | Membalik relief/teks menghasilkan citra koin yang tidak realistis |
| Struktur folder Train/Validation | 🔄 Diadaptasi | Split berbasis `coin_id` di `splits/*.csv` agar bebas leakage |
| Level 1: ORB → KNN/SVM/RF | ✅ Diadopsi | Fitur C + Level 2 eksperimen |
| Level 2: MobileNetV2 → KNN/SVM/RF | ⚪ Opsional | Level 4 eksperimen |
| Level 3: Custom CNN | ❌ Out of scope | *Future work* |
| Metrik accuracy, precision, recall, F1, confusion matrix | ✅ Diadopsi | Bagian 4 |
| — | ➕ Tambahan PRD | Fitur HSV + GLCM, StandardScaler, block weighting, group-aware CV, rejection |

---

## Lampiran A: Contoh Perhitungan Manual KNN

**Rumus jarak** antara citra uji $x$ dan sampel latih $y$ (setelah *standard scaling*, $z = \frac{x - \mu}{\sigma}$):

$$
d_{Euclidean}(x, y) = \sqrt{\sum_{i=1}^{n} (x_i - y_i)^2}
\qquad
d_{Manhattan}(x, y) = \sum_{i=1}^{n} |x_i - y_i|
$$

**Ilustrasi** (disederhanakan menjadi 2 fitur ter-scale: `H_mean` dan `GLCM_contrast`, $k=3$):

| Sampel Latih | `H_mean` (z) | `Contrast` (z) | Kelas | Jarak ke Uji (0.90, -0.20) |
|--------------|--------------|----------------|-------|-----------------------------|
| A | 1.00 | -0.10 | 50 Komodo | $\sqrt{0.10^2 + 0.10^2} = 0.141$ |
| B | 0.80 | -0.50 | 50 Komodo | $\sqrt{0.10^2 + 0.30^2} = 0.316$ |
| C | -0.60 | 0.40 | 50 Cendrawasih | $\sqrt{1.50^2 + 0.60^2} = 1.616$ |
| D | 0.50 | 0.10 | 100 Karapan Sapi | $\sqrt{0.40^2 + 0.30^2} = 0.500$ |

* **3 tetangga terdekat:** A (0.141), B (0.316), D (0.500).
* **Uniform voting:** Komodo = 2, Karapan Sapi = 1 → **Prediksi: 50 Komodo** (confidence 2/3 ≈ 67%).
* **Distance-weighted voting** ($w = 1/d$): Komodo = 7.09 + 3.16 = 10.25; Karapan Sapi = 2.00 → **Prediksi: 50 Komodo** (confidence 10.25 / 12.25 ≈ 84%).

## Lampiran B: Contoh Representasi ORB Bag of Visual Words

Misal codebook berukuran $K = 4$ (praktiknya 64) dan sebuah citra koin menghasilkan 10 descriptor ORB. Setiap descriptor dipetakan ke *visual word* (centroid K-Means) terdekat berdasarkan jarak:

| Visual Word | VW1 | VW2 | VW3 | VW4 |
|-------------|-----|-----|-----|-----|
| Jumlah descriptor | 4 | 1 | 3 | 2 |
| Histogram ternormalisasi L1 | 0.40 | 0.10 | 0.30 | 0.20 |

Vektor `[0.40, 0.10, 0.30, 0.20]` inilah Fitur C yang digabungkan dengan 10 fitur HSV+GLCM sebelum masuk ke KNN.

---

## Referensi

1. Wanigasingha, N.H., Sithpahan, E.S., Ariyaratne, M.K.A., & De Silva, P.R.S. *SerendibCoins: Exploring the Sri Lankan Coins Dataset.* Department of Computer Science, Faculty of Applied Sciences, University of Sri Jayewardenepura, Sri Lanka.
2. ES Sithpahan (2024). *Sri Lankan Coins Dataset.* Kaggle. https://www.kaggle.com/datasets/sandupaegodage/sri-lankan-coin-dataset
3. Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011). *ORB: An efficient alternative to SIFT or SURF.* IEEE International Conference on Computer Vision (ICCV).
4. Haralick, R.M., Shanmugam, K., & Dinstein, I. (1973). *Textural Features for Image Classification.* IEEE Transactions on Systems, Man, and Cybernetics.
