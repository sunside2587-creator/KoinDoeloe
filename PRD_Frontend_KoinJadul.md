# Product Requirements Document (PRD) — Frontend

**Nama Produk:** NUMISMA — Web Identifikasi Uang Koin Jadul  
**Versi Dokumen:** 1.0  
**Dokumen Terkait:** [PRD_uangKoinJadul.md](PRD_uangKoinJadul.md) (v5.0 — Model KNN, HSV + GLCM + ORB)  
**Referensi Desain:** [design-web.jpg](design-web.jpg)  
**Tech Stack:** React 19 · TypeScript 5 · Vite · Tailwind CSS v4  
**Status:** Ready for Development  

---

## 1. Ringkasan Produk

Aplikasi web untuk **mengidentifikasi uang koin jadul Indonesia dari foto**. Pengguna mengunggah atau memotret koin, sistem klasifikasi (KNN) mengenali jenisnya, lalu **langsung menampilkan seluruh informasi koin tersebut** — identitas, spesifikasi fisik, desain, sejarah & makna relief, status peredaran, perkiraan nilai koleksi, tips perawatan, fakta menarik, hingga penjelasan teknis bagaimana model mengambil keputusan.

### 1.1 Tujuan
1. Menyediakan antarmuka yang **mudah dipakai** untuk model klasifikasi koin (tanpa CLI).
2. Mengubah hasil klasifikasi dari sekadar label menjadi **ensiklopedia koin yang informatif**.
3. Menampilkan **transparansi model** (confidence, probabilitas per kelas, tetangga terdekat KNN, nilai fitur) untuk kebutuhan presentasi akademik.
4. Tampilan mengikuti gaya visual **Swiss / editorial brutalist** dari `design-web.jpg`.

### 1.2 Target Pengguna
| Persona | Kebutuhan |
|---------|-----------|
| **Dosen / Penguji** | Melihat cara kerja model, metrik, dan bukti hasil klasifikasi. |
| **Mahasiswa (tim proyek)** | Demo sistem saat presentasi; uji cepat foto koin baru. |
| **Kolektor / Masyarakat umum** | Mengetahui jenis, sejarah, dan perkiraan nilai koin lama yang dimiliki. |

### 1.3 Ruang Lingkup
**In scope:** Upload/kamera, identifikasi, halaman informasi koin lengkap, katalog 4 koin, halaman metodologi & metrik model, riwayat identifikasi lokal, desain responsif.  
**Out of scope (v1.0):** Akun/login, penyimpanan foto di server, multi-koin dalam satu foto, deteksi koin palsu, marketplace jual-beli, aplikasi mobile native.

### 1.4 Koin yang Didukung
Mengikuti kelas model pada PRD v5.0:

| Label Model | Slug URL | Nama Tampilan |
|-------------|----------|---------------|
| `50 komodo` | `50-komodo` | 50 Rupiah — Komodo |
| `50 cendrawasih` | `50-cendrawasih` | 50 Rupiah — Cendrawasih |
| `100 koin` | `100-rumah-gadang` | 100 Rupiah — Rumah Gadang |
| `100 karapan sapi` | `100-karapan-sapi` | 100 Rupiah — Karapan Sapi |

> [!NOTE]
> Frontend **tidak boleh** memakai label model mentah sebagai teks UI atau URL. Semua tampilan memakai `slug` dan `name` dari katalog (lihat Bagian 6), sehingga mengganti nama folder dataset tidak merusak UI.

---

## 2. Arsitektur Sistem

Model klasifikasi berjalan di Python, sehingga dibutuhkan **API backend tipis** sebagai jembatan antara React dan pipeline klasifikasi.

```mermaid
flowchart LR
    U["Pengguna (Browser)"] --> FE["Frontend: React + TS + Vite + Tailwind"]
    FE -- "POST /api/predict (multipart)" --> BE["Backend API: FastAPI (Python)"]
    FE -- "GET /api/coins, /api/model" --> BE
    BE --> PL["CoinClassifierPipeline (KNN)"]
    BE --> KB["coin_catalog.json (Basis Pengetahuan Koin)"]
    PL --> MD["models/ (knn_model.joblib, metadata.json)"]
```

| Lapisan | Teknologi | Tanggung Jawab |
|---------|-----------|----------------|
| Frontend | React 19, TypeScript (strict), Vite, Tailwind CSS v4 | UI, validasi & kompresi gambar, render hasil & info koin |
| Backend API | FastAPI + Uvicorn + `python-multipart` | Menerima gambar, memanggil pipeline, menggabungkan hasil prediksi dengan data katalog |
| Model | `CoinClassifierPipeline` (proyek ini) | Segmentasi, ekstraksi fitur, prediksi KNN |
| Basis Pengetahuan | `backend/data/coin_catalog.json` | Seluruh informasi koin (sumber tunggal / *single source of truth*) |

**Keputusan desain:**
* Model **dimuat sekali** saat server start (FastAPI `lifespan`), bukan per request.
* Gambar diproses **di memori** dan tidak disimpan ke disk (privasi).
* Dalam mode development, Vite mem-*proxy* `/api` → `http://localhost:8000` sehingga tidak perlu konfigurasi CORS.
* Informasi koin diambil dari backend (bukan di-*hardcode* di React), agar satu sumber data dipakai bersama oleh API, katalog, dan hasil identifikasi.

---

## 3. Sitemap & Routing

| Route | Halaman | Deskripsi |
|-------|---------|-----------|
| `/` | **Beranda** | Hero, ringkasan sistem, CTA identifikasi, cuplikan koin yang dikenali |
| `/identifikasi` | **Identifikasi** | Upload/kamera → proses → **hasil + informasi lengkap koin** |
| `/katalog` | **Katalog Koin** | Grid 4 koin yang dikenali sistem |
| `/katalog/:slug` | **Detail Koin** | Informasi lengkap koin (komponen sama dengan hasil identifikasi, tanpa panel prediksi) |
| `/metodologi` | **Cara Kerja & Model** | Pipeline, fitur HSV/GLCM/ORB, KNN, metrik, confusion matrix, rujukan jurnal |
| `/riwayat` | **Riwayat** | 10 identifikasi terakhir (disimpan di `localStorage`) |
| `*` | **404** | Halaman tidak ditemukan bergaya giant number "404" |

Navigasi utama (gaya `[PORTFOLIO] [SERVICES] [CONTACTS]` pada referensi):  
`[IDENTIFIKASI]` `[KATALOG]` `[METODOLOGI]` `[RIWAYAT]`

---

## 4. Kebutuhan Fungsional

### FR-1 — Input Gambar
| ID | Kebutuhan | Prioritas |
|----|-----------|-----------|
| FR-1.1 | *Drag & drop* dan tombol pilih file. | Wajib |
| FR-1.2 | Ambil foto langsung dari kamera: `<input type="file" accept="image/*" capture="environment">` di mobile, `getUserMedia` di desktop. | Wajib |
| FR-1.3 | Validasi tipe: `image/jpeg`, `image/png`, `image/webp`. | Wajib |
| FR-1.4 | Validasi ukuran file maks **10 MB** dan resolusi minimal **256×256 px**. | Wajib |
| FR-1.5 | **Kompresi di sisi klien:** resize sisi terpanjang ke **1024 px** (sama dengan `max_input_dim` model) dan encode ke JPEG kualitas 0.9 sebelum upload. Orientasi EXIF dikoreksi. | Wajib |
| FR-1.6 | Pratinjau gambar dengan **overlay lingkaran panduan** ("posisikan koin di dalam lingkaran") dan tombol *Ganti Foto*. | Wajib |
| FR-1.7 | Panel **tips foto** (latar polos kontras, cahaya merata, koin ≥ 10% frame, satu koin per foto) — diturunkan dari protokol akuisisi PRD v5.0. | Wajib |
| FR-1.8 | Tombol **"Coba dengan contoh"** berisi 4 foto sampel (1 per kelas) untuk demo cepat. | Disarankan |

### FR-2 — Proses Identifikasi
| ID | Kebutuhan | Prioritas |
|----|-----------|-----------|
| FR-2.1 | Kirim gambar ke `POST /api/predict` via `multipart/form-data`. | Wajib |
| FR-2.2 | Tampilkan status proses dengan label tahapan: `SEGMENTASI` → `EKSTRAKSI FITUR` → `KLASIFIKASI KNN` → `SELESAI`. Karena hanya 1 request, ditampilkan sebagai indikator berjalan (*indeterminate*) dan diganti waktu aktual per tahap (`timing_ms`) setelah respons tiba. | Wajib |
| FR-2.3 | Tombol batal (AbortController) dan timeout **30 detik**. | Wajib |
| FR-2.4 | Tombol upload dinonaktifkan selama proses berjalan (cegah request ganda). | Wajib |

### FR-3 — Hasil Identifikasi & Informasi Lengkap Koin (Fitur Utama)
Begitu respons sukses diterima, halaman **langsung** (tanpa klik tambahan) bergulir otomatis ke hasil dan menampilkan seluruh blok berikut secara berurutan:

| # | Blok | Isi | Sumber Data |
|---|------|-----|-------------|
| 1 | **Hero Hasil** | Foto koin pengguna (hasil crop), nominal raksasa (mis. **"50"**) berwarna merah, nama koin, badge confidence | `prediction` + `coin.identity` |
| 2 | **Confidence & Probabilitas** | Angka confidence besar (mis. **"94%"**), bar probabilitas ke-4 kelas, label tingkat keyakinan | `prediction` |
| 3 | **Identitas Koin** | Nama resmi, nominal, mata uang, seri/emisi, tahun emisi, penerbit, pencetak | `coin.identity` |
| 4 | **Spesifikasi Fisik** | Bahan/komposisi, warna, diameter, ketebalan, berat, bentuk, jenis tepi | `coin.specs` |
| 5 | **Desain Koin** | Deskripsi sisi depan (*obverse*) & belakang (*reverse*), tulisan pada koin, gambar referensi kedua sisi | `coin.design` |
| 6 | **Makna & Sejarah Relief** | Kisah objek pada relief (mis. Komodo, Karapan Sapi), asal daerah, makna budaya | `coin.story` |
| 7 | **Konteks Sejarah** | Era peredaran, latar ekonomi/kebijakan saat koin diterbitkan | `coin.history` |
| 8 | **Status Peredaran** | Masih berlaku / sudah ditarik, dasar hukum, tanggal penarikan, apakah masih bisa ditukar | `coin.legal_status` |
| 9 | **Varian & Tahun Cetak** | Daftar tahun cetak / varian bahan yang diketahui | `coin.variants` |
| 10 | **Nilai Koleksi** | Perkiraan harga pasar kolektor per kondisi (UNC, XF, VF, F), tanggal pembaruan, sumber, disclaimer | `coin.collector_value` |
| 11 | **Grading & Perawatan** | Cara menilai kondisi koin, cara menyimpan & membersihkan (dan larangan) | `coin.care` |
| 12 | **Fakta Menarik** | 3–5 fakta singkat | `coin.fun_facts` |
| 13 | **Koin yang Mirip** | Koin yang sering tertukar & cara membedakannya (mis. 50 Komodo ↔ 100 Karapan Sapi yang sama-sama kuning) | `coin.similar_coins` |
| 14 | **Analisis Teknis Model** *(dapat dibuka-tutup)* | Mask segmentasi, crop, 10 nilai fitur HSV & GLCM, jumlah keypoint ORB, **k tetangga terdekat** (thumbnail + label + jarak), parameter KNN, waktu proses | `features`, `neighbors`, `artifacts`, `model`, `timing_ms` |
| 15 | **Referensi** | Daftar sumber informasi koin | `coin.references` |
| 16 | **Aksi** | `IDENTIFIKASI LAGI`, `LIHAT DI KATALOG`, `UNDUH HASIL (PNG/PDF)`, `BAGIKAN` | — |

**Aturan tingkat keyakinan (wajib):**

| Kondisi | Tampilan |
|---------|----------|
| `status = success` dan `confidence ≥ 0.70` | Hasil penuh, badge **"TERIDENTIFIKASI"**. |
| `status = success` dan `0.50 ≤ confidence < 0.70` | Hasil penuh + peringatan **"KEYAKINAN SEDANG"**, tampilkan kandidat ke-2 beserta tautan infonya. |
| `confidence < 0.50` atau `status = unrecognized` | **Jangan** tampilkan info koin sebagai fakta. Tampilkan **"KOIN TIDAK DAPAT DIPASTIKAN"**, 2 kandidat teratas, dan tips memotret ulang. |
| `status = segmentation_failed` | Pesan **"KOIN TIDAK TERDETEKSI"** + penyebab umum (koin terlalu kecil, latar tidak kontras) + tombol foto ulang. |
| `status = error` / jaringan gagal | Pesan error + tombol **COBA LAGI**. |

> [!IMPORTANT]
> Ambang 0.70 / 0.50 disimpan di konfigurasi (`src/config/thresholds.ts`), bukan disebar di komponen, agar mudah disesuaikan setelah evaluasi model.

### FR-4 — Katalog & Detail Koin
* FR-4.1 Grid 4 kartu koin (foto grayscale, nominal, nama, tahun emisi).
* FR-4.2 Halaman detail memakai **komponen informasi yang sama** dengan blok 3–15 FR-3 (reuse `CoinInfoSections`).
* FR-4.3 Data diambil dari `GET /api/coins` dan `GET /api/coins/:slug` dan di-*cache*.

### FR-5 — Metodologi & Metrik Model
* Diagram pipeline (Segmentasi → HSV/GLCM/ORB → Scaling → KNN).
* Penjelasan singkat tiap fitur (3 kolom pada section hitam: **WARNA / TEKSTUR / RELIEF**).
* Metrik dari `GET /api/model`: akurasi, Macro-F1, precision/recall/F1 per kelas, confusion matrix (heatmap), parameter terbaik (k, weights, metric).
* Rujukan jurnal *SerendibCoins* dan pemetaan metodenya.

### FR-6 — Riwayat
* Simpan maksimal **10** hasil terakhir di `localStorage`: `{ id, timestamp, slug, name, confidence, thumbnailDataUrl (≤ 20 KB) }`.
* Hapus per item dan hapus semua. Tidak ada data yang dikirim ke server.

### FR-7 — Ekspor & Bagikan
* **Unduh hasil** sebagai gambar kartu (PNG, gaya poster editorial) atau PDF ringkas.
* **Bagikan** menggunakan Web Share API (fallback: salin tautan `/katalog/:slug`).

---

## 5. Kontrak API

Base URL: `import.meta.env.VITE_API_BASE_URL` (default `/api`).

### 5.1 `GET /api/health`
```json
{ "status": "ok", "model_loaded": true, "model_version": "knn-2026-11-29", "classes": 4 }
```

### 5.2 `POST /api/predict`
**Request:** `multipart/form-data`, field `image` (JPEG/PNG/WEBP, ≤ 10 MB).  
**Query opsional:** `include_artifacts=true` (sertakan mask & crop base64), `include_neighbors=true`.

**Response 200:**
```json
{
  "request_id": "b6f1c2e0-...",
  "status": "success",
  "message": "",
  "prediction": {
    "label": "50 komodo",
    "slug": "50-komodo",
    "name": "50 Rupiah — Komodo",
    "confidence": 0.94,
    "confidence_level": "high",
    "probabilities": [
      { "slug": "50-komodo", "name": "50 Rupiah — Komodo", "probability": 0.94 },
      { "slug": "100-karapan-sapi", "name": "100 Rupiah — Karapan Sapi", "probability": 0.04 },
      { "slug": "50-cendrawasih", "name": "50 Rupiah — Cendrawasih", "probability": 0.02 },
      { "slug": "100-rumah-gadang", "name": "100 Rupiah — Rumah Gadang", "probability": 0.00 }
    ]
  },
  "coin": { "...": "CoinInfo lengkap (Bagian 6)" },
  "neighbors": [
    { "rank": 1, "slug": "50-komodo", "distance": 0.41, "thumbnail_url": "/api/thumbnails/IMG_20261005_190625.jpg" }
  ],
  "features": {
    "hsv": { "H_mean": 21.4, "H_std": 8.2, "S_mean": 48.1, "S_std": 17.6, "V_mean": 181.3, "V_std": 24.9 },
    "glcm": { "contrast": 1.82, "correlation": 0.87, "energy": 0.31, "homogeneity": 0.74 },
    "orb": { "keypoints": 312 }
  },
  "artifacts": { "mask_png_base64": "...", "crop_jpg_base64": "..." },
  "model": { "algorithm": "KNN", "k": 5, "weights": "distance", "metric": "manhattan", "version": "knn-2026-11-29" },
  "timing_ms": { "segmentation": 120, "features": 340, "classification": 4, "total": 470 }
}
```

`status` ∈ `success` | `segmentation_failed` | `unrecognized` | `error`.  
Hasil domain (gagal segmentasi, tidak dikenali) tetap **HTTP 200** dengan `status` yang sesuai — konsisten dengan `PredictionResult` di pipeline yang tidak melempar exception untuk input buruk. Field `coin` bernilai `null` bila `status ≠ success`.

**Error HTTP:**
| Kode | Kondisi | Body |
|------|---------|------|
| 400 | Field `image` tidak ada / file rusak | `{ "error": "INVALID_IMAGE", "message": "..." }` |
| 413 | File > 10 MB | `{ "error": "FILE_TOO_LARGE", ... }` |
| 415 | Tipe file tidak didukung | `{ "error": "UNSUPPORTED_TYPE", ... }` |
| 503 | Model belum dimuat | `{ "error": "MODEL_NOT_READY", ... }` |
| 500 | Error tak terduga | `{ "error": "INTERNAL_ERROR", "request_id": "..." }` |

### 5.3 `GET /api/coins` dan `GET /api/coins/{slug}`
* List: `[{ slug, name, denomination, design_name, years, thumbnail_url }]`
* Detail: objek `CoinInfo` lengkap. `404` bila slug tidak ada.

### 5.4 `GET /api/model`
```json
{
  "algorithm": "KNN",
  "best_params": { "k": 5, "weights": "distance", "metric": "manhattan" },
  "cv_macro_f1": 0.86,
  "test": {
    "accuracy": 0.88, "macro_f1": 0.87,
    "per_class": [{ "slug": "50-komodo", "precision": 0.9, "recall": 0.85, "f1": 0.87, "support": 11 }],
    "confusion_matrix": { "labels": ["..."], "matrix": [[0]] }
  },
  "dataset": { "total_images": 223, "classes": 4 },
  "trained_at": "2026-11-29T10:00:00"
}
```

---

## 6. Basis Pengetahuan Koin (Model Data `CoinInfo`)

Inilah sumber "semua informasi tentang koin". Disimpan di `backend/data/coin_catalog.json`.

### 6.1 TypeScript Interface
```ts
export interface CoinInfo {
  slug: string;                     // "50-komodo"
  model_label: string;              // "50 komodo"
  identity: {
    official_name: string;          // "Uang Logam Rp50 Tahun Emisi 1991"
    name: string;                   // "50 Rupiah — Komodo"
    denomination: number;           // 50
    currency: string;               // "Rupiah (IDR)"
    series: string;                 // "Seri Fauna & Budaya 1991"
    emission_year: string;          // "1991"
    minting_years: string;          // "1991–1998"
    issuer: string;                 // "Bank Indonesia"
    minter: string;                 // "Perum Peruri"
  };
  specs: {
    material: string;
    composition?: string;
    color: string;
    diameter_mm: number | null;
    thickness_mm: number | null;
    weight_g: number | null;
    shape: string;                  // "Bulat"
    edge: string;                   // "Bergerigi" | "Polos" | ...
  };
  design: {
    obverse: { description: string; inscriptions: string[]; image_url: string };
    reverse: { description: string; inscriptions: string[]; image_url: string };
    designer?: string;
  };
  story: {
    title: string;                  // "Komodo, Kadal Purba dari Nusa Tenggara Timur"
    origin_region: string;          // "Taman Nasional Komodo, NTT"
    paragraphs: string[];
  };
  history: { era: string; paragraphs: string[] };
  legal_status: {
    status: "berlaku" | "ditarik";
    withdrawn_date?: string;
    legal_basis?: string;
    exchangeable: boolean;
    note: string;
  };
  variants: { year: string; material?: string; mintage?: number | null; note?: string }[];
  collector_value: {
    currency: "IDR";
    updated_at: string;             // "2026-11"
    by_grade: { grade: "UNC" | "XF" | "VF" | "F"; min: number; max: number }[];
    source: string;
    disclaimer: string;
  };
  care: { grading_tips: string[]; storage_tips: string[]; donts: string[] };
  fun_facts: string[];
  similar_coins: { slug: string; how_to_differ: string }[];
  references: { title: string; url?: string; accessed_at?: string }[];
  verification: { verified: boolean; verified_by?: string; verified_at?: string };
}
```

### 6.2 Draf Konten Awal

> [!WARNING]
> Tabel di bawah adalah **draf awal**. Seluruh angka (tahun cetak, diameter, berat, ketebalan, komposisi, status hukum, harga koleksi) **wajib diverifikasi** dari sumber resmi/terpercaya sebelum rilis. Untuk `50 cendrawasih`, varian emisi yang dimiliki dataset (logam putih era 1970-an atau aluminium era 1999-an) harus dicek langsung dari tahun yang tertera pada koin fisik. Sumber yang disarankan: situs resmi **Bank Indonesia** (daftar uang Rupiah yang sudah dicabut/ditarik dari peredaran), katalog **Numista**, dan buku katalog uang Indonesia.

| Atribut | 50 Komodo | 100 Karapan Sapi | 100 Rumah Gadang | 50 Cendrawasih |
|---------|-----------|------------------|------------------|----------------|
| Emisi (draf) | 1991 | 1991 | 1973 | *Verifikasi dari koin fisik* |
| Warna | Kuning keemasan | Kuning keemasan | Keperakan | Keperakan |
| Relief | Komodo (*Varanus komodoensis*) | Pacuan sapi dengan joki | Rumah adat bergonjong | Burung Cendrawasih |
| Asal objek | Taman Nasional Komodo, NTT — Situs Warisan Dunia UNESCO | Pulau Madura, Jawa Timur | Minangkabau, Sumatera Barat | Papua |
| Penerbit | Bank Indonesia | Bank Indonesia | Bank Indonesia | Bank Indonesia |
| Inti cerita | Kadal terbesar di dunia, satwa endemik Indonesia | Tradisi balap sepasang sapi yang menarik kereta kayu, simbol prestise masyarakat Madura | Rumah komunal masyarakat matrilineal Minangkabau, atap melengkung menyerupai tanduk kerbau | "Burung surga" berbulu indah, ikon fauna Papua |
| Mudah tertukar dengan | 100 Karapan Sapi (sama-sama kuning) | 50 Komodo | 50 Cendrawasih (sama-sama perak) | 100 Rumah Gadang |
| Diameter / berat / tebal | *Verifikasi* | *Verifikasi* | *Verifikasi* | *Verifikasi* |
| Status hukum & nilai koleksi | *Verifikasi* | *Verifikasi* | *Verifikasi* | *Verifikasi* |

### 6.3 Aturan Konten
* Setiap koin **wajib** punya minimal: identitas lengkap, spesifikasi, 2 paragraf cerita relief, status peredaran, 3 fakta menarik, 2 referensi.
* Field angka yang belum terverifikasi bernilai `null` dan UI menampilkan **"Data belum tersedia"**, bukan angka tebakan.
* Nilai koleksi selalu disertai **tanggal pembaruan, sumber, dan disclaimer** ("Harga bersifat perkiraan dan dapat berbeda di pasar").
* Bahasa: Indonesia, gaya informatif–ringkas, kalimat ≤ 25 kata.

---

## 7. Sistem Desain (Diturunkan dari `design-web.jpg`)

### 7.1 Analisis Gaya Referensi
| Elemen Referensi | Karakter | Penerapan di NUMISMA |
|------------------|----------|----------------------|
| Judul raksasa **"INDEX"** merah menimpa foto | Display ultra-tebal & lebar, *edge-to-edge* | Judul hero **"KOIN"** / **"NUMISMA"**; nominal raksasa **"50"** / **"100"** di hasil |
| Foto **monokrom** kontras tinggi | Hitam-putih, dramatis | Foto koin ditampilkan *grayscale* + kontras; tombol toggle **"WARNA ASLI"** (warna penting untuk identifikasi) |
| Angka statistik **"87+"**, **"10+"** | Angka raksasa merah, foto menumpuk di atasnya | **"4"** jenis koin, **"223"** citra latih, **"94%"** confidence pada hasil |
| Heading **#WE_ARE_A** bertingkat (*staggered*) | Uppercase, hashtag + underscore, baris menjorok | `#KOIN_TERIDENTIFIKASI`, `#CARA_KERJA`, `#KATALOG_KOIN` |
| Label kecil dalam kurung **[PORTFOLIO]** | Uppercase mini, tracking lebar | Navigasi & label seksi: `[IDENTITAS]`, `[SPESIFIKASI]`, `[SEJARAH]` |
| Ornamen **"⁄⁄⁄"** tiga garis miring | Aksen grafis | Komponen `SlashMark` sebagai penanda seksi & indikator loading |
| Tombol pill outline **(START A PROJECT)** | Border 1px, rounded penuh, teks mini | Tombol sekunder: `(IDENTIFIKASI LAGI)`, `(LIHAT KATALOG)` |
| Tombol persegi putih solid | Kontras tinggi di atas foto | CTA utama: `IDENTIFIKASI KOIN` |
| Garis rambut 1px & bingkai kontainer | Grid editorial yang tegas | Kontainer berbingkai `border-x`, pemisah seksi `border-t` |
| Section **hitam** 3 kolom (STRATEGY / DIGITAL SYSTEMS / IDENTITY) | Kontras penutup | **WARNA (HSV) / TEKSTUR (GLCM) / RELIEF (ORB)** di beranda & metodologi; ringkasan fitur di hasil |
| Kalimat **"DESIGN IS NOT DECORATION"** dengan kata merah | Pernyataan tegas | **"KOIN ADALAH SEJARAH"** dengan kata **KOIN** merah |

### 7.2 Design Tokens

**Warna**
| Token | Hex | Penggunaan |
|-------|-----|-----------|
| `--color-paper` | `#E6E6E6` | Latar utama (abu terang) |
| `--color-ink` | `#0A0A0A` | Teks utama, section hitam |
| `--color-signal` | `#EF3B24` | Aksen merah: display text, angka raksasa, highlight kata |
| `--color-signal-strong` | `#C42A17` | Merah untuk **teks kecil** (< 24px) agar lolos kontras WCAG AA |
| `--color-white` | `#FFFFFF` | Tombol CTA, teks di atas hitam |
| `--color-muted` | `#5A5A5A` | Teks sekunder (minimal, jangan lebih terang dari ini) |
| `--color-line` | `#0A0A0A` @ 20% | Garis rambut / border |

> [!IMPORTANT]
> Merah `#EF3B24` di atas abu `#E6E6E6` memiliki kontras ±3.3:1 — **hanya boleh untuk teks besar** (≥ 24px bold) dan ornamen. Label kecil merah (seperti `[ABOUT STUDIO]` di referensi) wajib memakai `#C42A17`. Teks abu kecil di referensi terlalu pucat; gunakan minimal `#5A5A5A`.

**Tipografi** (Google Fonts, gratis)
| Peran | Font | Gaya | Contoh |
|-------|------|------|--------|
| Display | **Archivo** variable (`wdth` 125, `wght` 900) | Uppercase, `leading-[0.8]`, `tracking-tight` | "KOIN", "50", "94%" |
| Headline | **Archivo** (`wdth` 100, `wght` 800) | Uppercase, `leading-none` | "#KOIN_TERIDENTIFIKASI" |
| Body | **Inter** (400/500) | 14–16px, `leading-relaxed` | Paragraf sejarah |
| Label / Data | **JetBrains Mono** (500) | 10–12px uppercase, `tracking-[0.15em]` | `[SPESIFIKASI]`, nilai fitur |

**Skala tipografi**
| Token | Ukuran | Penggunaan |
|-------|--------|-----------|
| `text-display-xl` | `clamp(5rem, 18vw, 16rem)` | Judul hero, nominal hasil |
| `text-display-lg` | `clamp(3.5rem, 12vw, 10rem)` | Angka statistik / confidence |
| `text-headline` | `clamp(1.75rem, 4vw, 3rem)` | Heading seksi |
| `text-body` | `1rem` | Paragraf |
| `text-label` | `0.6875rem` | Label kurung, meta |

**Layout & spasi**
* Kontainer: `max-w-[1440px] mx-auto border-x border-line`.
* Grid 12 kolom, gutter 24px (desktop) / 16px (mobile); padding seksi `py-24 md:py-32`.
* Radius: `0` untuk kartu/gambar (tegas), `9999px` hanya untuk tombol pill.
* Bayangan: **tidak dipakai** (flat).

### 7.3 Konfigurasi Tailwind CSS v4 (`src/styles/index.css`)
```css
@import "tailwindcss";

@theme {
  --color-paper: #E6E6E6;
  --color-ink: #0A0A0A;
  --color-signal: #EF3B24;
  --color-signal-strong: #C42A17;
  --color-muted: #5A5A5A;
  --color-line: rgb(10 10 10 / 0.2);

  --font-display: "Archivo", system-ui, sans-serif;
  --font-sans: "Inter", system-ui, sans-serif;
  --font-mono: "JetBrains Mono", ui-monospace, monospace;

  --text-display-xl: clamp(5rem, 18vw, 16rem);
  --text-display-lg: clamp(3.5rem, 12vw, 10rem);
  --text-headline: clamp(1.75rem, 4vw, 3rem);
  --text-label: 0.6875rem;
}

@layer base {
  body { @apply bg-paper text-ink font-sans antialiased; }
  .font-display { font-variation-settings: "wdth" 125; }
}
```

### 7.4 Komponen UI Inti
| Komponen | Deskripsi | Varian |
|----------|-----------|--------|
| `Navbar` | Logo monogram kiri, menu `[LABEL]` tengah, ikon hamburger kanan | `light`, `dark` |
| `DisplayTitle` | Teks display raksasa, bisa menimpa gambar (`mix-blend` / `z-index`) | `signal`, `ink` |
| `GiantNumber` | Angka raksasa dengan slot gambar menumpuk | `signal` |
| `HashHeading` | Heading `#KATA_KATA` bertingkat dengan kata highlight merah | — |
| `BracketLabel` | Label `[TEKS]` mono uppercase | `default`, `active`, `signal` |
| `SlashMark` | Ornamen tiga garis miring; bisa beranimasi saat loading | `static`, `loading` |
| `Button` | Persegi solid putih/hitam | `primary-light`, `primary-dark` |
| `PillButton` | Outline 1px rounded-full, teks mini | `light`, `dark` |
| `Section` | Pembungkus seksi dengan `border-t` dan padding standar | `paper`, `ink` |
| `MonoImage` | Gambar grayscale + kontras, toggle warna asli | — |
| `ProbabilityBar` | Bar horizontal flat, label mono, angka persen | — |
| `SpecTable` | Tabel spesifikasi 2 kolom dengan garis rambut | — |
| `UploadZone` | Area drag & drop berbingkai garis putus-putus 1px, ikon lingkaran panduan | `idle`, `drag-over`, `error` |
| `StatusPanel` | Tampilan error/peringatan dengan heading `#TIDAK_TERDETEKSI` | `warning`, `error` |

### 7.5 Tata Letak Halaman Utama

**A. Beranda**
1. **Hero** (mengadaptasi blok "INDEX"): foto grayscale tangan memegang koin; judul **"NUMISMA"** merah raksasa di atas; kanan bawah: **"KOIN ADALAH SEJARAH"** (kata *KOIN* merah); kiri: `⁄⁄⁄` + **"4"** merah + "Jenis koin jadul dikenali"; tombol putih **IDENTIFIKASI KOIN**.
2. **Bar label**: `[KNN] [HSV] [GLCM] [ORB]` kiri, pill `(MULAI)` kanan.
3. **Manifesto** bertingkat: `#KAMI_MEMBACA` / **KOIN JADUL,** (merah) / LEWAT WARNA, / TEKSTUR & RELIEF / SETIAP ZAMAN.
4. **Statistik** (mengadaptasi "10+"): angka **"223"** merah raksasa dengan 2 foto koin grayscale menumpuk; teks "citra koin dipelajari model".
5. **Section hitam 3 kolom**: **WARNA** / **TEKSTUR** / **RELIEF** + deskripsi singkat; pill `(CARA KERJA)` & `(KATALOG)` di atas.

**B. Identifikasi — State Awal**
* `#IDENTIFIKASI_KOIN` bertingkat di kiri, `UploadZone` besar di kanan, panel tips foto di bawah dengan `BracketLabel`.

**C. Identifikasi — Hasil (inti produk)**
1. **Hero hasil:** nominal **"50"** merah raksasa memenuhi lebar layar; foto crop koin pengguna menimpa angka (seperti foto pada "10+"); kiri atas `[HASIL IDENTIFIKASI]`; kanan bawah nama koin **"RUPIAH — KOMODO"**; badge `TERIDENTIFIKASI`.
2. **Confidence:** angka **"94%"** display + bar probabilitas 4 kelas.
3. **Navigasi lengket (*sticky*) seksi:** `[IDENTITAS] [SPESIFIKASI] [DESAIN] [SEJARAH] [STATUS] [NILAI] [PERAWATAN] [TEKNIS]` dengan *scroll-spy*.
4. Blok informasi 3–13 bergantian: heading `HashHeading` kiri (4 kolom), konten kanan (8 kolom), dipisah garis rambut.
5. **Section hitam** "ANALISIS MODEL": 3 kolom **WARNA (HSV)** / **TEKSTUR (GLCM)** / **RELIEF (ORB)** berisi nilai fitur; di bawahnya grid **k tetangga terdekat**.
6. Footer aksi: `(IDENTIFIKASI LAGI)` `(UNDUH HASIL)` `(BAGIKAN)`.

**D. Mobile (< 768px)**
* Display text tetap besar memakai `clamp`, boleh terpotong tepi secara sengaja (*bleed*) seperti referensi.
* Grid 12 → 1 kolom; navigasi `[LABEL]` pindah ke menu hamburger layar penuh berlatar hitam.
* Tombol kamera ditampilkan lebih menonjol dari upload file.

### 7.6 Motion
* Masuknya hasil: nominal raksasa *slide-up* + *clip reveal* (400 ms, `ease-out`), blok info *fade-up* bertahap (stagger 60 ms).
* `SlashMark` bergeser berulang sebagai indikator loading.
* Semua animasi dimatikan saat `prefers-reduced-motion: reduce`.

---

## 8. Arsitektur Frontend

### 8.1 Dependencies
| Paket | Fungsi |
|-------|--------|
| `react`, `react-dom` (19) | UI |
| `typescript` (5, `strict: true`) | Type safety |
| `vite` + `@vitejs/plugin-react` | Build tool & dev server |
| `tailwindcss` (v4) + `@tailwindcss/vite` | Styling |
| `react-router` (v7) | Routing |
| `@tanstack/react-query` (v5) | State server: mutation predict, cache katalog |
| `zod` | Validasi runtime respons API (respons tidak sesuai skema → state error yang jelas) |
| `clsx` + `tailwind-merge` | Komposisi className |
| `motion` (Framer Motion) | Animasi |
| `lucide-react` | Ikon garis tipis |
| `html-to-image` | Ekspor kartu hasil ke PNG |
| **Dev:** `vitest`, `@testing-library/react`, `msw`, `@playwright/test`, `eslint`, `prettier` | Testing & kualitas kode |

### 8.2 Struktur Folder
```text
frontend/
├── index.html
├── vite.config.ts               # plugin react + tailwind, proxy /api -> :8000
├── tsconfig.json                # strict, path alias "@/*" -> "src/*"
├── .env.example                 # VITE_API_BASE_URL=/api
├── public/
│   ├── fonts/                   # Archivo, Inter, JetBrains Mono (self-host, subset latin)
│   └── samples/                 # 4 foto contoh untuk "Coba dengan contoh"
└── src/
    ├── main.tsx
    ├── app/
    │   ├── router.tsx
    │   └── providers.tsx        # QueryClientProvider, Router
    ├── config/
    │   └── thresholds.ts        # ambang confidence, batas file
    ├── lib/
    │   ├── api/
    │   │   ├── client.ts        # fetch wrapper + timeout + AbortController
    │   │   ├── predict.ts
    │   │   ├── coins.ts
    │   │   └── model.ts
    │   ├── schemas/             # zod: predictResponse, coinInfo, modelInfo
    │   ├── image/
    │   │   ├── resize.ts        # canvas resize 1024px + koreksi EXIF
    │   │   └── validate.ts
    │   ├── storage/history.ts   # localStorage riwayat
    │   └── utils/cn.ts
    ├── types/                   # tipe hasil z.infer dari schemas
    ├── components/
    │   ├── layout/              # Navbar, Footer, Container, Section
    │   └── ui/                  # Button, PillButton, BracketLabel, SlashMark,
    │                            # DisplayTitle, GiantNumber, HashHeading, MonoImage
    ├── features/
    │   ├── identify/
    │   │   ├── components/      # UploadZone, CameraCapture, ImagePreview, PhotoTips,
    │   │   │                    # ProcessingState, ResultHero, ConfidencePanel,
    │   │   │                    # ProbabilityBars, LowConfidenceNotice, SegmentationFailed,
    │   │   │                    # TechnicalPanel, NeighborsGrid, FeatureColumns, ResultActions
    │   │   ├── hooks/usePredict.ts
    │   │   └── state/identifyMachine.ts   # idle | preview | uploading | success | warning | failed
    │   ├── coins/
    │   │   ├── components/      # CoinInfoSections, IdentitySection, SpecTable, DesignSection,
    │   │   │                    # StorySection, LegalStatusSection, VariantsTable,
    │   │   │                    # CollectorValue, CareSection, FunFacts, SimilarCoins, References
    │   │   └── hooks/           # useCoins, useCoin
    │   ├── model/               # MetricsCards, ConfusionMatrix, PipelineDiagram
    │   └── history/             # HistoryList
    ├── pages/                   # HomePage, IdentifyPage, CatalogPage, CoinDetailPage,
    │                            # MethodologyPage, HistoryPage, NotFoundPage
    └── styles/index.css
```

### 8.3 State Halaman Identifikasi
```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Preview: pilih / potret gambar valid
    Idle --> Idle: file tidak valid (pesan error)
    Preview --> Uploading: klik IDENTIFIKASI
    Preview --> Idle: ganti foto
    Uploading --> Success: status success dan confidence >= 0.70
    Uploading --> Warning: confidence 0.50-0.70
    Uploading --> Uncertain: confidence < 0.50 / unrecognized
    Uploading --> SegFailed: segmentation_failed
    Uploading --> Error: error / timeout / jaringan
    Uploading --> Preview: batal
    Success --> Idle: identifikasi lagi
    Warning --> Idle: identifikasi lagi
    Uncertain --> Idle: foto ulang
    SegFailed --> Idle: foto ulang
    Error --> Uploading: coba lagi
```

### 8.4 Konvensi Kode
* TypeScript `strict`, dilarang `any`; tipe API berasal dari `z.infer` skema zod.
* Komponen fungsional, satu komponen per file, nama file `PascalCase.tsx`.
* Tidak ada string label model mentah di komponen; selalu lewat `slug`/`name`.
* Semua teks UI dikumpulkan di `src/config/copy.ts` (memudahkan revisi bahasa).
* Lint & format wajib lolos sebelum commit.

---

## 9. Kebutuhan Backend Pendukung (Ringkas)

Bagian ini cukup untuk membuat frontend berfungsi; detail model tetap mengacu PRD v5.0.

| ID | Kebutuhan |
|----|-----------|
| BE-1 | Folder `backend/` dengan `main.py` (FastAPI), memuat `CoinClassifierPipeline.load("models")` sekali saat startup. |
| BE-2 | Tambahkan metode **`predict_array(image: np.ndarray)`** pada pipeline agar gambar upload diproses langsung dari memori (saat ini pipeline hanya menerima path file). |
| BE-3 | Pipeline mengembalikan data tambahan: `neighbors` (via `kneighbors()`), jumlah keypoint ORB, mask & crop, dan waktu per tahap. |
| BE-4 | Gabungkan hasil prediksi dengan `coin_catalog.json` berdasarkan `model_label` → `slug`. |
| BE-5 | Validasi upload: tipe MIME + *magic bytes*, ukuran ≤ 10 MB. |
| BE-6 | CORS hanya untuk origin frontend (`http://localhost:5173` saat dev). |
| BE-7 | Endpoint `/api/thumbnails/{file}` menyajikan thumbnail 128 px data latih untuk visualisasi tetangga KNN (tanpa mengekspos path asli). |
| BE-8 | Dependencies tambahan: `fastapi`, `uvicorn[standard]`, `python-multipart`. |

---

## 10. Kebutuhan Non-Fungsional

| Kategori | Target |
|----------|--------|
| **Performa** | Lighthouse Performance ≥ 90 (desktop); bundle JS awal ≤ 200 KB gzip (code-splitting per route); font di-*preload* & di-*subset*; LCP ≤ 2.5 s. |
| **Latensi identifikasi** | p95 ≤ 3 detik (lokal) dari klik hingga hasil tampil. |
| **Aksesibilitas** | WCAG 2.1 AA: kontras warna (Bagian 7.2), navigasi keyboard penuh, `focus-visible` jelas, `alt` pada semua gambar, hasil diumumkan via `aria-live="polite"`, dukungan `prefers-reduced-motion`. |
| **Responsif** | Breakpoint 360 / 768 / 1024 / 1440 px; tidak ada scroll horizontal yang tidak disengaja. |
| **Browser** | 2 versi terakhir Chrome, Edge, Firefox, Safari; Chrome Android & Safari iOS. |
| **Privasi** | Foto tidak disimpan di server; riwayat hanya di `localStorage` perangkat; tampilkan catatan privasi singkat di halaman identifikasi. |
| **Keandalan** | Semua kegagalan jaringan/API menampilkan pesan yang jelas + aksi pemulihan; tidak ada layar kosong. |
| **SEO dasar** | `<title>` & meta description per halaman; Open Graph untuk halaman katalog. |

---

## 11. Strategi Pengujian

| Jenis | Alat | Cakupan Minimum |
|-------|------|-----------------|
| Unit | Vitest | `resize.ts`, `validate.ts`, pemetaan confidence → state, `history.ts`, skema zod |
| Komponen | React Testing Library + MSW | `UploadZone`, `ResultHero`, `ProbabilityBars`, `CoinInfoSections` (termasuk field `null` → "Data belum tersedia"), `LowConfidenceNotice` |
| End-to-end | Playwright | (1) upload foto contoh → hasil + info koin tampil, (2) segmentasi gagal, (3) confidence rendah, (4) server mati, (5) katalog → detail |
| Aksesibilitas | `@axe-core/playwright` | 0 pelanggaran *critical/serious* di semua halaman |
| Visual | Screenshot Playwright | Hero beranda & hero hasil di 375 px dan 1440 px |

---

## 12. Kriteria Penerimaan (Acceptance Criteria)

1. Pengguna dapat mengunggah atau memotret koin dan melihat hasil dalam ≤ 3 detik (lokal).
2. Setelah koin terdeteksi dengan confidence ≥ 0.70, **seluruh 16 blok** di FR-3 tampil otomatis tanpa klik tambahan.
3. Confidence < 0.50, segmentasi gagal, dan error jaringan masing-masing menampilkan state khusus sesuai FR-3, **tanpa** menampilkan informasi koin yang keliru sebagai fakta.
4. Halaman katalog menampilkan 4 koin dan halaman detail memakai komponen informasi yang sama dengan hasil identifikasi.
5. Tampilan sesuai sistem desain Bagian 7: palet abu–hitam–merah, display text raksasa, foto monokrom, label `[KURUNG]`, ornamen `⁄⁄⁄`, section hitam 3 kolom.
6. Lolos WCAG AA (axe: 0 critical/serious) dan Lighthouse Performance ≥ 90.
7. Seluruh data angka koin telah diverifikasi (`verification.verified = true`) atau tampil sebagai "Data belum tersedia".

---

## 13. Milestone

| Fase | Lingkup | Estimasi |
|------|---------|----------|
| **M1 — Fondasi** | Setup Vite + React + TS + Tailwind v4, design tokens, font, komponen UI inti, layout & routing | 2 hari |
| **M2 — Backend API** | FastAPI, `predict_array`, endpoint predict/coins/model, `coin_catalog.json` (draf) | 2 hari |
| **M3 — Alur Identifikasi** | Upload, kamera, resize, state machine, pemanggilan API, hero hasil, confidence, state error | 3 hari |
| **M4 — Informasi Koin** | `CoinInfoSections` lengkap, katalog, detail koin, verifikasi konten | 3 hari |
| **M5 — Metodologi & Ekstra** | Halaman metodologi & metrik, panel teknis + tetangga KNN, riwayat, ekspor/bagikan | 2 hari |
| **M6 — QA & Polish** | Testing, aksesibilitas, performa, responsif, animasi | 2 hari |

---

## 14. Pertanyaan Terbuka

1. **Nama produk:** "NUMISMA" adalah usulan — boleh diganti.
2. **Foto hero:** Memakai foto koin dari dataset sendiri (diedit grayscale) atau foto khusus yang dipotret ulang dengan gaya dramatis?
3. **Nilai koleksi:** Apakah ingin ditampilkan? Data harga butuh sumber yang jelas dan pembaruan berkala.
4. **Deployment:** Hanya dijalankan lokal untuk demo presentasi, atau perlu di-*hosting* (misal frontend di Vercel/Netlify + backend di VPS/Render)?
5. **Kelas `50 cendrawasih`:** Tahun emisi pada koin fisik di dataset perlu dicek agar data katalog tepat.
