# Hitungan Manual Ekstraksi Fitur (10 Fitur)

Sesuai [features.py](coin_classifier/features.py) dan [config.py](coin_classifier/config.py).
Vektor fitur = `[H_mean, H_std, S_mean, S_std, V_mean, V_std, contrast, correlation, energy, homogeneity]`.

> Semua statistik hanya dari piksel **di dalam mask koin** (`hsv[mask > 0]`).
> Contoh di bawah memakai data kecil agar bisa dihitung tangan. Semua angka sudah diverifikasi dengan kode asli.

---

## BAGIAN 1 - Fitur HSV (6 fitur)

Misalkan ada **5 piksel koin** (N = 5), Hue skala OpenCV (0-179):

| Piksel | H   | S   | V   |
|--------|-----|-----|-----|
| 1      | 175 | 100 | 200 |
| 2      | 177 | 110 | 180 |
| 3      | 179 | 120 | 160 |
| 4      | 1   | 130 | 140 |
| 5      | 3   | 140 | 120 |

### 1.1 S_mean dan S_std (std populasi, `np.std` ddof=0)

- S_mean = (100+110+120+130+140)/5 = **120**
- Deviasi: -20, -10, 0, 10, 20 -> kuadrat: 400, 100, 0, 100, 400 (jumlah 1000)
- S_std = sqrt(1000/5) = sqrt(200) = **14,142**

### 1.2 V_mean dan V_std

- V_mean = (200+180+160+140+120)/5 = **160**
- Deviasi: 40, 20, 0, -20, -40 -> kuadrat: 1600, 400, 0, 400, 1600 (jumlah 4000)
- V_std = sqrt(4000/5) = sqrt(800) = **28,284**

### 1.3 H_mean dan H_std (sirkular, `circular_hue=True`)

Hue adalah sudut, sehingga 175 dan 3 sebenarnya berdekatan (sama-sama merah).

**Langkah 1 - ubah ke sudut:** theta = H x 2 derajat

| H   | theta (derajat) | setara (relatif 360) | cos(theta) | sin(theta) |
|-----|-----------------|----------------------|-----------|-----------|
| 175 | 350 | -10 | 0,98481 | -0,17365 |
| 177 | 354 | -6  | 0,99452 | -0,10453 |
| 179 | 358 | -2  | 0,99939 | -0,03490 |
| 1   | 2   | +2  | 0,99939 | +0,03490 |
| 3   | 6   | +6  | 0,99452 | +0,10453 |
| **Jumlah** | | | 4,97263 | -0,17365 |
| **Rata-rata** | | | **0,99453** | **-0,03473** |

**Langkah 2 - mean sudut:**
mean = atan2(-0,03473; 0,99453) = -1,999 derajat = 358,0 derajat
H_mean = 358,0 / 2 = **179,0**

**Langkah 3 - panjang resultan R:**
R = sqrt(0,99453^2 + 0,03473^2) = sqrt(0,98909 + 0,00121) = **0,99513**

**Langkah 4 - std sirkular:**
std_rad = sqrt(-2 ln R) = sqrt(-2 x (-0,004880)) = sqrt(0,00976) = 0,09879 rad
= 5,660 derajat -> H_std = 5,660 / 2 = **2,83**

**Perbandingan (kenapa pakai sirkular):**
Mean biasa = (175+177+179+1+3)/5 = 87 (hijau, SALAH) dan std = 85,7 (terlalu besar).
Sirkular memberi 179,0 (merah, BENAR) dan std 2,83.

### Hasil HSV
`[179,0 ; 2,83 ; 120 ; 14,14 ; 160 ; 28,28]`

---

## BAGIAN 2 - Fitur GLCM (4 fitur)

### 2.1 Kuantisasi ke level 1..L (kode: `gray*L//256 + 1`, L = 16)

Rumus: `q = floor(gray x 16 / 256) + 1 = floor(gray/16) + 1`; background dipaksa **0**.

Contoh citra 4x4. Kolom ke-4 adalah **background** (mask = 0), sisanya 12 piksel koin:

| Gray asli | | | | -> q (1..16) | | | |
|---|---|---|---|---|---|---|---|
| 20 | 35 | 50 | bg | 2 | 3 | 4 | 0 |
| 20 | 35 | 50 | bg | 2 | 3 | 4 | 0 |
| 70 | 90 | 50 | bg | 5 | 6 | 4 | 0 |
| 70 | 90 | 110 | bg | 5 | 6 | 7 | 0 |

Contoh: 20//16+1 = 2; 35//16+1 = 3; 50//16+1 = 4; 70//16+1 = 5; 90//16+1 = 6; 110//16+1 = 7.

Level 0 (background) kemudian **dibuang** dari matriks (`[1:, 1:]`), sehingga tidak ada pasangan yang
menyentuh background (termasuk tepi koin) yang ikut terhitung. Jadi hanya area 4x3 yang dihitung.

> Pada contoh, hanya level 2-7 yang muncul, jadi tabel dicetak 6x6 saja (level lain bernilai 0).

### 2.2 Bangun GLCM sudut 0 derajat (d=1, tetangga kanan), symmetric

Pasangan horizontal (kiri, kanan) di dalam koin:

- Baris 1: (2,3), (3,4)
- Baris 2: (2,3), (3,4)
- Baris 3: (5,6), (6,4)
- Baris 4: (5,6), (6,7)

Total 8 pasangan. **Symmetric** = ditambah transposnya, jadi 16 hitungan.

Matriks hitungan (baris = i, kolom = j):

| i\j | 2 | 3 | 4 | 5 | 6 | 7 | Jumlah baris |
|---|---|---|---|---|---|---|---|
| 2 | 0 | 2 | 0 | 0 | 0 | 0 | 2 |
| 3 | 2 | 0 | 2 | 0 | 0 | 0 | 4 |
| 4 | 0 | 2 | 0 | 0 | 1 | 0 | 3 |
| 5 | 0 | 0 | 0 | 0 | 2 | 0 | 2 |
| 6 | 0 | 0 | 1 | 2 | 0 | 1 | 4 |
| 7 | 0 | 0 | 0 | 0 | 1 | 0 | 1 |

Total = 16.

### 2.3 Normalisasi: P(i,j) = hitungan / 16

Entri bernilai 2 menjadi 2/16 = 0,125; entri bernilai 1 menjadi 1/16 = 0,0625.

### 2.4 Hitung 4 properti (sudut 0 derajat)

**Contrast** = sum P(i,j) x (i-j)^2

- Selisih 1: ada 14 entri-hitungan (4 dari (2,3)/(3,2), 4 dari (3,4)/(4,3), 4 dari (5,6)/(6,5), 2 dari (6,7)/(7,6)) -> 14 x 1 = 14
- Selisih 2: 2 entri-hitungan ((6,4),(4,6)) -> 2 x 4 = 8
- Contrast = (14 + 8) / 16 = 22/16 = **1,375**

**Homogeneity** = sum P / (1 + (i-j)^2)

- Selisih 1: 14 / (1+1) = 7
- Selisih 2: 2 / (1+4) = 0,4
- Homogeneity = (7 + 0,4) / 16 = **0,4625**

**Energy** = sqrt(ASM), ASM = sum P^2

- Sum hitungan^2 = 6 entri bernilai 2 (6 x 4 = 24) + 4 entri bernilai 1 (4 x 1 = 4) = 28
- ASM = 28 / 256 = 0,109375
- Energy = sqrt(0,109375) = **0,3307**

**Correlation** = sum P(i,j) (i-mu_i)(j-mu_j) / (sigma_i sigma_j)

- Matriks simetris, sehingga mu_i = mu_j dan sigma_i = sigma_j.
- mu = (2x2 + 3x4 + 4x3 + 5x2 + 6x4 + 7x1) / 16 = 69/16 = 4,3125
- E[i^2] = (4x2 + 9x4 + 16x3 + 25x2 + 36x4 + 49x1) / 16 = 335/16 = 20,9375
- Varians = 20,9375 - 4,3125^2 = 20,9375 - 18,5977 = 2,3398
- E[ij] = (24 + 48 + 120 + 48 + 84)/16 = 324/16 = 20,25
- Kovarians = 20,25 - 18,5977 = 1,6523
- Correlation = 1,6523 / 2,3398 = **0,7062**

### 2.5 Sudut lain (45, 90, 135 derajat)

Prosedurnya sama persis (ganti arah tetangga). Hasil:

| Sudut | Total hitungan | Contrast | Correlation | Energy | Homogeneity |
|---|---|---|---|---|---|
| 0 | 16 | 1,3750 | 0,7062 | 0,3307 | 0,4625 |
| 45 | 12 | 3,5000 | 0,3488 | 0,3333 | 0,4265 |
| 90 | 18 | 3,0000 | 0,2987 | 0,3425 | 0,7000 |
| 135 | 12 | 2,5000 | 0,2593 | 0,3333 | 0,3500 |

Arah tetangga: 0 derajat = (baris, kolom+1); 45 derajat = (baris-1, kolom+1); 90 derajat = (baris-1, kolom); 135 derajat = (baris-1, kolom-1).

### 2.6 Rata-rata 4 sudut (invarian rotasi)

- Contrast = (1,375 + 3,5 + 3,0 + 2,5) / 4 = 10,375 / 4 = **2,5938**
- Correlation = (0,7062 + 0,3488 + 0,2987 + 0,2593) / 4 = 1,6130 / 4 = **0,4032**
- Energy = (0,3307 + 0,3333 + 0,3425 + 0,3333) / 4 = 1,3398 / 4 = **0,3350**
- Homogeneity = (0,4625 + 0,4265 + 0,7000 + 0,3500) / 4 = 1,9390 / 4 = **0,4847**

### Hasil GLCM
`[2,5938 ; 0,4032 ; 0,3350 ; 0,4847]`

---

## BAGIAN 3 - Vektor fitur akhir (10D)

| # | Fitur | Nilai |
|---|---|---|
| 1 | H_mean | 179,00 |
| 2 | H_std | 2,83 |
| 3 | S_mean | 120,00 |
| 4 | S_std | 14,14 |
| 5 | V_mean | 160,00 |
| 6 | V_std | 28,28 |
| 7 | GLCM_contrast | 2,5938 |
| 8 | GLCM_correlation | 0,4032 |
| 9 | GLCM_energy | 0,3350 |
| 10 | GLCM_homogeneity | 0,4847 |

> Catatan: contoh HSV (5 piksel) dan GLCM (citra 4x4) dibuat terpisah agar sederhana. Pada pipeline asli,
> keduanya dihitung dari koin yang sama (citra 128x128, hanya piksel di dalam mask), lalu digabung
> `np.concatenate([HSV(6), GLCM(4)])` di [feature_extractor.py](coin_classifier/feature_extractor.py).
> Sebelum masuk SVM, vektor ini distandarisasi dengan scaler: z = (x - mean_train) / std_train.
