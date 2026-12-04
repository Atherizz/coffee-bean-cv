# Pembagian Tugas & Panduan Koordinasi Tim: Pipeline CV & ML (PCVK)

Dokumen ini menjadi acuan kerja **3 anggota tim** khusus untuk pembangunan **pipeline Computer Vision & Machine Learning klasik (non-deep-learning)** dari awal pada proyek klasifikasi mutu biji kopi **USK-Coffee** (`Defect`, `Peaberry`, `Premium`).

> **Catatan cakupan:** Pengembangan aplikasi Web (`backend/` API + `frontend/` UI) ditangani terpisah oleh **Savero** di luar pembagian 3 track pipeline di bawah ini, sehingga tim fokus penuh pada kualitas segmentasi citra, ekstraksi fitur, dan pemodelan ML.

---

## Ringkasan Alur Pipeline

```text
Dataset USK-Coffee (3 Kelas)
  └──▶ Track 1: Data Prep & Segmentasi Citra (Savero)
         │  kirim: split.csv + ROI (500x500) + Mask + Bbox
         ▼
       Track 2: Ekstraksi 49 Fitur CV & Analisis Fitur (Jia)
         │  kirim: features.csv + extract_features()
         ▼
       Track 3: Training 4 Model, Evaluasi & Inference Wrapper (Alpret)
         │  kirim: model_bundle.joblib + benchmark_report.json + predict()
         ▼
       Website Platform: FastAPI + Vite/Svelte (Savero)
```

*(Penempatan Track 2 dan Track 3 dapat ditukar secara fleksibel sesuai kenyamanan masing-masing anggota, selama kontrak input/output antartrack tetap diikuti.)*

---

## 1. Rincian Tugas Per Anggota

### Track 1 — Data Prep & Segmentasi Citra (`Savero`)

**Tujuan utama:** Menghasilkan potongan gambar biji kopi yang bersih (**ROI**) beserta **mask biner** (`0` = latar belakang, `255` = objek biji) agar warna latar/meja tidak ikut terhitung saat ekstraksi fitur, sekaligus memisahkan banyak biji dalam satu foto.

* **File eksklusif yang dipegang (branch `feat/segmentation`):**
  * `ml/scripts/prepare_split.py` — kurasi, stratified split, dan sampel uji
  * `ml/cv/segmentation.py` — fungsi segmentasi single-bean & multi-bean
  * *(Opsional, jika membuat unit test mandiri)*: buat file baru `tests/test_segmentation.py` (jangan mengedit file test integrasi milik Track 3).
* **Ruang lingkup teknis:**
  1. **Kurasi & Split Dataset (`70 / 15 / 15`):**
     * Memindai folder dataset mentah (`data/raw/{defect,peaberry,premium}`), mengecek citra rusak/kosong, dan memastikan jumlah sampel per kelas seimbang.
     * Melakukan pembagian data secara *stratified* (**70% train, 15% validation, 15% test**) dengan `RANDOM_STATE = 42`, lalu menyimpannya ke `data/processed/split.csv`.
     * Menyiapkan beberapa foto sampel uji (single-bean dan *tray* gabungan multi-bean) di `ml/artifacts/samples/` untuk demo dan pengujian integrasi.
  2. **Segmentasi Single-Bean (`segment_single_bean`):**
     * *Resize + white padding* ke ukuran seragam **`500×500`** sambil menjaga rasio aspek biji (mencegah distorsi bentuk saat ekstraksi *circularity* dan *eccentricity*).
     * Konversi ruang warna `BGR -> CIE L*a*b*` untuk memaksimalkan pemisahan objek biji dari latar putih.
     * Jalankan **K-means Clustering (`K=2`)** pada ruang L\*a\*b\* dan pastikan klaster objek biji tidak tertukar dengan background.
     * Bersihkan mask memakai operasi morfologi: **Closing** (menutup celah dalam biji), **Opening** (menghilangkan bintik noise luar), mempertahankan komponen terbesar, dan **Dilasi** ringan (memulihkan tepi biji yang sempat tergerus saat clustering).
  3. **Segmentasi Multi-Bean / Batch (`segment_multi_beans`):**
     * Membangun segmentasi banyak biji dalam satu frame menggunakan mask K-means + **Distance Transform** + pencarian titik puncak lokal (*peak markers*) + algoritma **Watershed** untuk memisahkan biji yang saling bersentuhan.
     * Mengembalikan daftar setiap biji lengkap dengan `bean_index`, `bbox` (`[x, y, w, h]`), `roi_bgr` (`500×500`), `mask` (`500×500`), serta visualisasi tahap (`lab_vis_bgr`, `mask_full_bgr`).
* **Output serah terima:**
  * `data/processed/split.csv` berisi kolom `filepath`, `class_name`, `split`.
  * Fungsi `segment_single_bean(image_bgr)` (prioritas selesai lebih awal) dan `segment_multi_beans(image_bgr)`.

---

### Track 2 — Ekstraksi 49 Fitur CV & Analisis Fitur (`Jia`)

**Tujuan utama:** Menerjemahkan setiap citra `ROI` dan `mask` menjadi vektor numerik berisi **49 ciri visual** (warna, tekstur, dan bentuk geometri), membangun tabel fitur lengkap `features.csv`, serta memvalidasi kesiapan fitur sebelum tahap pemodelan.

* **File eksklusif yang dipegang (branch `feat/features`):**
  * `ml/cv/features.py` — fungsi ekstraksi 49 fitur warna, GLCM tekstur, dan bentuk
  * `ml/scripts/build_features.py` — pembangkit batch `data/processed/features.csv` + validasi fitur
  * *(Opsional, jika membuat unit test mandiri)*: buat file baru `tests/test_features.py` (jangan mengedit file test integrasi milik Track 3).
* **Ruang lingkup teknis:**
  1. **Ekstraksi 18 Fitur Warna (`RGB`, `HSV`, `CIE L*a*b*`):**
     * Konversi `roi_bgr` ke ruang warna RGB, HSV, dan CIE L\*a\*b\*.
     * Menghitung **Mean** dan **Standard Deviation** untuk ketiga kanal di setiap ruang warna, **khusus pada area piksel `mask > 0`** (`3 ruang × 3 kanal × 2 statistik = 18 fitur`).
  2. **Ekstraksi 26 Fitur Tekstur (`24 GLCM + 2 Grayscale Stats`):**
     * Mengonversi `roi_bgr` ke Grayscale dan melakukan **crop ketat** pada bounding box mask biji agar area *padding* latar putih tidak mendominasi pasangan piksel GLCM.
     * Menghitung matriks *Gray-Level Co-occurrence Matrix* (**GLCM**) dengan jarak `d = 1` pada 4 sudut (**`0°, 45°, 90°, 135°`**) untuk 6 properti: `contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`, `ASM` (`6 × 4 = 24 fitur`).
     * Menghitung `gray_mean` dan `gray_std` di area `mask > 0` (`2 fitur`).
  3. **Ekstraksi 5 Fitur Bentuk / Morfologi:**
     * Mengambil kontur eksternal terbesar pada `mask` dan menghitung `area`, `perimeter`, `circularity` ($4\pi \cdot \text{Area} / \text{Perimeter}^2$), `eccentricity` (dari `cv2.fitEllipse`), dan `solidity` (rasio luas terhadap *convex hull*).
  4. **Ekstraksi Massal (`build_features.py`) & Eksplorasi Fitur:**
     * Menjalankan `segment_single_bean()` (Track 1) pada seluruh data di `split.csv` (disarankan memakai `ProcessPoolExecutor` agar cepat) hingga menghasilkan **`data/processed/features.csv`**.
     * Memastikan nol nilai `NaN`/`Inf`, mengecek distribusi tiap kelompok fitur antar kelas (`Defect`, `Peaberry`, `Premium`), serta menganalisis skala fitur (`StandardScaler`) dan reduksi **PCA (`n_components=0.95`)**.
* **Output serah terima:**
  * Fungsi `extract_features(roi_bgr, mask)` yang mengembalikan tepat 49 key sesuai `FEATURE_NAMES` di `ml/config.py`.
  * File `data/processed/features.csv` lengkap beserta ringkasan inspeksi kualitas fitur.

---

### Track 3 — Training Model Klasik, Evaluasi & Inference Wrapper (`Alpret`)

**Tujuan utama:** Menguji algoritma Machine Learning konvensional dari referensi jurnal secara adil, menyusun laporan evaluasi ke `benchmark_report.json`, serta menyatukan Track 1 + Track 2 + model pemenang menjadi antarmuka `CoffeeBeanClassifier` siap pakai untuk backend Website.

* **File eksklusif yang dipegang (branch `feat/training-eval`):**
  * `ml/train.py` — training 4 model, PCA, Uji Ablasi, MDI Importance, dan export artefak
  * `ml/inference.py` — wrapper `CoffeeBeanClassifier.predict()` terpadu
  * `tests/test_ml_pipeline.py` — pengujian kontrak & *integration smoke test* gabungan akhir
* **Ruang lingkup teknis:**
  1. **Benchmark 4 Model Klasik × 2 Skenario (`All Features` vs `PCA`):**
     * Menggunakan 4 model non-neural-network gabungan referensi tiga jurnal: **SVM (kernel RBF)**, **Random Forest**, **KNN**, dan **LDA** — dijalankan otomatis dalam satu loop di atas `train` split dari `features.csv`.
     * Untuk tiap model, jalankan **`GridSearchCV` + `5-fold StratifiedKFold`** pada dua pipeline:
       * `StandardScaler -> Classifier` (`49` fitur penuh)
       * `StandardScaler -> PCA(0.95) -> Classifier` (fitur tereduksi)
     * *(Pencegahan data leakage: `StandardScaler` dan `PCA` wajib berada di dalam `sklearn.pipeline.Pipeline` agar hanya mempelajari statistik data `train`, bukan `val`/`test`.)*
  2. **Seleksi Model, Uji Ablasi & MDI Feature Importance:**
     * Memilih **1 Model Pemenang** berdasarkan skor terbaik di **`val` set** (bukan `test` set).
     * Mengevaluasi seluruh 8 kandidat model pada **`test` set** untuk mencatat `Test Accuracy`, `Macro-Precision`, `Macro-Recall`, `Macro-F1`, `ROC-AUC`, `best_params`, dan `Confusion Matrix 3×3`.
     * Menjalankan **Uji Ablasi** (*Color Only [18]* vs *Texture Only [26]* vs *Shape Only [5]* vs *All Combined [49]*) dan mengekstrak **MDI Feature Importance** dari Random Forest (`All Features`).
  3. **Export Artefak & Inference Wrapper (`CoffeeBeanClassifier`):**
     * Menyimpan model pemenang (`model + scaler + pca opsional + metadata`) ke **`ml/artifacts/model_bundle.joblib`** dan laporan lengkap ke **`ml/artifacts/benchmark_report.json`**.
     * Mengimplementasikan `CoffeeBeanClassifier.predict(image_bgr, mode="auto"|"single"|"batch")` yang menggabungkan `Track 1 -> Track 2 -> model` beserta gambar overlay bbox berwarna per kelas.
* **Output serah terima ke Website:**
  * `ml/artifacts/model_bundle.joblib`, `ml/artifacts/benchmark_report.json`, serta `CoffeeBeanClassifier` yang lolos test mode `single` dan `batch`.

---

## 2. Mengapa Perbandingan 4 Model Dijadikan Satu Track?

Keempat algoritma (**SVM RBF, Random Forest, KNN, LDA**) tidak dibagi per orang karena:
* Di `scikit-learn`, keempatnya memakai struktur pipeline yang identik—perbedaannya hanya pada daftar estimator dan kamus `param_grid` di dalam satu loop training otomatis.
* Bobot pemrosesan citra PCVK berpusat pada segmentasi objek (Track 1) dan perancangan 49 fitur domain-spesifik (Track 2), sehingga membagi ketiga tahap berdasarkan aliran data menjaga beban kerja tim lebih merata.

---

## 3. Kontrak Bersama (`ml/config.py`)

Sebelum mulai ngoding di branch masing-masing, seluruh anggota menyepakati konstanta di `ml/config.py` pada `main` (perubahan selanjutnya wajib disepakati bersama):

| Item Kontrak | Ketentuan Terkunci | Dampak Jika Berbeda |
|---|---|---|
| **Nama & Urutan Kelas (`CLASS_NAMES`)** | `["Defect", "Peaberry", "Premium"]` | Indeks Confusion Matrix & probabilitas antar model/UI tertukar |
| **Seed Acak (`RANDOM_STATE`)** | `42` | Hasil split dan eksperimen tidak deterministik antar laptop |
| **Format ROI & Mask (Track 1 → 2)** | `roi_bgr`: `(500, 500, 3) uint8` BGR<br>`mask`: `(500, 500) uint8` nilai `{0, 255}`<br>`bbox`: `[x, y, w, h]` integer piksel | Error dimensi array atau ekstraksi fitur membaca area background |
| **Daftar 49 Fitur (`FEATURE_NAMES`)** | **Warna (18):** `rgb_{r,g,b}_{mean,std}`, `hsv_{h,s,v}_{mean,std}`, `lab_{l,a,b}_{mean,std}`<br>**Tekstur (26):** `{contrast,dissimilarity,homogeneity,energy,correlation,ASM}_deg{0,45,90,135}`, `gray_mean`, `gray_std`<br>**Bentuk (5):** `area`, `perimeter`, `circularity`, `eccentricity`, `solidity` | Urutan kolom training tidak cocok dengan fitur saat inferensi |
| **Environment Python** | Versi `scikit-learn`, `numpy`, `opencv-python`, `scikit-image`, `joblib` wajib seragam | File `.joblib` gagal diload di laptop anggota lain |

---

## 4. Jadwal Kerja 7 Hari (Estafet Bertahap)

Dengan waktu 1 minggu dan dataset USK-Coffee yang sudah tersedia, gunakan skema **estafet bertahap tanpa kode sementara**:

```text
Hari 1–2 | Setup Bersama & Prioritas Awal Single-Bean
  ├── Semua Anggota    : Rapat 15 menit finalisasi kontrak `ml/config.py` + signature fungsi
  │                      di `main`, samakan `.venv` Python, & download dataset ke `data/raw/`.
  ├── Savero (Track 1) : Selesaikan `ml/scripts/prepare_split.py` (`split.csv` + sampel uji) dan
  │                      `segment_single_bean()` lebih dulu (tanpa menunggu Watershed selesai).
  └── Jia & Alpret     : Pelajari kontrak input/output tiap stub, rapikan `.venv`, dan susun
                         kerangka kode modul masing-masing (`features.py` & `train.py`).

Hari 3–4 | Estafet #1 — Kerja Paralel di Atas Data Asli
  ├── Savero (Track 1) : Merge `prepare_split.py` + `segment_single_bean()` ke `main`, lalu lanjut
  │                      mengerjakan dan me-tuning `segment_multi_beans()` (Watershed) di belakang.
  └── Jia (Track 2)    : Ambil `split.csv` & `segment_single_bean()` final -> implementasikan 49 fitur
                         (`features.py`), jalankan `build_features.py` hingga menghasilkan
                         `data/processed/features.csv` asli, serta cek distribusi & PCA.

Hari 5 | Estafet #2 — Training & Evaluasi 4 Model Klasik
  └── Alpret (Track 3) : Ambil `features.py` & `features.csv` penuh -> jalankan `ml/train.py` untuk
                         menghasilkan `ml/artifacts/model_bundle.joblib` & `benchmark_report.json`.

Hari 6 | Integrasi Penuh & Sambung ke Website
  ├── Integrasi ML     : Savero merge `segment_multi_beans()`, lalu Alpret sambungkan Track 1 +
  │                      Track 2 + `model_bundle` di `ml/inference.py` (`CoffeeBeanClassifier`)
  │                      dan jalankan `pytest` pada `tests/test_ml_pipeline.py`.
  └── Integrasi Web    : Artefak model & `ml/inference.py` dipasang ke backend FastAPI + Svelte.

Hari 7 | Buffer Wajib & Finalisasi Presentasi
  └── Pengujian end-to-end (upload foto single & multi-bean di Web), perapihan edge case,
      screenshot hasil visual & benchmark untuk laporan akhir, dan persiapan presentasi.
```

---

## 5. Sumber Dataset & Setup Cepat

1. **Unduh Dataset USK-Coffee (Google Drive):**
   * Link folder utama: `https://drive.google.com/drive/folders/1svKDvDBaE31cHDTU0ESgfsgzVvgb7oPy`
   * Di dalamnya terdapat pembagian `train`, `val`, `test`. **Ambil hanya 3 kelas yang dipakai (`defect`, `peaberry`, `premium`)** — **jangan sertakan `longberry`** — lalu gabung ke:
     ```text
     data/raw/
     ├── defect/
     ├── peaberry/
     └── premium/
     ```
2. **Setup Virtual Environment (`.venv`) yang Seragam:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -e ".[dev]"
   ```
   *(Disarankan menyimpan `pip freeze > requirements.txt` di `main` pada Hari 1 agar versi `scikit-learn`, `scikit-image`, dan `opencv-python` identik di semua laptop.)*

---

## 6. Kepemilikan File, Aturan Git & Penggunaan Notebook / Colab

### A. Peta Kepemilikan File (Ketiga Anggota Kerja di File Berbeda)

| Pihak | Branch Git | File Kode yang Diedit (Eksklusif) | Status Sentuhan Tim Lain |
|---|---|---|---|
| **Savero (Track 1)** | `feat/segmentation` | `ml/scripts/prepare_split.py`, `ml/cv/segmentation.py`, *(opsional)* `tests/test_segmentation.py` | Hanya di-`import` oleh Track 2 & Track 3 |
| **Jia (Track 2)** | `feat/features` | `ml/cv/features.py`, `ml/scripts/build_features.py`, *(opsional)* `tests/test_features.py` | Hanya di-`import` oleh Track 3 |
| **Alpret (Track 3)** | `feat/training-eval` | `ml/train.py`, `ml/inference.py`, `tests/test_ml_pipeline.py` | Dipanggil oleh Backend Web |
| **Kontrak Bersama** | `main` (dikunci Hari 1) | `ml/config.py` | **Read-only** (*hanya dibaca*; perubahan wajib sepakat bersama) |

### B. Aturan Penggunaan Jupyter Notebook / Google Colab
* **Khusus untuk eksplorasi saja:** Jika ingin mencoba parameter segmentasi/Watershed, melihat visual mask, mengecek histogram fitur, atau mengetes model di **Jupyter Notebook (`.ipynb`) / Google Colab**, silakan digunakan **sebatas tahap eksplorasi dan eksperimen awal**.
* **Hasil akhir wajib masuk ke modul Python (`.py`) sesuai kontrak track:** Pipeline utama proyek dan integrasi Backend Website hanya mengimpor file `.py` (`ml/cv/`, `ml/scripts/`, `ml/train.py`, `ml/inference.py`), **bukan `.ipynb`**. Begitu parameter/rumus dirasa cocok saat eksplorasi, pindahkan kodenya ke file `.py` masing-masing dan jangan menumpuk file `.ipynb` di dalam folder `ml/`.

### C. Aturan Git & Artefak
* `data/raw/*`, `data/processed/*`, `ml/artifacts/*.joblib`, dan `ml/artifacts/samples/*` sudah di-ignore oleh `.gitignore`.
* Dataset mentah (`data/raw/`) dan artefak `.joblib` (jika berukuran besar) dibagikan melalui Google Drive tim; untuk `ml/artifacts/benchmark_report.json` yang ringan dapat ikut di-commit atau disinkronkan bersama tim.
* Setelah Track 1, 2, dan 3 digabung ke `main`, **Alpret (Track 3)** menjalankan `pytest tests/test_ml_pipeline.py` untuk memastikan alur single & batch berjalan tanpa error sebelum disambungkan ke website.
