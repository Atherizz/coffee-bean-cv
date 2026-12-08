# Pembagian Tugas & Panduan Koordinasi Tim: Pipeline CV & ML (PCVK)

Dokumen ini menjadi acuan kerja **3 anggota tim** untuk membangun **pipeline Computer Vision & Machine Learning klasik (non-deep-learning)** pada proyek klasifikasi mutu biji kopi **USK-Coffee** (`Defect`, `Peaberry`, `Premium`).

> **Catatan cakupan:** Pengembangan aplikasi Web (`backend/` API + `frontend/` UI) ditangani terpisah oleh **Savero** di luar pembagian 3 track pipeline di bawah ini, sehingga tim fokus penuh pada kualitas segmentasi citra, ekstraksi fitur, dan pemodelan ML.

---

## Ringkasan Alur Kerja: VSCode + Google Colab + Google Drive

Agar proses Computer Vision mudah dipresentasikan secara visual sekaligus terintegrasi rapi ke Backend Website, setiap track dikerjakan di **1 notebook Colab (`ml/notebooks/*.ipynb`)** yang terhubung ke kontrak repo (`ml/config.py`) dan **Google Drive bersama**:

```text
Google Drive Tim (MyDrive/PCVK_CoffeeBean/data/raw/)
  └──▶ Colab 01 — Savero (ml/notebooks/01_savero_data_and_segmentation.ipynb)
         │  simpan kode final -> ml/cv/segmentation.py & ml/scripts/prepare_split.py
         │  ekspor Drive -> outputs/split.csv + outputs/samples/
         ▼
       Colab 02 — Jia (ml/notebooks/02_jia_features_and_pca.ipynb)
         │  lengkapi cell # TODO -> simpan fungsi final -> ml/cv/features.py
         │  ekspor Drive -> outputs/features.csv
         ▼
       Colab 03 — Alpret (ml/notebooks/03_alpret_train_eval_export.ipynb)
         │  lengkapi cell # TODO -> simpan wrapper final -> ml/inference.py
         │  ekspor Drive -> outputs/artifacts/ (model_bundle.joblib + benchmark_report.json)
         ▼
       Website Platform: FastAPI + Vite/Svelte (Savero)
         └─ baca ml/artifacts/* + import ml.inference.CoffeeBeanClassifier
```

*(Penempatan Track 2 dan Track 3 dapat ditukar sesuai kesepakatan anggota, selama kontrak input/output antartrack tetap diikuti.)*

---

## Referensi 3 Jurnal Final (Acuan Metodologi)

Seluruh rancangan pipeline menyintesis 3 jurnal utama kelompok:
1. **Septiarini et al. (2024)** (*IAES IJ-AI*) — acuan normalisasi `500×500`, ruang warna `CIE L*a*b*`, segmentasi `K-means (K=2)` + dilasi morfologi, ekstraksi multi-fitur, dan reduksi dimensi `PCA`.
2. **Army, Fadlil, & Sunardi (2026)** (*SinkrOn*) — acuan `GLCM` 4 sudut (`0°, 45°, 90°, 135°`), statistik warna `RGB`, `Random Forest` + `GridSearchCV` 5-fold, dan analisis **MDI Feature Importance**.
3. **Dini & Suhendar (2025)** (*bit-Tech*) — acuan fitur bentuk (`area`, `perimeter`, `circularity`), statistik intensitas (`gray_mean`, `gray_std`), `StandardScaler`, **SVM (kernel RBF)**, serta pengembangan **multi-bean** (Watershed) untuk mengatasi keterbatasan citra tunggal.

---

## 1. Rincian Tugas Per Anggota

### Track 1 — Data Prep & Segmentasi Citra (`Savero`)

**Tujuan utama:** Menghasilkan potongan gambar biji kopi yang bersih (**ROI**) beserta **mask biner** (`0` = latar belakang, `255` = objek biji) agar warna latar/meja tidak ikut terhitung saat ekstraksi fitur, sekaligus memisahkan banyak biji dalam satu foto.

* **File eksklusif yang dipegang (branch `feat/segmentation`):**
  * `ml/notebooks/01_savero_data_and_segmentation.ipynb` — notebook Colab Track 1 + visualisasi presentasi
  * `ml/scripts/prepare_split.py` — kurasi, stratified split, dan sampel uji
  * `ml/cv/segmentation.py` — fungsi segmentasi single-bean & multi-bean
* **Ruang lingkup teknis:**
  1. **Kurasi & Split Dataset (`70 / 15 / 15`):**
     * Memindai folder dataset mentah di Drive (`data/raw/{defect,peaberry,premium}`), mengecek citra rusak/kosong, dan memastikan keseimbangan sampel.
     * Membagi data secara *stratified* (**70% train, 15% validation, 15% test**) dengan `RANDOM_STATE = 42`, lalu menyimpannya ke `outputs/split.csv` di Drive.
     * Menyiapkan 4–6 foto sampel uji (single-bean dan *tray* gabungan multi-bean) di `outputs/samples/` untuk demo Colab & Website.
  2. **Segmentasi Single-Bean (`segment_single_bean`):**
     * *Resize + white padding* ke **`500×500`** sambil menjaga rasio aspek biji (mencegah distorsi bentuk saat ekstraksi *circularity* dan *eccentricity*).
     * Konversi ruang warna `BGR -> CIE L*a*b*`, jalankan **K-means Clustering (`K=2`)**, dan pastikan klaster objek biji tidak tertukar dengan latar belakang putih.
     * Bersihkan mask dengan morfologi: **Closing**, **Opening**, pertahankan komponen terbesar (*largest connected component*), dan **Dilasi** ringan.
  3. **Segmentasi Multi-Bean / Batch (`segment_multi_beans`):**
     * Memisahkan banyak biji dalam satu foto memakai mask K-means + **Distance Transform** + pencarian *peak markers* + **Watershed**.
     * Mengembalikan daftar setiap biji lengkap dengan `bean_index`, `bbox` (`[x, y, w, h]`), `roi_bgr` (`500×500`), `mask` (`500×500`), serta visualisasi `lab_vis_bgr` dan `mask_full_bgr`.
* **Output serah terima:**
  * `outputs/split.csv` dan `outputs/samples/` di Google Drive bersama.
  * Modul `ml/cv/segmentation.py` ter-merge ke Git (`segment_single_bean` diprioritaskan selesai lebih awal sebelum tuning `segment_multi_beans`).

---

### Track 2 — Ekstraksi 49 Fitur CV & Analisis Fitur (`Jia`)

**Tujuan utama:** Menerjemahkan setiap citra `ROI` dan `mask` menjadi vektor numerik berisi **49 ciri visual** (warna, tekstur, dan bentuk geometri), membangun tabel fitur lengkap `features.csv`, serta memvalidasi kesiapan fitur sebelum tahap pemodelan.

* **File eksklusif yang dipegang (branch `feat/features`):**
  * `ml/notebooks/02_jia_features_and_pca.ipynb` — notebook Colab Track 2 (diisi langsung pada cell `# TODO` + visualisasi presentasi)
  * `ml/cv/features.py` — fungsi `extract_features()` final agar bisa di-import Track 3 & Backend
  * `ml/scripts/build_features.py` — *(opsional untuk CLI lokal)* pembangkit batch `features.csv`
* **Ruang lingkup teknis:**
  1. **Ekstraksi 18 Fitur Warna (`RGB`, `HSV`, `CIE L*a*b*`):**
     * Konversi `roi_bgr` ke ruang warna RGB, HSV, dan CIE L\*a\*b\*.
     * Menghitung **Mean** dan **Standard Deviation** untuk ketiga kanal di setiap ruang warna, **khusus pada piksel `mask > 0`** (`3 ruang × 3 kanal × 2 statistik = 18 fitur`).
  2. **Ekstraksi 26 Fitur Tekstur (`24 GLCM + 2 Grayscale Stats`):**
     * Mengonversi `roi_bgr` ke Grayscale dan melakukan **crop ketat** pada bounding box mask biji agar area *padding* latar putih tidak mendominasi pasangan piksel GLCM.
     * Menghitung matriks **GLCM** dengan jarak `d = 1` pada 4 sudut (**`0°, 45°, 90°, 135°`**) untuk 6 properti: `contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`, `ASM` (`6 × 4 = 24 fitur`).
     * Menghitung `gray_mean` dan `gray_std` di area `mask > 0` (`2 fitur`).
  3. **Ekstraksi 5 Fitur Bentuk / Morfologi:**
     * Mengambil kontur eksternal terbesar pada `mask` dan menghitung `area`, `perimeter`, `circularity` ($4\pi \cdot \text{Area} / \text{Perimeter}^2$), `eccentricity` (via `cv2.fitEllipse`), dan `solidity` (rasio luas terhadap *convex hull*).
  4. **Ekstraksi Massal & Analisis Fitur + PCA:**
     * Memanggil `segment_single_bean()` (dari `ml/cv/segmentation.py`) dan `extract_features()` ke seluruh baris `split.csv` di Colab → ekspor **`outputs/features.csv`** ke Drive.
     * Memastikan nol nilai `NaN`/`Inf`, memvisualisasikan sebaran fitur antar kelas (`Defect`, `Peaberry`, `Premium`), memverifikasi kebutuhan `StandardScaler`, dan menganalisis reduksi **PCA (`n_components=0.95`)**.
* **Output serah terima:**
  * Notebook `02_jia_features_and_pca.ipynb` + fungsi `extract_features` tersimpan rapi di `ml/cv/features.py`.
  * File `outputs/features.csv` lengkap di Google Drive bersama.

---

### Track 3 — Training Model Klasik, Evaluasi & Export ke Backend (`Alpret`)

**Tujuan utama:** Menguji 4 algoritma Machine Learning konvensional secara adil tanpa *data leakage*, menyusun laporan evaluasi & grafik presentasi, mengekspor artefak model siap pakai untuk backend website, serta menghubungkan wrapper `CoffeeBeanClassifier`.

* **File eksklusif yang dipegang (branch `feat/training-eval`):**
  * `ml/notebooks/03_alpret_train_eval_export.ipynb` — notebook Colab Track 3 (diisi langsung pada cell `# TODO` + visualisasi & export)
  * `ml/inference.py` — wrapper `CoffeeBeanClassifier.predict()` terpadu
  * `ml/train.py` — *(opsional untuk CLI lokal)*
  * `tests/test_ml_pipeline.py` — pengujian integrasi akhir
* **Ruang lingkup teknis:**
  1. **Benchmark 4 Model Klasik × 2 Skenario (`All Features` vs `PCA`):**
     * Menggunakan 4 model non-neural-network: **SVM (kernel RBF)**, **Random Forest**, **KNN**, dan **LDA** — dijalankan dengan **`GridSearchCV` + `5-fold StratifiedKFold`** pada `train` split dari `features.csv`.
     * Dua pipeline wajib:
       * `StandardScaler -> Classifier` (`49` fitur penuh)
       * `StandardScaler -> PCA(0.95) -> Classifier` (fitur tereduksi)
     * *(Pencegahan data leakage: `StandardScaler` dan `PCA` wajib berada di dalam `sklearn.pipeline.Pipeline`.)*
  2. **Seleksi Model, Uji Ablasi & MDI Feature Importance:**
     * Memilih **1 Model Pemenang** berdasarkan skor terbaik di **`val` set** (bukan `test` set).
     * Mengevaluasi seluruh 8 kandidat model pada **`test` set** (`Test Accuracy`, `Macro-Precision`, `Macro-Recall`, `Macro-F1`, `ROC-AUC`, `best_params`, `Confusion Matrix 3×3`, dan `per_class` metrics).
     * Menjalankan **Uji Ablasi** (*Color Only [18]* vs *Texture Only [26]* vs *Shape Only [5]* vs *All Combined [49]*) dan mengekstrak **MDI Feature Importance** dari Random Forest (`All Features`).
  3. **Export Artefak & Inference Wrapper (`CoffeeBeanClassifier`):**
     * Mengekspor artefak ke Drive (`outputs/artifacts/`) lalu menyalinnya ke `ml/artifacts/` di repo:
       * **`model_bundle.joblib`** (`model`, `scaler`, `pca`, `feature_names`, `class_names`, `model_name`, `uses_pca`, `is_mock: False`, `created_at`)
       * **`benchmark_report.json`** (sesuai skema `BenchmarkReport` di `frontend/src/lib/types.ts`, dengan `winner.name` berformat `"{model} + {variant}"`)
       * *(Opsional)* `model_contract.json` berisi checksum & versi library Colab agar mudah dicek saat dijalankan di backend lokal.
     * Mengimplementasikan `CoffeeBeanClassifier.predict(image_bgr, mode="auto"|"single"|"batch")` pada `ml/inference.py` yang menggabungkan `Track 1 -> Track 2 -> model_bundle`.
* **Output serah terima ke Website:**
  * Artefak lengkap di `ml/artifacts/` (`model_bundle.joblib`, `benchmark_report.json`) serta `ml/inference.py` yang lolos `pytest tests/test_contracts.py` dan `pytest tests/test_ml_pipeline.py`.

---

## 2. Mengapa Perbandingan 4 Model Dijadikan Satu Track?

Keempat algoritma (**SVM RBF, Random Forest, KNN, LDA**) tidak dibagi per orang karena:
* Di `scikit-learn`, keempatnya berbagi struktur `Pipeline` dan `GridSearchCV` yang identik—perbedaannya hanya pada estimator dan kamus `param_grid`.
* Bobot pengolahan citra PCVK berpusat pada segmentasi objek (Track 1) dan perancangan 49 fitur domain-spesifik (Track 2), sehingga membagi ketiga tahap berdasarkan aliran data membuat beban kerja tim lebih seimbang.

---

## 3. Kontrak Bersama (`ml/config.py`)

Konstanta di `ml/config.py` disepakati bersama sebagai patokan baku di `main`:

| Item Kontrak | Ketentuan Terkunci | Dampak Jika Berbeda |
|---|---|---|
| **Nama & Urutan Kelas (`CLASS_NAMES`)** | `["Defect", "Peaberry", "Premium"]` | Indeks Confusion Matrix & probabilitas antar model/UI tertukar |
| **Seed Acak (`RANDOM_STATE`)** | `42` | Hasil split dan eksperimen tidak deterministik |
| **Format ROI & Mask (Track 1 → 2)** | `roi_bgr`: `(500, 500, 3) uint8` BGR<br>`mask`: `(500, 500) uint8` nilai `{0, 255}`<br>`bbox`: `[x, y, w, h]` integer piksel | Error dimensi array atau ekstraksi fitur membaca area background |
| **Daftar 49 Fitur (`FEATURE_NAMES`)** | **Warna (18):** `rgb_{r,g,b}_{mean,std}`, `hsv_{h,s,v}_{mean,std}`, `lab_{l,a,b}_{mean,std}`<br>**Tekstur (26):** `{contrast,dissimilarity,homogeneity,energy,correlation,ASM}_deg{0,45,90,135}`, `gray_mean`, `gray_std`<br>**Bentuk (5):** `area`, `perimeter`, `circularity`, `eccentricity`, `solidity` | Urutan kolom training tidak cocok dengan fitur saat inferensi |
| **Environment & Versi Library** | Samakan/catat versi `scikit-learn`, `numpy`, `scipy`, `joblib` antara Colab dan laptop backend | `model_bundle.joblib` gagal dibuka di mesin lain |

---

## 4. Jadwal Kerja 7 Hari (Estafet Bertahap)

```text
Hari 1–2 | Setup Bersama & Prioritas Awal Single-Bean
  ├── Semua Anggota    : Finalisasi kontrak, setup Google Drive bersama (`PCVK_CoffeeBean`),
  │                      clone repo di VSCode masing-masing, & checkout branch track.
  ├── Savero (Track 1) : Jalankan Colab 01 -> upload dataset ke Drive, hasilkan `split.csv`
  │                      + sampel uji + selesaikan `segment_single_bean()` ke `main`.
  └── Jia & Alpret     : Pahami placeholder notebook `02` & `03`, `AGENTS.md`, dan `ml/config.py`.

Hari 3–4 | Estafet #1 — Kerja Paralel di Atas Data Asli
  ├── Savero (Track 1) : Lanjut kerjakan & tuning `segment_multi_beans()` (Watershed) di
  │                      Colab 01 + mulai bangun `backend/` FastAPI.
  └── Jia (Track 2)    : Buka Colab 02 -> lengkapi cell `# TODO` 49 fitur, simpan fungsi
                         final ke `ml/cv/features.py`, & ekspor `features.csv` ke Drive.

Hari 5 | Estafet #2 — Training, Evaluasi & Export Model
  └── Alpret (Track 3) : Buka Colab 03 -> baca `features.csv` dari Drive, lengkapi cell
                         `# TODO` 4 model + Ablasi + MDI, ekspor `model_bundle.joblib` &
                         `benchmark_report.json` ke Drive.

Hari 6 | Integrasi Penuh & Sambung ke Website
  ├── Integrasi ML     : Savero merge `segment_multi_beans()`, Alpret lengkapi `ml/inference.py`
  │                      dan jalankan `pytest tests/test_contracts.py tests/test_ml_pipeline.py`.
  └── Integrasi Web    : Artefak dari Drive disalin ke `ml/artifacts/` untuk dipakai FastAPI + Svelte.

Hari 7 | Buffer Wajib & Finalisasi Presentasi
  └── Pengujian end-to-end (upload single & multi-bean di Web), simpan seluruh output visual di
      3 file `.ipynb` Colab (`01`, `02`, `03`), dan siapkan slide presentasi.
```

---

## 5. Cara Kerja Harian: Develop di VSCode → Run & Presentasi di Colab

1. **Dataset & Output Estafet di Google Drive (Tidak Perlu Simpan Raw Dataset di Lokal):**
   * Dataset mentah (`data/raw/`) cukup di-upload **satu kali** ke folder Google Drive bersama (`MyDrive/PCVK_CoffeeBean/data/raw/`).
   * Jia dan Alpret cukup me-mount Drive tersebut di Google Colab; di laptop lokal cukup menyinkronkan repo kode lewat Git dan mengetes kontrak dengan `pytest`.
2. **Alur Kerja Setiap Track:**
   * Buka repo `coffee-bean-cv` di **VSCode** (`AGENTS.md` di root membantu menjaga keselarasan kontrak di editor).
   * Buka notebook track masing-masing di `ml/notebooks/` dan lengkapi cell **`# TODO:`** sesuai tugas track.
   * Simpan fungsi final ke modul `.py` masing-masing (`ml/cv/segmentation.py`, `ml/cv/features.py`, `ml/inference.py`) lalu `git commit` & `git push` ke branch track (`feat/segmentation`, `feat/features`, atau `feat/training-eval`).
   * Buka notebook yang sama di **Google Colab (browser)**, jalankan cell setup untuk mount Drive & menarik branch GitHub terbaru, lalu jalankan seluruh cell hingga output visual & file Drive terbentuk.
   * Simpan notebook `.ipynb` beserta output grafik/visualnya kembali ke Git agar siap dipresentasikan ke dosen.
3. **Aturan Git & Artefak:**
   * `data/raw/*`, `data/processed/*`, `ml/artifacts/*.joblib`, dan `ml/artifacts/samples/*` sudah masuk `.gitignore`.
   * File JSON ringan (`ml/artifacts/benchmark_report.json`) dapat di-commit ke Git, sedangkan `model_bundle.joblib` dan foto sampel dibagikan melalui folder Drive `outputs/artifacts/` & `outputs/samples/` (lalu disalin ke `ml/artifacts/` di mesin backend).
   * Sebelum PR ke `main`, jalankan `pytest tests/test_contracts.py -v` untuk memastikan kontrak tetap konsisten.
