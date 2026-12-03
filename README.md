# Coffee Bean Quality CV & Web Platform

Project Akhir Pengolahan Citra dan Visi Komputer (PCVK) — Semester 5.
Implementasi pipeline **Computer Vision & Machine Learning klasik (non-deep-learning)** untuk klasifikasi mutu biji kopi **USK-Coffee** (`Defect`, `Peaberry`, `Premium`), dilengkapi mode inspeksi **Single-Bean** & **Multi-Bean (Watershed)** serta aplikasi web **FastAPI + Vite/Svelte**.

---

## Struktur Repository

```text
coffee-bean-cv/
├── pyproject.toml        # Daftar dependency Python bersama
├── .gitignore
├── README.md
├── data/
│   ├── raw/              # Letakkan dataset USK-Coffee: defect/, peaberry/, premium/ (di-ignore Git)
│   └── processed/        # Output split.csv & features.csv (di-ignore Git)
├── ml/
│   ├── __init__.py
│   ├── cv/               # Track 1 (segmentasi) & Track 2 (ekstraksi fitur)
│   ├── scripts/          # Skrip prepare_split & build_features
│   └── artifacts/        # Output model_bundle.joblib, benchmark_report.json, & samples/
├── tests/                # Unit test & smoke test pipeline CV+ML
├── backend/              # API FastAPI + SQLite + storage visual (area Web)
└── frontend/             # UI Vite + Svelte + Tailwind CSS (area Web)
```

---

## Setup Awal (Untuk Setiap Anggota Tim)

### 1. Buat Virtual Environment & Install Dependency Python
Pastikan semua anggota memakai versi Python (disarankan `3.11`) dan versi library yang sama:

```powershell
# Di root folder coffee-bean-cv/
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install package proyek beserta dev dependencies (pytest, dll.)
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

> **Tips sinkronisasi tim:** Setelah setup pertama berhasil, jalankan `pip freeze > requirements.txt` di `main` agar seluruh anggota cukup menjalankan `pip install -r requirements.txt` dengan versi `scikit-learn`, `scikit-image`, `opencv-python`, dan `joblib` yang identik.

### 2. Siapkan Dataset Mentah (`data/raw/`)
Folder `data/raw/` sengaja di-ignore Git agar repo tetap ringan. Unduh dataset **USK-Coffee** dari Google Drive tim dan letakkan persis dengan struktur:

```text
data/raw/
├── defect/
├── peaberry/
└── premium/
```

---

## Pembagian Track Pipeline CV & ML (3 Anggota)

Aplikasi Web (`backend/` + `frontend/`) dikelola terpisah oleh **Savero**, sedangkan pipeline CV & ML dibagi menjadi 3 track:

1. **Track 1 — Data Prep & Segmentasi Citra (`feat/segmentation`)**
   * Membuat kurasi & stratified split (`split.csv`) dan sampel uji.
   * Mengimplementasikan segmentasi **Single-Bean** (`CIE L*a*b* + K-means K=2 + morfologi`) serta **Multi-Bean** (`Distance-Transform + Watershed`).
2. **Track 2 — Ekstraksi Fitur & Analisis Fitur (`feat/features`)**
   * Mengimplementasikan ekstraksi ciri warna (`RGB/HSV/L*a*b*`), tekstur (`GLCM 4 sudut + grayscale`), dan bentuk (`area, perimeter, circularity, eccentricity, solidity`) pada area mask.
   * Membangun pembangkit tabel fitur massal (`features.csv`) serta validasi `StandardScaler` & analisis `PCA`.
3. **Track 3 — Training Model, Evaluasi & Inference Wrapper (`feat/training-eval`)**
   * Melatih & membandingkan 4 algoritma klasik (`SVM RBF`, `Random Forest`, `KNN`, `LDA`) pada skenario *All Features* vs *PCA*, **Uji Ablasi**, dan **MDI Feature Importance**.
   * Mengekspor model pemenang (`model_bundle.joblib`), laporan (`benchmark_report.json`), wrapper `predict()` untuk API backend, dan skrip tes di `tests/`.

---

## Aturan Kerja Bersama

1. **Kunci Kontrak Awal (`ml/config.py` di `main`):** Sebelum masing-masing branch mulai menulis implementasi, sepakati dulu konstanta bersama (`CLASS_NAMES`, `IMAGE_SIZE`, `RANDOM_STATE`, daftar `FEATURE_NAMES`, dan format return dictionary antarfungsi). Jangan ubah `ml/config.py` sepihak tanpa konfirmasi tim.
2. **Alur Estafet Ringan:** Track 1 memprioritaskan `split.csv` + segmentasi **Single-Bean** terlebih dahulu agar Track 2 segera dapat mengekstrak `features.csv` sambil Track 1 melanjutkan **Multi-Bean Watershed**.
3. **Bekerja di Branch Masing-Masing:** Hindari mengedit file di luar area track masing-masing untuk mencegah *merge conflict*.
4. **Jangan Commit Data Besar:** Pastikan foto di `data/raw/` dan file besar di `data/processed/` / `*.joblib` tidak masuk commit Git.

---

## Menjalankan Frontend (Opsional / Pengembangan Web)

```powershell
cd frontend
npm install   # atau: bun install
npm run dev   # atau: bun run dev
```
