# Coffee Bean Quality Inspection (Classical CV & ML)

An end-to-end computer vision and classical machine learning platform for classifying Arabica coffee bean quality on the **USK-Coffee** dataset (`Defect`, `Peaberry`, `Premium`). Built strictly with conventional image processing and non-deep-learning classifiers, paired with an interactive inspection web dashboard.

---

## Overview

Rather than relying on end-to-end neural networks, this system separates **explicit visual feature engineering** from **interpretable classical classification**:

1. **Segmentation & ROI Normalization**
   * **Single-Bean Mode:** Aspect-preserving white-padded normalization (`500×500`), `BGR → CIE L*a*b*` color conversion, `K-means (K=2)` foreground clustering, and morphological filtering (closing, opening, largest-component selection, and dilation).
   * **Multi-Bean (Batch) Mode:** Multi-object separation via `Distance-Transform`, local peak markers, and `Watershed` segmentation to isolate touching beans into individual ROIs and bounding boxes.

2. **Handcrafted Feature Extraction (49 Features)**
   Computed strictly inside the binary foreground mask (`mask > 0`):
   * **Color (18 features):** Mean and standard deviation across `RGB`, `HSV`, and `CIE L*a*b*` channels.
   * **Texture (26 features):** Tight-cropped `GLCM` (`contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`, `ASM` across `0°`, `45°`, `90°`, `135°` at `d=1`) plus masked grayscale intensity mean and standard deviation.
   * **Shape (5 features):** Contour `area`, `perimeter`, `circularity`, `eccentricity`, and `solidity`.

3. **Classical ML Benchmark & Evaluation**
   * Side-by-side comparison of **SVM (RBF)**, **Random Forest**, **KNN**, and **LDA** trained with `StandardScaler` and `GridSearchCV` under two representations: **All 49 Features** vs. **PCA (95% variance)**.
   * Feature group **ablation study** (*Color Only*, *Texture Only*, *Shape Only*, *Combined*) and Random Forest **MDI Feature Importance**.

4. **Web Inspection Dashboard**
   * Interactive frontend built with **Vite + Svelte 5 + Tailwind CSS v4** and a **FastAPI + SQLite** backend surface.
   * Includes a 4-stage visual pipeline viewer (`Original → CIE L*a*b* → Segmentation Mask → Detection Overlay`), per-bean probability and 49-feature explorer, benchmark comparison charts, and inspection history.

---

## Tech Stack

* **Computer Vision & ML:** Python (`>= 3.10`), OpenCV, scikit-image, scikit-learn, NumPy, SciPy, Pandas, joblib
* **Backend:** FastAPI, Uvicorn, SQLite
* **Frontend:** Vite, Svelte 5, TypeScript, Tailwind CSS v4

---

## Project Structure

```text
coffee-bean-cv/
├── pyproject.toml          # Shared Python dependencies for CV/ML and backend
├── README.md
├── data/
│   ├── raw/                # USK-Coffee image classes: defect/, peaberry/, premium/
│   └── processed/          # Generated train/val/test split & extracted feature tables
├── ml/
│   ├── cv/                 # Image segmentation and 49-feature extraction modules
│   ├── scripts/            # Dataset preparation and batch feature extraction scripts
│   └── artifacts/          # Trained model bundle, benchmark report JSON, and demo samples
├── tests/                  # Automated unit and pipeline integration tests (pytest)
├── backend/                # FastAPI REST API, SQLite persistence, and image storage
│   ├── api/                # Router aggregation and domain-error handlers
│   ├── core/               # Settings, SQLite session, model availability probe
│   ├── modules/            # inspection | benchmark | system, each layered
│   └── storage/            # Generated PNG stage images per inspection (git-ignored)
└── frontend/               # Vite + Svelte 5 inspection & benchmark web application
```

---

## Getting Started

### 1. Python Environment

Create and activate a virtual environment from the repository root, then install the package with development dependencies:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

This project is developed on macOS and Linux; the commands below use POSIX shell.

### 2. Dataset Placement

Download the **USK-Coffee** dataset and place the three selected class folders inside `data/raw/` (ignored by Git):

```text
data/raw/
├── defect/
├── peaberry/
└── premium/
```

### 3. ML Pipeline (offline, once per dataset change)

```bash
# 1. Curate the dataset, split 70/15/15, and export demo samples
python -m ml.scripts.prepare_split

# 2. Segment every image and extract the 49 features -> data/processed/features.csv
python -m ml.scripts.build_features --workers 6

# 3. Train the four classifiers -> ml/artifacts/model_bundle.joblib + benchmark_report.json
python -m ml.train
```

`build_features` writes `features.csv` only when **every** image succeeds; a failing
row is listed in `features_failed.csv` and the command exits non-zero, so the table
can never silently lose rows. The output is deterministic: same images and same
`segmentation.py` / `features.py` always produce byte-identical values.

Refresh only the demo images shown by the web app (needs `split.csv`, not a rescan):

```bash
python -m ml.scripts.export_samples
```

### 4. Backend API

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive schema at `http://127.0.0.1:8000/docs`. The first boot creates
`backend/coffee.db` and the `storage/` folders automatically.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Whether a trained model is serving or the provisional path is active |
| `GET /api/samples` | Demo images under `ml/artifacts/samples/` |
| `POST /api/inspect` | Segment one bean and classify it; multipart `file` or `sample_id` |
| `GET /api/benchmark` | Contents of `ml/artifacts/benchmark_report.json` |
| `GET /api/history` | Stored inspections, newest first, optional `label` filter |
| `GET /api/history/{id}` | One inspection with every per-bean result |
| `DELETE /api/history/{id}` | Delete the row and its stored images |

Settings are read from the environment with a `COFFEE_` prefix, e.g.
`COFFEE_DB_PATH`, `COFFEE_STORAGE_DIR`, `COFFEE_SAMPLES_DIR`,
`COFFEE_BENCHMARK_REPORT_PATH`, `COFFEE_MAX_UPLOAD_BYTES`.

While Track 3 has not exported a model bundle the API still answers: `is_mock` is
`true`, `/api/health` reports `model_loaded: false`, and `/api/benchmark` returns a
placeholder report carrying a `note`. Every such response says so, so the UI shows
its mock banner instead of presenting provisional numbers as measurements.

### 5. Frontend Web App

```bash
cd frontend
npm install        # or: bun install
npm run dev        # http://localhost:5173, proxies /api, /storage, /samples to :8000
```

Useful frontend checks:

```bash
npm run check      # run svelte-check & TypeScript diagnostics
npm run build      # create production bundle in frontend/dist/
```

### 6. Checks

```bash
pytest -q                              # backend API, contracts, CV, feature table
python -m ruff check backend tests     # E/F/I at line-length 100
```

---

## References

* **USK-Coffee Dataset:** Three-class Arabica green bean subset (`Defect`, `Peaberry`, `Premium`).
* **Septiarini et al. (2024):** CIE `L*a*b*` `K-means (K=2)` + morphological dilation segmentation, multi-feature extraction, and PCA evaluation.
* **Dini, F. W., & Suhendar, A. (2025):** *Application of Support Vector Machine Algorithm and Image Processing in Coffee Bean Quality Classification*, *bit-Tech*, 8(2), 2532–2543.
* **Army, W. L., Fadlil, A., & Sunardi (2026):** *Random Forest Implementation for Indonesian Coffee Identification Based on Digital Image Feature Extraction*, *SinkrOn*, 10(4), 2405–2415.
