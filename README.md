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
└── frontend/               # Vite + Svelte 5 inspection & benchmark web application
```

---

## Getting Started

### 1. Python Environment

Create and activate a virtual environment from the repository root, then install the package with development dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 2. Dataset Placement

Download the **USK-Coffee** dataset and place the three selected class folders inside `data/raw/` (ignored by Git):

```text
data/raw/
├── defect/
├── peaberry/
└── premium/
```

### 3. Frontend Web App

```powershell
cd frontend
npm install        # or: bun install
npm run dev        # start Vite dev server (http://localhost:5173)
```

Useful frontend checks:

```powershell
npm run check      # run svelte-check & TypeScript diagnostics
npm run build      # create production bundle in frontend/dist/
```

---

## References

* **USK-Coffee Dataset:** Three-class Arabica green bean subset (`Defect`, `Peaberry`, `Premium`).
* **Septiarini et al. (2024):** CIE `L*a*b*` `K-means (K=2)` + morphological dilation segmentation, multi-feature extraction, and PCA evaluation.
* **Dini, F. W., & Suhendar, A. (2025):** *Application of Support Vector Machine Algorithm and Image Processing in Coffee Bean Quality Classification*, *bit-Tech*, 8(2), 2532–2543.
* **Army, W. L., Fadlil, A., & Sunardi (2026):** *Random Forest Implementation for Indonesian Coffee Identification Based on Digital Image Feature Extraction*, *SinkrOn*, 10(4), 2405–2415.
