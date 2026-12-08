# Repository Guidelines for AI Coding Agents (`coffee-bean-cv`)

This document defines the shared engineering contracts, file ownership boundaries, and verification rules for contributors and AI coding assistants working in this repository.

## 1. Project Mission & Core Constraints

* **Topic:** Arabica green coffee bean quality classification on **USK-Coffee** (`Defect`, `Peaberry`, `Premium`).
* **Classical CV & ML Only:** Deep learning is not allowed in this course project.
  * **Use:** OpenCV (`cv2`), `scikit-image`, `scikit-learn`, `numpy`, `scipy`, `pandas`, `joblib`, `matplotlib`.
  * **Do NOT use:** `torch`, `torchvision`, `tensorflow`, `keras`, `ultralytics`/YOLO, CNNs, Vision Transformers, or pretrained deep feature extractors. (Use `SVC`, `RandomForestClassifier`, `KNeighborsClassifier`, and `LinearDiscriminantAnalysis`.)
* **Reference Papers:**
  1. **Septiarini et al. (2024):** `500x500` ROI normalization, `CIE L*a*b*` + `K-means (K=2)` + morphological dilation, multi-domain features, and `PCA`.
  2. **Army, Fadlil, & Sunardi (2026):** 4-angle `GLCM` (`0°, 45°, 90°, 135°`), RGB channel statistics, `Random Forest` + 5-fold `GridSearchCV`, and **MDI Feature Importance**.
  3. **Dini & Suhendar (2025):** Shape descriptors (`area`, `perimeter`, `circularity`), grayscale intensity statistics (`gray_mean`, `gray_std`), `StandardScaler`, `SVM (RBF)`, and multi-bean separation motivation.

---

## 2. Shared Read-Only Contracts

Keep schemas, class ordering, feature names, and frontend types unchanged unless agreed by the team:

* **[`ml/config.py`](ml/config.py) — Read-Only in feature branches:**
  * `CLASS_NAMES = ["Defect", "Peaberry", "Premium"]`
  * `IMAGE_SIZE = 500`
  * `RANDOM_STATE = 42`
  * `FEATURE_NAMES` (exact 49 features in exact order: 18 color + 26 texture + 5 shape)
* **[`frontend/src/lib/types.ts`](frontend/src/lib/types.ts) & [`frontend/`](frontend/) — Do not edit in ML tracks:**
  * Defines `BenchmarkReport`, `InspectionResult`, and `BeanResult` consumed by the web UI.
* **[`tests/test_contracts.py`](tests/test_contracts.py) — Shared contract checks:**
  * Keep existing contract assertions intact.

---

## 3. Track Ownership & File Boundaries

Work only in your assigned branch, notebook, and Python modules:

| Contributor | Git Branch | Owned Files (Read/Write) | Read-Only / Import Only |
|---|---|---|---|
| **Savero (Track 1)** | `feat/segmentation` (+ `main` integration, `backend/`, `frontend/`) | `ml/notebooks/01_savero_data_and_segmentation.ipynb`, `ml/scripts/prepare_split.py`, `ml/cv/segmentation.py`, `backend/`, `tests/test_contracts.py` | `ml/config.py`, `frontend/` |
| **Jia (Track 2)** | `feat/features` | `ml/notebooks/02_jia_features_and_pca.ipynb`, `ml/cv/features.py`, `ml/scripts/build_features.py`, *(optional)* `tests/test_features.py` | `ml/config.py`, `ml/cv/segmentation.py`, `tests/test_contracts.py` |
| **Alpret (Track 3)** | `feat/training-eval` | `ml/notebooks/03_alpret_train_eval_export.ipynb`, `ml/train.py`, `ml/inference.py`, `tests/test_ml_pipeline.py` | `ml/config.py`, `ml/cv/segmentation.py`, `ml/cv/features.py`, `tests/test_contracts.py` |

---

## 4. Hybrid VSCode + Google Colab Workflow

1. **Datasets & Handoff Files Live on Shared Google Drive:**
   * Raw images (`data/raw/{defect,peaberry,premium}/`), `outputs/split.csv`, `outputs/features.csv`, `outputs/samples/`, and `outputs/artifacts/` are stored in the team Google Drive folder (`MyDrive/PCVK_CoffeeBean/`).
   * Do not commit raw images, `split.csv`, `features.csv`, or `.joblib` binaries to Git.
2. **Develop in VSCode, Execute & Present in Google Colab:**
   * Implement your track inside the `# TODO:` placeholder cells of your assigned notebook (`ml/notebooks/01_...`, `02_...`, or `03_...`), then run it on Google Colab to produce outputs, visualizations, and Drive handoff files.
   * Keep the shared `.py` module (`ml/cv/segmentation.py`, `ml/cv/features.py`, `ml/inference.py`) aligned with the final notebook logic so the backend and downstream tracks use the exact same implementation.

---

## 5. Key Implementation Requirements per Track

### Track 1 — Segmentation (`ml/cv/segmentation.py`)
* `resize_with_white_pad`: preserve aspect ratio with white `(255, 255, 255)` padding to `(500, 500, 3)` `uint8`.
* `segment_single_bean`: `BGR -> CIE L*a*b*`, `K-means (K=2)` ensuring the bean cluster (not background) is selected, morphological Closing + Opening + largest component + light Dilation. Output `mask` must be `uint8` with values `{0, 255}`.
* `segment_multi_beans`: separate touching beans via `Distance Transform` + local peaks + `Watershed`.

### Track 2 — 49 Feature Extraction (`ml/cv/features.py`)
* `extract_features(roi_bgr, mask)` must return a `dict[str, float]` with the exact 49 finite values matching `ml.config.FEATURE_NAMES`:
  * **18 Color (`rgb_*`, `hsv_*`, `lab_*` mean & std):** computed strictly on `mask > 0` (exclude background).
  * **26 Texture (`24 GLCM + gray_mean + gray_std`):** grayscale tight-cropped to the mask bounding box for GLCM (`distances=[1]`, `angles=[0, pi/4, pi/2, 3*pi/4]`, 6 properties), plus `gray_mean` and `gray_std` on `mask > 0`.
  * **5 Shape (`area`, `perimeter`, `circularity`, `eccentricity`, `solidity`):** computed from the largest external contour of `mask`, guarding against zero division.

### Track 3 — Training, Evaluation & Export (`03_...ipynb` & `ml/inference.py`)
* **Prevent Data Leakage:** keep `StandardScaler` and `PCA(n_components=0.95, random_state=42)` inside `sklearn.pipeline.Pipeline`, fit strictly on `train` (and inside CV folds).
* **Benchmark & Selection:** evaluate all 4 algorithms (`SVM (RBF)`, `Random Forest`, `KNN`, `LDA`) × 2 variants (`All Features`, `PCA`) = 8 entries; pick the winner using `val` performance and report all metrics on `test`.
* **Backend Export:** save `model_bundle.joblib` (standard scikit-learn objects + Python primitives only) and `benchmark_report.json` matching `BenchmarkReport` in `frontend/src/lib/types.ts` (`"is_mock": false`, `winner.name` formatted as `f"{best['name']} + {best['variant']}"`, plus 4 `ablation` rows and 49 `mdi_feature_importance` entries).

---

## 6. Verification

Before opening a PR, run:

```bash
pytest tests/test_contracts.py -v
```

For Track 3 end-to-end checks, also run:

```bash
pytest tests/test_ml_pipeline.py -v
```
