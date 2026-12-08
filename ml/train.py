"""Train, benchmark, and export the four classical classifiers from `features.csv`.

Mirrors `ml/notebooks/03_alpret_train_eval_export.ipynb` so the artefacts can be
rebuilt without Colab. Writes four files into the artefacts folder:

    model_bundle.joblib      model + scaler + optional pca + metadata
    benchmark_report.json    8 candidates, ablation, MDI, dataset summary
    model_contract.json      SHA-256 of the bundle plus library versions
    golden_sample.json       five test rows and the probabilities they must yield

The winner is chosen on the validation split. The test split is reported once and
never used for selection, so the reported score stays an honest estimate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    COLOR_FEATURE_NAMES,
    DATA_PROCESSED_DIR,
    FEATURE_NAMES,
    RANDOM_STATE,
    SHAPE_FEATURE_NAMES,
    TEXTURE_FEATURE_NAMES,
)

META_COLUMNS: list[str] = ["filepath", "class_name", "split"]
GOLDEN_ROWS = 5


def _model_specs() -> dict[str, tuple[object, dict | list]]:
    """Four algorithms with the search grids from the reference papers."""
    return {
        "SVM (RBF)": (
            SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
            {"clf__C": [0.1, 1.0, 10.0, 50.0], "clf__gamma": ["scale", 0.01, 0.05, 0.1]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "clf__n_estimators": [100, 200, 300],
                "clf__max_depth": [None, 10, 20],
                "clf__min_samples_split": [2, 5],
            },
        ),
        "KNN": (
            KNeighborsClassifier(),
            {
                "clf__n_neighbors": [3, 5, 7, 9, 11],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "manhattan"],
            },
        ),
        "LDA": (
            LinearDiscriminantAnalysis(),
            [
                {"clf__solver": ["svd"]},
                {"clf__solver": ["lsqr"], "clf__shrinkage": [None, "auto"]},
            ],
        ),
    }


VARIANTS: tuple[tuple[str, bool], ...] = (("All Features", False), ("PCA (95%)", True))

ABLATION_GROUPS: tuple[tuple[str, list[str]], ...] = (
    ("Color Only", COLOR_FEATURE_NAMES),
    ("Texture Only", TEXTURE_FEATURE_NAMES),
    ("Shape Only", SHAPE_FEATURE_NAMES),
    ("All Combined", FEATURE_NAMES),
)


def load_features(path: Path) -> pd.DataFrame:
    """Read `features.csv` and reject anything that breaks the shared contract."""
    if not path.is_file():
        raise SystemExit(f"features.csv tidak ditemukan: {path}")

    frame = pd.read_csv(path)
    expected = META_COLUMNS + list(FEATURE_NAMES)
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise SystemExit(f"Kolom hilang di features.csv: {missing}")

    unknown = set(frame["class_name"].unique()) - set(CLASS_NAMES)
    if unknown:
        raise SystemExit(f"Kelas tidak dikenal di features.csv: {sorted(unknown)}")

    if frame[list(FEATURE_NAMES)].isna().any().any():
        raise SystemExit("features.csv mengandung NaN pada kolom fitur")

    values = frame[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise SystemExit("features.csv mengandung nilai Inf pada kolom fitur")

    return frame


def _split_xy(frame: pd.DataFrame, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    subset = frame[frame["split"] == split_name]
    label_to_index = {name: index for index, name in enumerate(CLASS_NAMES)}
    x = subset[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y = subset["class_name"].map(label_to_index).to_numpy(dtype=np.int64)
    return x, y


def _clean_params(params: dict) -> dict:
    """Strip the pipeline step prefix and convert NumPy scalars to Python ones."""
    cleaned: dict[str, object] = {}
    for key, value in params.items():
        name = key.replace("clf__", "")
        if isinstance(value, np.integer):
            cleaned[name] = int(value)
        elif isinstance(value, np.floating):
            cleaned[name] = float(value)
        elif isinstance(value, np.bool_):
            cleaned[name] = bool(value)
        else:
            cleaned[name] = value
    return cleaned


def train_candidates(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    cv: StratifiedKFold,
) -> tuple[list[dict], dict[str, Pipeline], list[tuple]]:
    """Fit all eight candidates, evaluate them, and rank them on validation."""
    models: list[dict] = []
    fitted: dict[str, Pipeline] = {}
    ranking: list[tuple] = []

    for model_name, (estimator, param_grid) in _model_specs().items():
        for variant_name, use_pca in VARIANTS:
            full_name = f"{model_name} + {variant_name}"
            steps: list[tuple[str, object]] = [("scaler", StandardScaler())]
            if use_pca:
                steps.append(("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)))
            steps.append(("clf", estimator))

            grid = GridSearchCV(
                estimator=Pipeline(steps),
                param_grid=param_grid,
                scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
                refit="f1_macro",
                cv=cv,
                n_jobs=-1,
            )
            grid.fit(x_train, y_train)

            best_pipe = grid.best_estimator_
            fitted[full_name] = best_pipe
            cv_accuracy = float(grid.cv_results_["mean_test_accuracy"][grid.best_index_])

            val_pred = best_pipe.predict(x_val)
            val_accuracy = float(accuracy_score(y_val, val_pred))
            _, _, val_macro_f1, _ = precision_recall_fscore_support(
                y_val, val_pred, average="macro", zero_division=0
            )

            test_pred = best_pipe.predict(x_test)
            test_proba = best_pipe.predict_proba(x_test)
            test_accuracy = float(accuracy_score(y_test, test_pred))
            macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
                y_test, test_pred, average="macro", zero_division=0
            )
            roc_auc = float(
                roc_auc_score(y_test, test_proba, multi_class="ovr", average="macro")
            )
            matrix = confusion_matrix(
                y_test, test_pred, labels=list(range(len(CLASS_NAMES)))
            )

            per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
                y_test,
                test_pred,
                labels=list(range(len(CLASS_NAMES))),
                zero_division=0,
            )
            per_class = {
                name: {
                    "precision": round(float(per_p[index]), 4),
                    "recall": round(float(per_r[index]), 4),
                    "f1": round(float(per_f1[index]), 4),
                    "support": int(per_support[index]),
                }
                for index, name in enumerate(CLASS_NAMES)
            }

            n_features = (
                int(best_pipe.named_steps["pca"].n_components_)
                if use_pca
                else len(FEATURE_NAMES)
            )

            record = {
                "name": model_name,
                "variant": variant_name,
                "uses_pca": use_pca,
                "n_features": n_features,
                "cv_accuracy": round(cv_accuracy, 4),
                "val_accuracy": round(val_accuracy, 4),
                "test_accuracy": round(test_accuracy, 4),
                "macro_precision": round(float(macro_p), 4),
                "macro_recall": round(float(macro_r), 4),
                "macro_f1": round(float(macro_f1), 4),
                "roc_auc": round(roc_auc, 4),
                "best_params": _clean_params(grid.best_params_),
                "confusion_matrix": matrix.tolist(),
                "per_class": per_class,
            }
            models.append(record)
            ranking.append((float(val_macro_f1), val_accuracy, full_name, record))

            print(
                f"[done] {full_name:<30} feats={n_features:2d} "
                f"cv={cv_accuracy:.4f} val={val_accuracy:.4f} test={test_accuracy:.4f}"
            )

    return models, fitted, ranking


def run_ablation(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    cv: StratifiedKFold,
    ranking: list[tuple],
) -> list[dict]:
    """Re-train per feature group and report the best model of each group."""
    rows: list[dict] = []

    for group_label, columns in ABLATION_GROUPS:
        if group_label == "All Combined":
            all_feature = [item for item in ranking if not item[3]["uses_pca"]]
            best = max(all_feature, key=lambda item: (item[0], item[1]))[3]
            rows.append(
                {
                    "group": group_label,
                    "n_features": len(columns),
                    "best_model": best["name"],
                    "test_accuracy": best["test_accuracy"],
                    "macro_f1": best["macro_f1"],
                }
            )
            continue

        indices = [FEATURE_NAMES.index(column) for column in columns]
        best_score = (-1.0, -1.0)
        best_row: dict | None = None

        for model_name, (estimator, param_grid) in _model_specs().items():
            grid = GridSearchCV(
                estimator=Pipeline([("scaler", StandardScaler()), ("clf", estimator)]),
                param_grid=param_grid,
                scoring="f1_macro",
                cv=cv,
                n_jobs=-1,
            )
            grid.fit(x_train[:, indices], y_train)
            pipe = grid.best_estimator_

            val_pred = pipe.predict(x_val[:, indices])
            val_accuracy = float(accuracy_score(y_val, val_pred))
            _, _, val_macro_f1, _ = precision_recall_fscore_support(
                y_val, val_pred, average="macro", zero_division=0
            )

            if (float(val_macro_f1), val_accuracy) > best_score:
                best_score = (float(val_macro_f1), val_accuracy)
                test_pred = pipe.predict(x_test[:, indices])
                test_accuracy = float(accuracy_score(y_test, test_pred))
                _, _, test_f1, _ = precision_recall_fscore_support(
                    y_test, test_pred, average="macro", zero_division=0
                )
                best_row = {
                    "group": group_label,
                    "n_features": len(columns),
                    "best_model": model_name,
                    "test_accuracy": round(test_accuracy, 4),
                    "macro_f1": round(float(test_f1), 4),
                }

        if best_row is not None:
            rows.append(best_row)

    return rows


def mdi_importance(fitted: dict[str, Pipeline]) -> list[dict]:
    """Mean Decrease in Impurity from the Random Forest trained on all features."""
    forest = fitted["Random Forest + All Features"].named_steps["clf"]
    importances = forest.feature_importances_

    entries = [
        {
            "feature": name,
            "group": (
                "Color"
                if name in COLOR_FEATURE_NAMES
                else "Texture"
                if name in TEXTURE_FEATURE_NAMES
                else "Shape"
            ),
            "importance": round(float(value), 6),
        }
        for name, value in zip(FEATURE_NAMES, importances, strict=True)
    ]
    entries.sort(key=lambda item: item["importance"], reverse=True)
    return entries


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export(
    winner_name: str,
    winner_pipe: Pipeline,
    winner_record: dict,
    frame: pd.DataFrame,
    models: list[dict],
    ablation: list[dict],
    mdi: list[dict],
    x_test: np.ndarray,
    test_filepaths: list[str],
    test_labels: list[str],
    output_dir: Path,
) -> dict[str, Path]:
    """Write the four artefacts the backend and the parity tests read."""
    output_dir.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(timezone.utc).isoformat()

    bundle_path = output_dir / "model_bundle.joblib"
    report_path = output_dir / "benchmark_report.json"
    contract_path = output_dir / "model_contract.json"
    golden_path = output_dir / "golden_sample.json"

    bundle = {
        "model": winner_pipe.named_steps["clf"],
        "scaler": winner_pipe.named_steps["scaler"],
        "pca": winner_pipe.named_steps.get("pca"),
        "feature_names": list(FEATURE_NAMES),
        "class_names": list(CLASS_NAMES),
        "model_name": winner_name,
        "uses_pca": bool(winner_record["uses_pca"]),
        "is_mock": False,
        "created_at": created_at,
    }
    joblib.dump(bundle, bundle_path, compress=3)

    report = {
        "is_mock": False,
        "dataset_summary": {
            "name": "USK-Coffee",
            "classes": list(CLASS_NAMES),
            "total_samples": int(len(frame)),
            "per_class": {
                name: int((frame["class_name"] == name).sum()) for name in CLASS_NAMES
            },
            "split": {
                split: int((frame["split"] == split).sum())
                for split in ("train", "val", "test")
            },
        },
        "winner": {
            "name": winner_name,
            "uses_pca": bool(winner_record["uses_pca"]),
            "test_accuracy": winner_record["test_accuracy"],
            "macro_f1": winner_record["macro_f1"],
        },
        "models": models,
        "ablation": ablation,
        "mdi_feature_importance": mdi,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    contract = {
        "created_at": created_at,
        "model_name": winner_name,
        "checksum_sha256": _sha256(bundle_path),
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__,
        },
    }
    contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")

    golden_x = x_test[:GOLDEN_ROWS]
    transformed = bundle["scaler"].transform(golden_x)
    if bundle["uses_pca"] and bundle["pca"] is not None:
        transformed = bundle["pca"].transform(transformed)

    golden = {
        "class_names": list(CLASS_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "filepaths": test_filepaths[:GOLDEN_ROWS],
        "true_labels": test_labels[:GOLDEN_ROWS],
        "features_matrix": golden_x.tolist(),
        "expected_probabilities": bundle["model"].predict_proba(transformed).tolist(),
    }
    golden_path.write_text(json.dumps(golden, indent=2), encoding="utf-8")

    return {
        "bundle": bundle_path,
        "report": report_path,
        "contract": contract_path,
        "golden": golden_path,
    }


def main() -> None:
    """Train SVM, Random Forest, KNN, and LDA on `features.csv`, then export."""
    parser = argparse.ArgumentParser(description="Train and export the classifier bundle.")
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=DATA_PROCESSED_DIR / "features.csv",
        help="Input feature table produced by build_features.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ARTIFACTS_DIR,
        help="Folder for model_bundle.joblib, benchmark_report.json, and the parity files.",
    )
    parser.add_argument(
        "--folds", type=int, default=5, help="StratifiedKFold splits for GridSearchCV."
    )
    args = parser.parse_args()

    frame = load_features(args.features_csv)
    x_train, y_train = _split_xy(frame, "train")
    x_val, y_val = _split_xy(frame, "val")
    x_test, y_test = _split_xy(frame, "test")

    print(
        f"features.csv: {len(frame)} baris | "
        f"train={x_train.shape} val={x_val.shape} test={x_test.shape}"
    )

    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=RANDOM_STATE)
    models, fitted, ranking = train_candidates(
        x_train, y_train, x_val, y_val, x_test, y_test, cv
    )

    ranking.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_val_f1, best_val_acc, winner_name, winner_record = ranking[0]
    winner_pipe = fitted[winner_name]

    print(
        f"\nwinner (val macro-F1): {winner_name} | "
        f"val_f1={best_val_f1:.4f} val_acc={best_val_acc:.4f} | "
        f"test_acc={winner_record['test_accuracy']:.4f}"
    )

    ablation = run_ablation(
        x_train, y_train, x_val, y_val, x_test, y_test, cv, ranking
    )
    mdi = mdi_importance(fitted)

    test_rows = frame[frame["split"] == "test"].reset_index(drop=True)
    paths = export(
        winner_name=winner_name,
        winner_pipe=winner_pipe,
        winner_record=winner_record,
        frame=frame,
        models=models,
        ablation=ablation,
        mdi=mdi,
        x_test=x_test,
        test_filepaths=test_rows["filepath"].tolist(),
        test_labels=test_rows["class_name"].tolist(),
        output_dir=args.output_dir,
    )

    for label, path in paths.items():
        size_kb = path.stat().st_size / 1024
        print(f"  {label:<9} {path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
