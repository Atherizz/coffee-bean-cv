"""Tests for the Track 3 artefacts: bundle contract, classifier, and train CLI guards.

The training itself is exercised end to end by `ml/train.py` on the real dataset; a
full GridSearchCV inside a unit test would take minutes. These tests cover the
failure modes that would otherwise reach production silently: a bundle with the
wrong schema, a bundle whose feature order drifted, and a features table that
violates the shared contract.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.config import CLASS_NAMES, FEATURE_NAMES, IMAGE_SIZE
from ml.inference import REQUIRED_BUNDLE_KEYS, CoffeeBeanClassifier, ModelBundleError
from ml.train import load_features


def _bean_image(size: int = 600) -> np.ndarray:
    image = np.full((size, size, 3), 245, dtype=np.uint8)
    cv2.ellipse(
        image,
        (size // 2, size // 2),
        (int(size * 0.13), int(size * 0.19)),
        12,
        0,
        360,
        (62, 92, 118),
        -1,
    )
    return image


def _training_rows(count: int = 90) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(count, len(FEATURE_NAMES)))
    y = np.repeat(np.arange(len(CLASS_NAMES)), count // len(CLASS_NAMES))
    return x, y


def _valid_bundle(path: Path) -> Path:
    """Fit a tiny real pipeline so the bundle has the exact production schema."""
    x, y = _training_rows()
    pipe = Pipeline(
        [("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=1.0, probability=True))]
    )
    pipe.fit(x, y)

    bundle = {
        "model": pipe.named_steps["clf"],
        "scaler": pipe.named_steps["scaler"],
        "pca": None,
        "feature_names": list(FEATURE_NAMES),
        "class_names": list(CLASS_NAMES),
        "model_name": "SVM (RBF) + All Features",
        "uses_pca": False,
        "is_mock": False,
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    joblib.dump(bundle, path)
    return path


def test_missing_bundle_raises_instead_of_silently_mocking(tmp_path: Path) -> None:
    with pytest.raises(ModelBundleError, match="tidak ditemukan"):
        CoffeeBeanClassifier(tmp_path / "absent.joblib")


def test_bundle_with_legacy_schema_is_rejected(tmp_path: Path) -> None:
    """The notebook's second export wrote `pipeline` instead of model/scaler/pca.
    Loading that would fail later inside predict(), so it must fail on open."""
    legacy = {
        "pipeline": None,
        "model_name": "SVM (RBF)",
        "variant": "All Features",
        "uses_pca": False,
        "class_names": list(CLASS_NAMES),
        "feature_names": list(FEATURE_NAMES),
    }
    path = tmp_path / "legacy.joblib"
    joblib.dump(legacy, path)

    with pytest.raises(ModelBundleError) as excinfo:
        CoffeeBeanClassifier(path)

    message = str(excinfo.value)
    assert "key hilang" in message
    for key in ("model", "scaler", "pca", "is_mock"):
        assert key in message


def test_bundle_with_reordered_features_is_rejected(tmp_path: Path) -> None:
    """A bundle trained on a different column order would receive wrong values
    while still returning a confident prediction."""
    path = _valid_bundle(tmp_path / "ok.joblib")
    bundle = joblib.load(path)
    bundle["feature_names"] = list(reversed(FEATURE_NAMES))
    joblib.dump(bundle, path)

    with pytest.raises(ModelBundleError, match="feature_names"):
        CoffeeBeanClassifier(path)


def test_bundle_with_wrong_class_order_is_rejected(tmp_path: Path) -> None:
    path = _valid_bundle(tmp_path / "ok.joblib")
    bundle = joblib.load(path)
    bundle["class_names"] = ["Premium", "Peaberry", "Defect"]
    joblib.dump(bundle, path)

    with pytest.raises(ModelBundleError, match="class_names"):
        CoffeeBeanClassifier(path)


def test_predict_returns_the_backend_contract(tmp_path: Path) -> None:
    classifier = CoffeeBeanClassifier(_valid_bundle(tmp_path / "ok.joblib"))

    output = classifier.predict(_bean_image(), mode="single")

    assert output["mode_used"] == "single"
    assert output["total_beans"] == 1
    assert output["is_mock"] is False
    assert set(output["counts"]) == set(CLASS_NAMES)

    bean = output["beans"][0]
    assert bean["predicted_class"] in CLASS_NAMES
    assert 0.0 <= bean["confidence"] <= 1.0
    assert pytest.approx(sum(bean["probabilities"].values()), abs=1e-4) == 1.0
    assert len(bean["bbox"]) == 4

    groups = bean["features"]
    assert (len(groups["color"]), len(groups["texture"]), len(groups["shape"])) == (18, 26, 5)

    for key in ("original_bgr", "lab_bgr", "mask_bgr", "overlay_bgr"):
        assert output["visuals"][key].shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
        assert output["visuals"][key].dtype == np.uint8


def test_predict_rejects_a_mode_the_model_never_saw(tmp_path: Path) -> None:
    """Batch ROI normalisation differs by ~15x on `area`, so it must not be served
    by a model trained on the single-bean path."""
    classifier = CoffeeBeanClassifier(_valid_bundle(tmp_path / "ok.joblib"))

    with pytest.raises(ValueError, match="single"):
        classifier.predict(_bean_image(), mode="batch")


def test_predict_rejects_an_image_without_a_bean(tmp_path: Path) -> None:
    classifier = CoffeeBeanClassifier(_valid_bundle(tmp_path / "ok.joblib"))

    with pytest.raises(ValueError, match="Tidak ada biji"):
        classifier.predict(np.full((500, 500, 3), 255, dtype=np.uint8), mode="single")


def test_pca_bundle_applies_the_projection(tmp_path: Path) -> None:
    """A PCA bundle must transform before predicting, otherwise the model sees 49
    dimensions where it expects the reduced ones."""
    x, y = _training_rows(120)
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=42)),
            ("clf", SVC(kernel="rbf", C=1.0, probability=True)),
        ]
    )
    pipe.fit(x, y)

    path = tmp_path / "pca.joblib"
    joblib.dump(
        {
            "model": pipe.named_steps["clf"],
            "scaler": pipe.named_steps["scaler"],
            "pca": pipe.named_steps["pca"],
            "feature_names": list(FEATURE_NAMES),
            "class_names": list(CLASS_NAMES),
            "model_name": "SVM (RBF) + PCA (95%)",
            "uses_pca": True,
            "is_mock": False,
            "created_at": "2026-01-01T00:00:00+00:00",
        },
        path,
    )

    classifier = CoffeeBeanClassifier(path)
    output = classifier.predict(_bean_image(), mode="single")

    assert output["beans"][0]["predicted_class"] in CLASS_NAMES
    assert classifier.bundle["pca"].n_components_ < len(FEATURE_NAMES)


def test_required_bundle_keys_match_the_contract_test() -> None:
    """The contract test in tests/test_contracts.py lists the same keys; if one
    side gains a key the other must follow."""
    assert set(REQUIRED_BUNDLE_KEYS) == {
        "model",
        "scaler",
        "pca",
        "feature_names",
        "class_names",
        "model_name",
        "uses_pca",
        "is_mock",
    }


def _write_features_csv(path: Path, *, drop: str | None = None, bad_class: bool = False) -> None:
    rows = [
        {
            "filepath": f"defect/{index}.jpg",
            "class_name": "Defect" if not bad_class else "Longberry",
            "split": "train",
            **{name: 0.5 for name in FEATURE_NAMES},
        }
        for index in range(3)
    ]
    frame = pd.DataFrame(rows)
    if drop is not None:
        frame = frame.drop(columns=[drop])
    frame.to_csv(path, index=False)


def test_load_features_accepts_a_valid_table(tmp_path: Path) -> None:
    path = tmp_path / "features.csv"
    _write_features_csv(path)

    frame = load_features(path)

    assert len(frame) == 3
    assert list(frame.columns[:3]) == ["filepath", "class_name", "split"]


def test_load_features_rejects_a_missing_feature_column(tmp_path: Path) -> None:
    path = tmp_path / "features.csv"
    _write_features_csv(path, drop="solidity")

    with pytest.raises(SystemExit, match="Kolom hilang"):
        load_features(path)


def test_load_features_rejects_an_unknown_class(tmp_path: Path) -> None:
    path = tmp_path / "features.csv"
    _write_features_csv(path, bad_class=True)

    with pytest.raises(SystemExit, match="Kelas tidak dikenal"):
        load_features(path)


def test_load_features_rejects_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="tidak ditemukan"):
        load_features(tmp_path / "absent.csv")


def test_benchmark_report_schema_matches_the_backend_model(tmp_path: Path) -> None:
    """Guards the export shape against the Pydantic model the API validates with."""
    from backend.modules.benchmark.domain.entities import BenchmarkReport

    report = {
        "is_mock": False,
        "dataset_summary": {
            "name": "USK-Coffee",
            "classes": list(CLASS_NAMES),
            "total_samples": 9,
            "per_class": {name: 3 for name in CLASS_NAMES},
            "split": {"train": 6, "val": 1, "test": 2},
        },
        "winner": {
            "name": "SVM (RBF) + All Features",
            "uses_pca": False,
            "test_accuracy": 0.9,
            "macro_f1": 0.9,
        },
        "models": [
            {
                "name": "SVM (RBF)",
                "variant": "All Features",
                "uses_pca": False,
                "n_features": len(FEATURE_NAMES),
                "cv_accuracy": 0.9,
                "val_accuracy": 0.9,
                "test_accuracy": 0.9,
                "macro_precision": 0.9,
                "macro_recall": 0.9,
                "macro_f1": 0.9,
                "roc_auc": 0.9,
                "best_params": {"C": 10, "gamma": "scale", "max_depth": None},
                "confusion_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                "per_class": {
                    name: {"precision": 0.9, "recall": 0.9, "f1": 0.9, "support": 2}
                    for name in CLASS_NAMES
                },
            }
        ],
        "ablation": [
            {"group": "All Combined", "n_features": 49, "best_model": "SVM (RBF)",
             "test_accuracy": 0.9, "macro_f1": 0.9}
        ],
        "mdi_feature_importance": [
            {"feature": FEATURE_NAMES[0], "group": "Color", "importance": 0.1}
        ],
    }
    path = tmp_path / "benchmark_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    validated = BenchmarkReport.model_validate(json.loads(path.read_text()))

    assert validated.is_mock is False
    assert validated.winner.name in {
        f"{model.name} + {model.variant}" for model in validated.models
    }
