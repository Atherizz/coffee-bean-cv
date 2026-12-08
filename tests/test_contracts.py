"""Automated contract verification tests across config, notebooks, CV modules, and exported artifacts.

These tests enforce shared data schemas and invariants regardless of which tools or notebooks
contributors use. Tests for not-yet-implemented modules skip cleanly until the corresponding
module stops raising `NotImplementedError`, and fail loudly if an implementation breaks contract.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ml.config import (
    ARTIFACTS_DIR,
    BENCHMARK_REPORT_PATH,
    CLASS_NAMES,
    COLOR_FEATURE_NAMES,
    FEATURE_NAMES,
    IMAGE_SIZE,
    MODEL_BUNDLE_PATH,
    PROJECT_ROOT,
    RANDOM_STATE,
    SHAPE_FEATURE_NAMES,
    TEXTURE_FEATURE_NAMES,
)

NOTEBOOKS_DIR = PROJECT_ROOT / "ml" / "notebooks"
MODEL_CONTRACT_PATH = ARTIFACTS_DIR / "model_contract.json"
GOLDEN_SAMPLE_PATH = ARTIFACTS_DIR / "golden_sample.json"


def _make_synthetic_single_bean_bgr(
    bg_bgr: tuple[int, int, int] = (245, 245, 245),
    bean_bgr: tuple[int, int, int] = (62, 92, 118),
):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    img = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), bg_bgr, dtype=np.uint8)
    mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)

    cv2.ellipse(img, (250, 250), (85, 120), 15, 0, 360, bean_bgr, -1)
    cv2.ellipse(mask, (250, 250), (85, 120), 15, 0, 360, 255, -1)

    # Add deterministic surface texture variation inside the bean only
    rng = np.random.default_rng(RANDOM_STATE)
    noise = rng.integers(-18, 19, size=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.int16)
    bean_pixels = mask > 0
    textured = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img[bean_pixels] = textured[bean_pixels]
    return img, mask


def test_config_schema_contract() -> None:
    """Verify core schema constants remain locked to the shared project contract."""
    assert CLASS_NAMES == ["Defect", "Peaberry", "Premium"]
    assert IMAGE_SIZE == 500
    assert RANDOM_STATE == 42
    assert len(COLOR_FEATURE_NAMES) == 18
    assert len(TEXTURE_FEATURE_NAMES) == 26
    assert len(SHAPE_FEATURE_NAMES) == 5
    assert len(FEATURE_NAMES) == 49
    assert len(set(FEATURE_NAMES)) == 49


def test_guided_notebooks_exist_and_are_valid_json() -> None:
    """Verify the three guided Colab notebooks exist and parse as valid nbformat JSON."""
    expected_notebooks = [
        "01_savero_data_and_segmentation.ipynb",
        "02_jia_features_and_pca.ipynb",
        "03_alpret_train_eval_export.ipynb",
    ]
    for filename in expected_notebooks:
        nb_path = NOTEBOOKS_DIR / filename
        assert nb_path.is_file(), f"Missing guided notebook: {nb_path}"
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data.get("nbformat") == 4
        assert isinstance(data.get("cells"), list) and len(data["cells"]) >= 5


def test_segmentation_contract_when_implemented() -> None:
    """Validate single-bean and multi-bean segmentation outputs once Track 1 is implemented."""
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    from ml.cv.segmentation import resize_with_white_pad, segment_multi_beans, segment_single_bean

    rect = np.full((300, 500, 3), (245, 245, 245), dtype=np.uint8)
    try:
        padded = resize_with_white_pad(rect, size=IMAGE_SIZE)
    except NotImplementedError:
        pytest.skip("Track 1 segmentation not implemented yet.")

    assert padded.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert padded.dtype == np.uint8
    # White letterbox padding on top/bottom rows
    assert np.all(padded[0, 0] == 255)

    single_img, _ = _make_synthetic_single_bean_bgr()
    res = segment_single_bean(single_img, size=IMAGE_SIZE)
    for key in ("roi_bgr", "mask", "lab_vis_bgr", "mask_overlay_bgr", "bbox", "contour"):
        assert key in res, f"Missing key '{key}' in segment_single_bean output"

    assert res["roi_bgr"].shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert res["roi_bgr"].dtype == np.uint8
    assert res["mask"].shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert res["mask"].dtype == np.uint8
    assert set(np.unique(res["mask"]).tolist()).issubset({0, 255})
    assert int((res["mask"] == 255).sum()) > 500
    assert len(res["bbox"]) == 4

    # Two separated synthetic beans on white canvas
    batch_img = np.full((600, 800, 3), (245, 245, 245), dtype=np.uint8)
    cv2.ellipse(batch_img, (220, 300), (65, 95), 10, 0, 360, (60, 85, 115), -1)
    cv2.ellipse(batch_img, (560, 300), (65, 95), -20, 0, 360, (70, 95, 125), -1)
    multi_res = segment_multi_beans(batch_img, bean_size=IMAGE_SIZE)
    for key in ("beans", "work_bgr", "scale_to_work", "mask_full_bgr", "lab_vis_bgr"):
        assert key in multi_res, f"Missing key '{key}' in segment_multi_beans output"
    assert len(multi_res["beans"]) >= 2
    for bean in multi_res["beans"]:
        assert bean["roi_bgr"].shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
        assert bean["mask"].shape == (IMAGE_SIZE, IMAGE_SIZE)
        assert set(np.unique(bean["mask"]).tolist()).issubset({0, 255})


def test_feature_extraction_contract_and_mask_isolation() -> None:
    """Validate 49-feature schema, finite floats, and zero background color leakage."""
    np = pytest.importorskip("numpy")
    from ml.cv.features import extract_features, features_to_vector

    white_bg_img, mask = _make_synthetic_single_bean_bgr(bg_bgr=(250, 250, 250))
    blue_bg_img, _ = _make_synthetic_single_bean_bgr(bg_bgr=(210, 60, 20))

    try:
        feat_white = extract_features(white_bg_img, mask)
    except NotImplementedError:
        pytest.skip("Track 2 feature extraction not implemented yet.")

    feat_blue = extract_features(blue_bg_img, mask)

    assert list(feat_white.keys()) == FEATURE_NAMES, "Feature keys or ordering mismatch FEATURE_NAMES"
    vec = features_to_vector(feat_white)
    assert vec.shape == (1, 49)
    assert np.all(np.isfinite(vec)), "Extracted features contain NaN or Inf"

    # Background pixels outside `mask > 0` must NOT affect color or grayscale stats
    for key in COLOR_FEATURE_NAMES + ["gray_mean", "gray_std"]:
        assert feat_white[key] == pytest.approx(feat_blue[key], rel=1e-6, abs=1e-6), (
            f"Background leaked into masked feature '{key}'"
        )

    assert 0.0 < feat_white["circularity"] <= 1.05
    assert 0.0 <= feat_white["eccentricity"] <= 1.0
    assert 0.0 < feat_white["solidity"] <= 1.0


def test_exported_artifacts_and_golden_parity_when_present() -> None:
    """Verify exported Track 3 artifacts match backend/frontend schemas and Colab parity."""
    if not MODEL_BUNDLE_PATH.exists() and not BENCHMARK_REPORT_PATH.exists():
        pytest.skip("Track 3 exported artifacts not placed in ml/artifacts/ yet.")

    if BENCHMARK_REPORT_PATH.exists():
        report = json.loads(BENCHMARK_REPORT_PATH.read_text(encoding="utf-8"))
        for required_key in (
            "is_mock",
            "dataset_summary",
            "winner",
            "models",
            "ablation",
            "mdi_feature_importance",
        ):
            assert required_key in report, f"Missing '{required_key}' in benchmark_report.json"

        assert report["dataset_summary"]["classes"] == CLASS_NAMES
        assert len(report["models"]) == 8
        model_full_names = {f"{m['name']} + {m['variant']}" for m in report["models"]}
        assert report["winner"]["name"] in model_full_names, (
            "winner.name must match '<name> + <variant>' for Benchmark.svelte lookup"
        )
        assert len(report["ablation"]) == 4
        assert len(report["mdi_feature_importance"]) == 49

    if MODEL_BUNDLE_PATH.exists():
        joblib = pytest.importorskip("joblib")
        bundle = joblib.load(MODEL_BUNDLE_PATH)
        for required_key in (
            "model",
            "scaler",
            "pca",
            "feature_names",
            "class_names",
            "model_name",
            "uses_pca",
            "is_mock",
            "created_at",
        ):
            assert required_key in bundle, f"Missing '{required_key}' in model_bundle.joblib"
        assert bundle["feature_names"] == FEATURE_NAMES
        assert bundle["class_names"] == CLASS_NAMES

        if MODEL_CONTRACT_PATH.exists():
            contract = json.loads(MODEL_CONTRACT_PATH.read_text(encoding="utf-8"))
            actual_sha = hashlib.sha256(MODEL_BUNDLE_PATH.read_bytes()).hexdigest()
            assert contract["checksum_sha256"] == actual_sha

        if GOLDEN_SAMPLE_PATH.exists():
            np = pytest.importorskip("numpy")
            golden = json.loads(GOLDEN_SAMPLE_PATH.read_text(encoding="utf-8"))
            x = np.asarray(golden["features_matrix"], dtype=np.float64)
            x_scaled = bundle["scaler"].transform(x)
            if bundle["uses_pca"] and bundle["pca"] is not None:
                x_scaled = bundle["pca"].transform(x_scaled)
            probs = bundle["model"].predict_proba(x_scaled)
            expected_probs = np.asarray(golden["expected_probabilities"], dtype=np.float64)
            assert np.allclose(probs, expected_probs, atol=1e-5), (
                "Local model_bundle.joblib predictions deviate from Colab golden_sample.json"
            )
