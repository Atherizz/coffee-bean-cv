"""API contract tests for the inspection backend.

Each test drives the real app through `TestClient` with a temporary SQLite file and
storage folder, so the assertions cover routing, validation, persistence, and the
JSON shape the Svelte client actually reads.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.core import model_state
from backend.core.config import get_settings


def _png(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image)
    assert ok, "OpenCV gagal meng-encode citra uji"
    return buffer.tobytes()


def _single_bean_image(size: int = 500) -> np.ndarray:
    image = np.full((size, size, 3), 245, dtype=np.uint8)
    cv2.ellipse(image, (size // 2, size // 2), (85, 120), 15, 0, 360, (62, 92, 118), -1)
    return image


def _tray_image() -> np.ndarray:
    """Three beans, two of them touching — the Watershed case."""
    image = np.full((700, 900, 3), 245, dtype=np.uint8)
    cv2.ellipse(image, (300, 320), (70, 95), 0, 0, 360, (58, 86, 112), -1)
    cv2.ellipse(image, (430, 320), (70, 95), 0, 0, 360, (68, 96, 122), -1)
    cv2.ellipse(image, (710, 350), (60, 85), 25, 0, 360, (52, 78, 104), -1)
    return image


def build_client(tmp_path: Path, monkeypatch, **env: str) -> TestClient:
    """Build an app bound to a throwaway database, storage, and samples folder."""
    monkeypatch.setenv("COFFEE_DB_PATH", str(tmp_path / "coffee.db"))
    monkeypatch.setenv("COFFEE_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("COFFEE_SAMPLES_DIR", str(tmp_path / "samples"))
    monkeypatch.setenv("COFFEE_BENCHMARK_REPORT_PATH", str(tmp_path / "benchmark_report.json"))
    monkeypatch.setenv("COFFEE_MODEL_BUNDLE_PATH", str(tmp_path / "model_bundle.joblib"))
    for key, value in env.items():
        monkeypatch.setenv(f"COFFEE_{key.upper()}", value)

    get_settings.cache_clear()
    model_state.reset()

    from backend.main import create_app

    return TestClient(create_app())


@pytest.fixture()
def client(tmp_path: Path, monkeypatch) -> TestClient:
    with build_client(tmp_path, monkeypatch) as test_client:
        yield test_client
    get_settings.cache_clear()
    model_state.reset()


# --------------------------------------------------------------------- health


def test_health_reports_provisional_mode(client: TestClient) -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["model_loaded"] is False
    assert body["is_mock"] is True
    assert body["status"] == "provisional"
    assert body["classes"] == ["Defect", "Peaberry", "Premium"]
    assert body["model_name"]


# -------------------------------------------------------------------- samples


def test_samples_are_empty_before_track1_exports_them(client: TestClient) -> None:
    assert client.get("/api/samples").json() == []


def test_samples_derive_metadata_from_filename_convention(
    client: TestClient, tmp_path: Path
) -> None:
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(samples_dir / "sample_premium_01.jpg"), _single_bean_image())
    cv2.imwrite(str(samples_dir / "sample_batch_mixed.jpg"), _tray_image())

    items = client.get("/api/samples").json()
    by_id = {item["id"]: item for item in items}

    # Tray samples are hidden: the app only inspects single beans.
    assert set(by_id) == {"sample_premium_01"}
    assert by_id["sample_premium_01"]["mode_hint"] == "single"
    assert by_id["sample_premium_01"]["expected_class"] == "Premium"
    assert by_id["sample_premium_01"]["url"] == "/samples/sample_premium_01.jpg"

    # The static mount must actually serve the file the URL points at.
    served = client.get(by_id["sample_premium_01"]["url"])
    assert served.status_code == 200
    assert served.headers["content-type"] == "image/jpeg"


# -------------------------------------------------------------------- inspect


def test_inspect_single_persists_record_and_stage_images(
    client: TestClient, tmp_path: Path
) -> None:
    response = client.post(
        "/api/inspect",
        files={"file": ("bean.png", _png(_single_bean_image()), "image/png")},
        data={"mode": "single"},
    )

    assert response.status_code == 201, response.text
    body = response.json()

    assert body["mode_used"] == "single"
    assert body["total_beans"] == 1
    assert body["is_mock"] is True
    assert body["source"] == "api"
    assert body["filename"] == "bean.png"
    assert sum(body["counts"].values()) == 1
    assert body["counts"][body["beans"][0]["predicted_class"]] == 1
    assert body["inference_ms"] >= 0.0

    bean = body["beans"][0]
    assert bean["bean_index"] == 1
    assert len(bean["bbox"]) == 4
    assert 0.0 <= bean["confidence"] <= 1.0
    assert pytest.approx(sum(bean["probabilities"].values()), abs=1e-3) == 1.0
    assert set(bean["features"]["shape"]) == {
        "area",
        "perimeter",
        "circularity",
        "eccentricity",
        "solidity",
    }
    # The full 49-feature contract reaches the UI, not just the shape group.
    assert len(bean["features"]["color"]) == 18
    assert len(bean["features"]["texture"]) == 26
    total = sum(len(bean["features"][group]) for group in ("color", "texture", "shape"))
    assert total == 49
    assert all(isinstance(value, float) for value in bean["features"]["color"].values())

    for key in ("original_url", "lab_url", "mask_url", "overlay_url"):
        url = body["visuals"][key]
        assert url.startswith("/storage/")
        served = client.get(url)
        assert served.status_code == 200, f"{key} tidak tersaji"
        assert served.headers["content-type"] == "image/png"

    assert (tmp_path / "storage" / str(body["id"]) / "overlay.png").is_file()


def test_inspect_rejects_the_removed_batch_mode(client: TestClient) -> None:
    """Batch was removed: training and inference both use the single-bean path,
    because the two segmentation paths normalise the ROI to different scales."""
    response = client.post(
        "/api/inspect",
        files={"file": ("tray.png", _png(_tray_image()), "image/png")},
        data={"mode": "batch"},
    )

    assert response.status_code == 400
    body = response.json()
    assert body["error_code"] == "INVALID_MODE"
    assert body["details"]["mode"] == "batch"


def test_inspect_rejects_the_removed_auto_mode(client: TestClient) -> None:
    """`auto` was dropped from the contract; it must not silently fall back to single."""
    response = client.post(
        "/api/inspect",
        files={"file": ("tray.png", _png(_tray_image()), "image/png")},
        data={"mode": "auto"},
    )

    assert response.status_code == 400
    body = response.json()
    assert body["error_code"] == "INVALID_MODE"
    assert body["details"]["mode"] == "auto"


def test_inspect_rejects_unknown_mode(client: TestClient) -> None:
    response = client.post(
        "/api/inspect",
        files={"file": ("bean.png", _png(_single_bean_image()), "image/png")},
        data={"mode": "banana"},
    )

    assert response.status_code == 400
    body = response.json()
    assert body["error_code"] == "INVALID_MODE"
    assert body["details"]["mode"] == "banana"


def test_inspect_requires_exactly_one_source(client: TestClient) -> None:
    missing = client.post("/api/inspect", data={"mode": "single"})
    assert missing.status_code == 400
    assert missing.json()["error_code"] == "MISSING_IMAGE_SOURCE"

    ambiguous = client.post(
        "/api/inspect",
        files={"file": ("bean.png", _png(_single_bean_image()), "image/png")},
        data={"mode": "single", "sample_id": "sample_premium_01"},
    )
    assert ambiguous.status_code == 400
    assert ambiguous.json()["error_code"] == "AMBIGUOUS_IMAGE_SOURCE"


def test_inspect_unknown_sample_returns_not_found(client: TestClient) -> None:
    response = client.post("/api/inspect", data={"mode": "single", "sample_id": "nope"})

    assert response.status_code == 404
    assert response.json()["error_code"] == "SAMPLE_NOT_FOUND"


def test_inspect_undecodable_upload_returns_invalid_image(client: TestClient) -> None:
    response = client.post(
        "/api/inspect",
        files={"file": ("broken.png", b"not-an-image", "image/png")},
        data={"mode": "single"},
    )

    assert response.status_code == 400
    assert response.json()["error_code"] == "INVALID_IMAGE"


def test_inspect_rejects_unsupported_extension(client: TestClient) -> None:
    response = client.post(
        "/api/inspect",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        data={"mode": "single"},
    )

    assert response.status_code == 400
    assert response.json()["error_code"] == "UNSUPPORTED_IMAGE_FORMAT"


def test_inspect_rejects_payload_over_the_configured_limit(
    tmp_path: Path, monkeypatch
) -> None:
    with build_client(tmp_path, monkeypatch, max_upload_bytes="64") as limited:
        response = limited.post(
            "/api/inspect",
            files={"file": ("bean.png", _png(_single_bean_image()), "image/png")},
            data={"mode": "single"},
        )

    assert response.status_code == 413
    assert response.json()["error_code"] == "UPLOAD_TOO_LARGE"


def test_inspect_works_from_a_bundled_sample(client: TestClient, tmp_path: Path) -> None:
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(samples_dir / "sample_defect_01.jpg"), _single_bean_image())

    response = client.post(
        "/api/inspect", data={"mode": "single", "sample_id": "sample_defect_01"}
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["filename"] == "sample_defect_01.jpg"
    assert body["total_beans"] == 1


# -------------------------------------------------------------------- history


def _run_inspection(client: TestClient, mode: str, image: np.ndarray) -> dict:
    response = client.post(
        "/api/inspect",
        files={"file": (f"{mode}.png", _png(image), "image/png")},
        data={"mode": mode},
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_history_lists_newest_first(client: TestClient) -> None:
    first = _run_inspection(client, "single", _single_bean_image())
    second = _run_inspection(client, "single", _single_bean_image())

    rows = client.get("/api/history").json()
    assert [row["id"] for row in rows] == [second["id"], first["id"]]
    assert rows[0]["mode_used"] == "single"
    assert rows[0]["total_beans"] == 1
    assert rows[0]["overlay_path"].startswith("/storage/")
    assert rows[0]["source"] == "api"

    limited = client.get("/api/history", params={"limit": 1}).json()
    assert len(limited) == 1


def test_history_label_filter_matches_the_dominant_class(client: TestClient) -> None:
    created = _run_inspection(client, "single", _single_bean_image())
    dominant = created["beans"][0]["predicted_class"]

    matching = client.get("/api/history", params={"label": dominant}).json()
    assert [row["id"] for row in matching] == [created["id"]]

    other = next(name for name in ("Defect", "Peaberry", "Premium") if name != dominant)
    assert client.get("/api/history", params={"label": other}).json() == []


def test_history_detail_round_trips_the_inspection(client: TestClient) -> None:
    created = _run_inspection(client, "single", _single_bean_image())

    detail = client.get(f"/api/history/{created['id']}")
    assert detail.status_code == 200
    body = detail.json()

    assert body["id"] == created["id"]
    assert body["counts"] == created["counts"]
    assert body["percentages"] == created["percentages"]
    assert body["visuals"] == created["visuals"]
    assert [bean["bbox"] for bean in body["beans"]] == [
        bean["bbox"] for bean in created["beans"]
    ]


def test_history_detail_unknown_id_returns_not_found(client: TestClient) -> None:
    response = client.get("/api/history/424242")

    assert response.status_code == 404
    assert response.json()["error_code"] == "INSPECTION_NOT_FOUND"


def test_delete_removes_row_and_storage_folder(client: TestClient, tmp_path: Path) -> None:
    created = _run_inspection(client, "single", _single_bean_image())
    folder = tmp_path / "storage" / str(created["id"])
    assert folder.is_dir()

    deleted = client.delete(f"/api/history/{created['id']}")
    assert deleted.status_code == 204
    assert not folder.exists()
    assert client.get(f"/api/history/{created['id']}").status_code == 404
    assert client.get("/api/history").json() == []


# ------------------------------------------------------------------ benchmark


def test_benchmark_placeholder_matches_the_frontend_contract(client: TestClient) -> None:
    response = client.get("/api/benchmark")

    assert response.status_code == 200
    report = response.json()

    assert report["is_mock"] is True
    assert report["source"] == "api"
    assert report["note"]
    assert report["dataset_summary"]["total_samples"] == 3616
    assert report["dataset_summary"]["split"] == {"train": 2532, "val": 542, "test": 542}
    assert len(report["models"]) == 8
    assert len(report["ablation"]) == 4
    assert len(report["mdi_feature_importance"]) == 49

    full_names = {f"{model['name']} + {model['variant']}" for model in report["models"]}
    assert report["winner"]["name"] in full_names

    for model in report["models"]:
        assert len(model["confusion_matrix"]) == 3
        assert all(len(row) == 3 for row in model["confusion_matrix"])
        assert set(model["per_class"]) == {"Defect", "Peaberry", "Premium"}


def test_benchmark_prefers_the_real_report_when_present(
    client: TestClient, tmp_path: Path
) -> None:
    import json

    placeholder = client.get("/api/benchmark").json()
    real = {**placeholder, "is_mock": False, "note": None}
    real["winner"]["name"] = placeholder["models"][0]["name"] + " + " + (
        placeholder["models"][0]["variant"]
    )
    (tmp_path / "benchmark_report.json").write_text(json.dumps(real), encoding="utf-8")

    report = client.get("/api/benchmark").json()
    assert report["is_mock"] is False
    assert report["source"] == "api"


def test_benchmark_falls_back_when_the_file_is_corrupt(
    client: TestClient, tmp_path: Path
) -> None:
    (tmp_path / "benchmark_report.json").write_text("{not json", encoding="utf-8")

    report = client.get("/api/benchmark").json()
    assert report["is_mock"] is True
    assert len(report["models"]) == 8


def test_benchmark_accepts_null_hyperparameters(client: TestClient, tmp_path: Path) -> None:
    """sklearn returns `max_depth=None` for an unbounded tree; rejecting it would
    silently discard Track 3's real report and serve the placeholder instead."""
    import json

    report = client.get("/api/benchmark").json()
    report["is_mock"] = False
    report["note"] = None
    report["models"][2]["best_params"] = {"n_estimators": 300, "max_depth": None}
    (tmp_path / "benchmark_report.json").write_text(json.dumps(report), encoding="utf-8")

    served = client.get("/api/benchmark").json()
    assert served["is_mock"] is False
    assert served["models"][2]["best_params"]["max_depth"] is None


def test_inspect_rejects_an_image_without_a_bean(client: TestClient) -> None:
    """A blank photo still produces a mask, just an empty one. Reporting a
    confident prediction from it would be worse than an explicit error."""
    blank = np.full((500, 500, 3), 255, dtype=np.uint8)

    response = client.post(
        "/api/inspect",
        files={"file": ("blank.png", _png(blank), "image/png")},
        data={"mode": "single"},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error_code"] == "NO_BEAN_DETECTED"
    assert client.get("/api/history").json() == []


def _write_dummy_bundle(path: Path) -> Path:
    import joblib
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    from ml.config import CLASS_NAMES, FEATURE_NAMES

    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, len(FEATURE_NAMES)))
    y = np.repeat(np.arange(len(CLASS_NAMES)), 10)
    pipe = Pipeline(
        [("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=1.0, probability=True))]
    )
    pipe.fit(x, y)

    joblib.dump(
        {
            "model": pipe.named_steps["clf"],
            "scaler": pipe.named_steps["scaler"],
            "pca": None,
            "feature_names": list(FEATURE_NAMES),
            "class_names": list(CLASS_NAMES),
            "model_name": "SVM (RBF) + All Features",
            "uses_pca": False,
            "is_mock": False,
        },
        path,
    )
    return path


def test_trained_classifier_health_inspect_and_empty_mask_error(
    tmp_path: Path, monkeypatch
) -> None:
    bundle_path = _write_dummy_bundle(tmp_path / "trained_bundle.joblib")
    blank = np.full((500, 500, 3), 255, dtype=np.uint8)

    try:
        with build_client(
            tmp_path, monkeypatch, model_bundle_path=str(bundle_path)
        ) as trained_client:
            health = trained_client.get("/api/health").json()
            assert health["status"] == "ok"
            assert health["model_loaded"] is True
            assert health["is_mock"] is False

            empty_response = trained_client.post(
                "/api/inspect",
                files={"file": ("blank.png", _png(blank), "image/png")},
                data={"mode": "single"},
            )
            assert empty_response.status_code == 422
            assert empty_response.json()["error_code"] == "NO_BEAN_DETECTED"
            assert trained_client.get("/api/history").json() == []

            ok_response = trained_client.post(
                "/api/inspect",
                files={"file": ("bean.png", _png(_single_bean_image()), "image/png")},
                data={"mode": "single"},
            )
            assert ok_response.status_code == 201
            payload = ok_response.json()
            assert payload["is_mock"] is False
            assert payload["total_beans"] == 1
            assert payload["mode_used"] == "single"
    finally:
        get_settings.cache_clear()
        model_state.reset()
