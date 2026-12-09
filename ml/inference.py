"""Unified inference wrapper: segmentation -> 49 features -> trained classifier.

Only the single-bean path is implemented. Training builds `features.csv` from
`segment_single_bean`, which resizes the whole photo to 500x500, while
`segment_multi_beans` crops tightly to the bean first. For the same bean that moves
`area` by roughly 15x, so a model trained on one path cannot be fed the other.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import cv2
import joblib
import numpy as np

from ml.config import (
    CLASS_NAMES,
    FEATURE_NAMES,
    IMAGE_SIZE,
    LABEL_COLORS_BGR,
    MODEL_BUNDLE_PATH,
)

REQUIRED_BUNDLE_KEYS: tuple[str, ...] = (
    "model",
    "scaler",
    "pca",
    "feature_names",
    "class_names",
    "model_name",
    "uses_pca",
    "is_mock",
)

BOX_THICKNESS = 2
LABEL_SCALE = 0.5


class ModelBundleError(RuntimeError):
    """Raised when the bundle is missing, unreadable, or off-contract."""


class NoBeanDetectedError(ValueError):
    """Raised when segmentation produces an empty foreground mask."""


class CoffeeBeanClassifier:
    """Predict coffee bean quality classes (`Defect`, `Peaberry`, `Premium`) on BGR images."""

    def __init__(self, bundle_path: Path | str = MODEL_BUNDLE_PATH) -> None:
        self.bundle_path = Path(bundle_path)
        if not self.bundle_path.is_file():
            raise ModelBundleError(
                f"model_bundle.joblib tidak ditemukan di {self.bundle_path}. "
                "Jalankan ml/train.py atau salin artefak hasil notebook 03."
            )

        self.bundle: dict[str, Any] = joblib.load(self.bundle_path)
        self._validate_bundle()

    def _validate_bundle(self) -> None:
        """Fail loudly on a bundle that would silently mis-predict."""
        missing = [key for key in REQUIRED_BUNDLE_KEYS if key not in self.bundle]
        if missing:
            raise ModelBundleError(
                f"Bundle tidak sesuai kontrak; key hilang: {missing}. "
                f"Bundle ini kemungkinan diekspor dengan skema lama."
            )

        feature_names = list(self.bundle["feature_names"])
        if feature_names != list(FEATURE_NAMES):
            raise ModelBundleError(
                "Urutan feature_names di bundle tidak sama dengan ml.config.FEATURE_NAMES. "
                "Model akan menerima kolom yang salah."
            )

        class_names = list(self.bundle["class_names"])
        if class_names != list(CLASS_NAMES):
            raise ModelBundleError(
                f"class_names di bundle {class_names} != {list(CLASS_NAMES)}."
            )

    def predict(
        self,
        image_bgr: np.ndarray,
        mode: Literal["single"] = "single",
    ) -> dict[str, Any]:
        """Run single-bean inference and return predictions plus visual stage arrays.

        Returns keys: `mode_used`, `model_name`, `is_mock`, `total_beans`, `counts`,
        `percentages`, `visuals`, and `beans`.
        """
        if mode != "single":
            raise ValueError(
                f"mode '{mode}' tidak didukung. Model dilatih pada ROI single-bean, "
                "sehingga hanya mode 'single' yang valid."
            )

        from ml.cv.features import extract_features
        from ml.cv.segmentation import segment_single_bean

        segmentation = segment_single_bean(image_bgr, size=IMAGE_SIZE)
        mask = segmentation["mask"]
        if int(np.count_nonzero(mask)) == 0:
            raise NoBeanDetectedError("Tidak ada biji kopi yang terdeteksi pada citra.")

        features = extract_features(segmentation["roi_bgr"], mask)
        probabilities, predicted_class, confidence = self._classify(features)

        bean = {
            "bean_index": 1,
            "bbox": [int(value) for value in segmentation["bbox"]],
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": probabilities,
            "features": {
                "color": {
                    name: float(features[name])
                    for name in FEATURE_NAMES
                    if name.startswith(("rgb_", "hsv_", "lab_"))
                },
                "texture": {
                    name: float(features[name])
                    for name in FEATURE_NAMES
                    if name not in _COLOR_NAMES and name not in _SHAPE_NAMES
                },
                "shape": {
                    name: float(features[name]) for name in _SHAPE_NAMES
                },
            },
        }

        counts = {name: 0 for name in CLASS_NAMES}
        counts[predicted_class] = 1

        return {
            "mode_used": "single",
            "model_name": str(self.bundle["model_name"]),
            "is_mock": bool(self.bundle["is_mock"]),
            "total_beans": 1,
            "counts": counts,
            "percentages": {
                name: (100.0 if name == predicted_class else 0.0) for name in CLASS_NAMES
            },
            "visuals": {
                "original_bgr": segmentation["roi_bgr"],
                "lab_bgr": segmentation["lab_vis_bgr"],
                "mask_bgr": cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR),
                "overlay_bgr": _draw_overlay(
                    segmentation["roi_bgr"],
                    segmentation["bbox"],
                    predicted_class,
                    confidence,
                ),
            },
            "beans": [bean],
        }

    def _classify(
        self, features: dict[str, float]
    ) -> tuple[dict[str, float], str, float]:
        """Scale, optionally project with PCA, then predict class probabilities."""
        vector = np.asarray(
            [[float(features[name]) for name in FEATURE_NAMES]], dtype=np.float64
        )

        transformed = self.bundle["scaler"].transform(vector)
        pca = self.bundle.get("pca")
        if self.bundle.get("uses_pca") and pca is not None:
            transformed = pca.transform(transformed)

        raw = self.bundle["model"].predict_proba(transformed)[0]
        class_names = list(self.bundle["class_names"])
        probabilities = {
            name: round(float(probability), 6)
            for name, probability in zip(class_names, raw, strict=True)
        }

        best_index = int(np.argmax(raw))
        predicted_class = class_names[best_index]
        return probabilities, predicted_class, float(probabilities[predicted_class])


_COLOR_NAMES: frozenset[str] = frozenset(
    name for name in FEATURE_NAMES if name.startswith(("rgb_", "hsv_", "lab_"))
)
_SHAPE_NAMES: tuple[str, ...] = (
    "area",
    "perimeter",
    "circularity",
    "eccentricity",
    "solidity",
)


def _draw_overlay(
    roi_bgr: np.ndarray,
    bbox: list[int],
    predicted_class: str,
    confidence: float,
) -> np.ndarray:
    """Draw the class-coloured bounding box and label on a copy of the ROI."""
    canvas = roi_bgr.copy()
    colour = LABEL_COLORS_BGR.get(predicted_class, (255, 255, 255))
    x, y, w, h = (int(value) for value in bbox)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), colour, BOX_THICKNESS)

    label = f"#{1} {predicted_class} {confidence * 100:.0f}%"
    (text_w, text_h), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, LABEL_SCALE, 1
    )
    top = max(0, y - text_h - baseline - 4)
    cv2.rectangle(
        canvas, (x, top), (x + text_w + 6, top + text_h + baseline + 4), colour, -1
    )
    cv2.putText(
        canvas,
        label,
        (x + 3, top + text_h + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        LABEL_SCALE,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


__all__ = [
    "CoffeeBeanClassifier",
    "ModelBundleError",
    "NoBeanDetectedError",
    "REQUIRED_BUNDLE_KEYS",
]
