"""Unified inference wrapper calling shared `ml.cv` segmentation and feature modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from ml.config import MODEL_BUNDLE_PATH


class CoffeeBeanClassifier:
    """Predict coffee bean quality classes (`Defect`, `Peaberry`, `Premium`) on BGR images."""

    def __init__(self, bundle_path: Path | str = MODEL_BUNDLE_PATH) -> None:
        self.bundle_path = Path(bundle_path)
        raise NotImplementedError("TODO (Track 3): load model_bundle.joblib and pipeline metadata.")

    def predict(
        self,
        image_bgr: np.ndarray,
        mode: Literal["auto", "single", "batch"] = "auto",
    ) -> dict[str, Any]:
        """Run single or multi-bean inference and return predictions plus visual stage arrays.

        Expected return keys:
            - "mode_used": "single" | "batch"
            - "model_name": str
            - "is_mock": bool
            - "total_beans": int
            - "counts": dict[str, int]
            - "percentages": dict[str, float]
            - "visuals": {
                "original_bgr": np.ndarray,
                "lab_bgr": np.ndarray,
                "mask_bgr": np.ndarray,
                "overlay_bgr": np.ndarray,
              }
            - "beans": list[{
                "bean_index": int,
                "bbox": list[int],
                "predicted_class": str,
                "confidence": float,
                "probabilities": dict[str, float],
                "features": dict[str, dict[str, float]],
              }]
        """
        raise NotImplementedError("TODO (Track 3): connect segmentation, feature extraction, and model.")
