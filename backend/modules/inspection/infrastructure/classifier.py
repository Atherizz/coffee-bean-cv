"""Adapters turning one BGR image into an `InspectionOutcome` plus stage images.

`TrainedClassifier` delegates to the Track 3 `CoffeeBeanClassifier` and activates
automatically once that module is implemented. `ProvisionalClassifier` falls back
to Track 1 segmentation plus `domain/rules.py`, stamping every result `is_mock`.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ....core.model_state import get_classifier
from ...inspection.domain import rules
from ...inspection.domain.entities import (
    BeanPrediction,
    FeatureGroups,
    InspectionOutcome,
)
from ...inspection.domain.errors import ModelInferenceFailed
from .imaging import describe_shape, mask_to_bgr

_BOX_THICKNESS = 2
_LABEL_SCALE = 0.5


@dataclass(frozen=True)
class StageImages:
    """The four pipeline visualisations persisted for the web UI."""

    original_bgr: np.ndarray
    lab_bgr: np.ndarray
    mask_bgr: np.ndarray
    overlay_bgr: np.ndarray


class TrainedClassifier:
    """Thin adapter around the Track 3 `CoffeeBeanClassifier`."""

    def __init__(self, classifier) -> None:
        self._classifier = classifier

    def predict(self, image_bgr: np.ndarray, mode: str) -> tuple[InspectionOutcome, StageImages]:
        try:
            output = self._classifier.predict(image_bgr, mode=mode)
        except NotImplementedError as exc:
            raise ModelInferenceFailed(str(exc)) from exc
        except Exception as exc:  # the model is third-party code; surface it as a domain error
            raise ModelInferenceFailed(f"{type(exc).__name__}: {exc}") from exc

        beans = [
            BeanPrediction(
                bean_index=int(bean["bean_index"]),
                bbox=tuple(int(value) for value in bean["bbox"]),  # type: ignore[arg-type]
                predicted_class=bean["predicted_class"],
                confidence=float(bean["confidence"]),
                probabilities={k: float(v) for k, v in bean["probabilities"].items()},
                features=_normalise_features(bean.get("features")),
            )
            for bean in output.get("beans", [])
        ]

        visuals = output["visuals"]
        stage_images = StageImages(
            original_bgr=visuals["original_bgr"],
            lab_bgr=visuals["lab_bgr"],
            mask_bgr=visuals["mask_bgr"],
            overlay_bgr=visuals["overlay_bgr"],
        )
        outcome = InspectionOutcome(
            mode_used="batch" if output.get("mode_used") == "batch" else "single",
            model_name=str(output.get("model_name", "CoffeeBeanClassifier")),
            is_mock=bool(output.get("is_mock", False)),
            inference_ms=0.0,  # filled by the service, which owns the timer
            beans=beans,
        )
        return outcome, stage_images


class ProvisionalClassifier:
    """Track 1 segmentation + provisional geometric rules."""

    def predict(self, image_bgr: np.ndarray, mode: str) -> tuple[InspectionOutcome, StageImages]:
        from ml.cv.segmentation import segment_multi_beans, segment_single_bean

        if mode == "single":
            single = segment_single_bean(image_bgr)
            beans = [_predict_single(single)]
            stage_images = StageImages(
                original_bgr=single["roi_bgr"],
                lab_bgr=single["lab_vis_bgr"],
                mask_bgr=mask_to_bgr(single["mask"]),
                overlay_bgr=single["mask_overlay_bgr"],
            )
            return _outcome("single", beans), stage_images

        multi = segment_multi_beans(image_bgr)
        scale = float(multi["scale_to_work"]) or 1.0

        beans: list[BeanPrediction] = []
        boxes_work: list[tuple[BeanPrediction, tuple[int, int, int, int]]] = []
        for bean in multi["beans"]:
            prediction = _predict_single(bean)
            beans.append(prediction)
            boxes_work.append((prediction, _scale_bbox(prediction.bbox, scale)))

        stage_images = StageImages(
            original_bgr=multi["work_bgr"],
            lab_bgr=multi["lab_vis_bgr"],
            mask_bgr=multi["mask_full_bgr"],
            overlay_bgr=_draw_boxes(multi["work_bgr"], boxes_work),
        )
        return _outcome("batch", beans), stage_images


def _predict_single(segment: dict) -> BeanPrediction:
    """Classify one segmented bean with the provisional rules."""
    shape = describe_shape(segment["mask"])
    predicted, confidence, probabilities = rules.classify_shape(shape)
    return BeanPrediction(
        bean_index=int(segment.get("bean_index", 1)),
        bbox=tuple(int(value) for value in segment["bbox"]),  # type: ignore[arg-type]
        predicted_class=predicted,
        confidence=confidence,
        probabilities=probabilities,
        features=FeatureGroups(
            color={},
            texture={},
            shape={
                "area": shape.area,
                "perimeter": shape.perimeter,
                "circularity": shape.circularity,
                "eccentricity": shape.eccentricity,
                "solidity": shape.solidity,
            },
        ),
    )


def _outcome(mode_used: str, beans: list[BeanPrediction]) -> InspectionOutcome:
    return InspectionOutcome(
        mode_used="batch" if mode_used == "batch" else "single",
        model_name="Provisional geometric rules (menunggu model_bundle.joblib)",
        is_mock=True,
        inference_ms=0.0,
        beans=beans,
    )


def _normalise_features(raw: object) -> FeatureGroups:
    """Accept either the grouped dict from `ml.inference` or a flat 49-key dict."""
    if not isinstance(raw, dict):
        return FeatureGroups()
    if {"color", "texture", "shape"} & raw.keys():
        return FeatureGroups(
            color={k: float(v) for k, v in (raw.get("color") or {}).items()},
            texture={k: float(v) for k, v in (raw.get("texture") or {}).items()},
            shape={k: float(v) for k, v in (raw.get("shape") or {}).items()},
        )
    return FeatureGroups(shape={k: float(v) for k, v in raw.items()})


def _scale_bbox(bbox: tuple[int, int, int, int], scale: float) -> tuple[int, int, int, int]:
    """Map an original-image bbox onto the working-scale canvas."""
    x, y, w, h = bbox
    return (
        int(round(x * scale)),
        int(round(y * scale)),
        max(1, int(round(w * scale))),
        max(1, int(round(h * scale))),
    )


def _draw_boxes(
    canvas: np.ndarray, boxes: list[tuple[BeanPrediction, tuple[int, int, int, int]]]
) -> np.ndarray:
    """Draw per-class bounding boxes and labels on a copy of the canvas."""
    from ml.config import LABEL_COLORS_BGR

    drawn = canvas.copy()
    for bean, (x, y, w, h) in boxes:
        colour = LABEL_COLORS_BGR.get(bean.predicted_class, (255, 255, 255))
        cv2.rectangle(drawn, (x, y), (x + w, y + h), colour, _BOX_THICKNESS)
        label = f"#{bean.bean_index} {bean.predicted_class} {bean.confidence * 100:.0f}%"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, _LABEL_SCALE, 1
        )
        top = max(0, y - text_h - baseline - 4)
        cv2.rectangle(
            drawn, (x, top), (x + text_w + 6, top + text_h + baseline + 4), colour, -1
        )
        cv2.putText(
            drawn,
            label,
            (x + 3, top + text_h + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            _LABEL_SCALE,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return drawn


def build_classifier() -> TrainedClassifier | ProvisionalClassifier:
    """Return the trained adapter when available, otherwise the provisional one."""
    trained = get_classifier()
    if trained is not None:
        return TrainedClassifier(trained)
    return ProvisionalClassifier()


__all__ = ["ProvisionalClassifier", "StageImages", "TrainedClassifier", "build_classifier"]
