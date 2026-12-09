"""Adapters turning one BGR image into an `InspectionOutcome` plus stage images.

`TrainedClassifier` delegates to the Track 3 `CoffeeBeanClassifier` and activates
automatically once that module is implemented. `ProvisionalClassifier` falls back
to Track 1 segmentation plus `domain/rules.py`, stamping every result `is_mock`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ....core.model_state import get_classifier
from ...inspection.domain import rules
from ...inspection.domain.entities import (
    BeanPrediction,
    FeatureGroups,
    InspectionOutcome,
    ShapeDescriptors,
)
from ...inspection.domain.errors import ModelInferenceFailed, NoBeanDetected
from .imaging import mask_to_bgr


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
        from ml.inference import NoBeanDetectedError

        try:
            output = self._classifier.predict(image_bgr, mode=mode)
        except NoBeanDetectedError as exc:
            raise NoBeanDetected() from exc
        except ValueError as exc:
            if "Tidak ada biji" in str(exc):
                raise NoBeanDetected() from exc
            raise ModelInferenceFailed(f"{type(exc).__name__}: {exc}") from exc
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
            mode_used="single",
            model_name=str(output.get("model_name", "CoffeeBeanClassifier")),
            is_mock=bool(output.get("is_mock", False)),
            inference_ms=0.0,  # filled by the service, which owns the timer
            beans=beans,
        )
        return outcome, stage_images


class ProvisionalClassifier:
    """Track 1 segmentation + provisional geometric rules.

    Only the single-bean path is wired. `segment_multi_beans` remains a Track 1
    deliverable and stays unit-tested, but the application never calls it: training
    uses `segment_single_bean`, and the two paths normalise the ROI differently, so
    mixing them would feed the classifier a feature scale it never saw.
    """

    def predict(self, image_bgr: np.ndarray, mode: str) -> tuple[InspectionOutcome, StageImages]:
        from ml.cv.segmentation import segment_single_bean

        try:
            single = segment_single_bean(image_bgr)
        except Exception as exc:  # OpenCV/K-means failure is not the caller's fault
            raise ModelInferenceFailed(f"{type(exc).__name__}: {exc}") from exc

        beans = [_predict_single(single)]
        stage_images = StageImages(
            original_bgr=single["roi_bgr"],
            lab_bgr=single["lab_vis_bgr"],
            mask_bgr=mask_to_bgr(single["mask"]),
            overlay_bgr=single["mask_overlay_bgr"],
        )
        return _outcome(beans), stage_images


def _predict_single(segment: dict) -> BeanPrediction:
    """Extract the 49 features and classify one segmented bean.

    Features come from `ml.cv.features.extract_features`, the same function that
    built `features.csv`, so the UI shows exactly the numbers a model would see.
    """
    from ml.cv.features import extract_features, group_features

    mask = segment["mask"]
    if int(np.count_nonzero(mask)) == 0:
        # A blank or off-target photo still yields a mask, just an empty one. Without
        # this guard the shape features are all zero and the bean is reported as a
        # confident prediction, which is worse than an explicit error.
        raise NoBeanDetected()

    try:
        flat = extract_features(segment["roi_bgr"], mask)
    except Exception as exc:  # ValueError from the feature contract
        raise ModelInferenceFailed(f"{type(exc).__name__}: {exc}") from exc

    grouped = group_features(flat)
    shape = ShapeDescriptors(
        area=grouped["shape"]["area"],
        perimeter=grouped["shape"]["perimeter"],
        circularity=grouped["shape"]["circularity"],
        eccentricity=grouped["shape"]["eccentricity"],
        solidity=grouped["shape"]["solidity"],
    )
    predicted, confidence, probabilities = rules.classify_shape(shape)
    return BeanPrediction(
        bean_index=int(segment.get("bean_index", 1)),
        bbox=tuple(int(value) for value in segment["bbox"]),  # type: ignore[arg-type]
        predicted_class=predicted,
        confidence=confidence,
        probabilities=probabilities,
        features=FeatureGroups(
            color=grouped["color"],
            texture=grouped["texture"],
            shape=grouped["shape"],
        ),
    )


def _outcome(beans: list[BeanPrediction]) -> InspectionOutcome:
    return InspectionOutcome(
        mode_used="single",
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


def build_classifier() -> TrainedClassifier | ProvisionalClassifier:
    """Return the trained adapter when available, otherwise the provisional one."""
    trained = get_classifier()
    if trained is not None:
        return TrainedClassifier(trained)
    return ProvisionalClassifier()


__all__ = ["ProvisionalClassifier", "StageImages", "TrainedClassifier", "build_classifier"]
