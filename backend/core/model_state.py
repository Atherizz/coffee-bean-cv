"""Single source of truth for whether a trained model can serve requests.

Shared by `inspection` (picks the prediction strategy) and `system` (reports
health). The probe imports `ml.inference` lazily because that module raises until
Track 3 lands, and an eager import would stop the API from booting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

PROVISIONAL_MODEL_NAME = "Provisional geometric rules (menunggu model_bundle.joblib)"

_classifier: Any | None = None
_info: "ModelInfo | None" = None


@dataclass(frozen=True)
class ModelInfo:
    """Availability and identity of the trained classifier."""

    loaded: bool
    is_mock: bool
    model_name: str
    error: str | None = None


def _probe() -> tuple[Any | None, ModelInfo]:
    try:
        from backend.core.config import get_settings
        from ml.inference import CoffeeBeanClassifier

        classifier = CoffeeBeanClassifier(bundle_path=get_settings().model_bundle_path)
    except Exception as exc:  # NotImplementedError until Track 3, plus unreadable bundles
        return None, ModelInfo(
            loaded=False,
            is_mock=True,
            model_name=PROVISIONAL_MODEL_NAME,
            error=f"{type(exc).__name__}: {exc}",
        )

    bundle = getattr(classifier, "bundle", None) or {}
    return classifier, ModelInfo(
        loaded=True,
        is_mock=bool(bundle.get("is_mock", False)),
        model_name=str(bundle.get("model_name", "CoffeeBeanClassifier")),
    )


def get_classifier() -> Any | None:
    """Return the trained classifier instance, or `None` while Track 3 is unfinished."""
    global _classifier, _info
    if _info is None:
        _classifier, _info = _probe()
    return _classifier


def get_model_info() -> ModelInfo:
    """Return cached model availability, probing once per process."""
    get_classifier()
    assert _info is not None  # set by get_classifier()
    return _info


def reset() -> None:
    """Forget the cached probe so tests can re-evaluate it."""
    global _classifier, _info
    _classifier = None
    _info = None
