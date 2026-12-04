"""Contract smoke tests for shared `ml.config` and CV/ML pipeline modules."""

from __future__ import annotations

import pytest

from ml.config import (
    CLASS_NAMES,
    COLOR_FEATURE_NAMES,
    FEATURE_NAMES,
    IMAGE_SIZE,
    SHAPE_FEATURE_NAMES,
    TEXTURE_FEATURE_NAMES,
)


def test_config_schema_contract() -> None:
    """Verify class labels and 49-feature schema remain internally consistent."""
    assert CLASS_NAMES == ["Defect", "Peaberry", "Premium"]
    assert IMAGE_SIZE == 500
    assert len(COLOR_FEATURE_NAMES) == 18
    assert len(TEXTURE_FEATURE_NAMES) == 26
    assert len(SHAPE_FEATURE_NAMES) == 5
    assert len(FEATURE_NAMES) == 49
    assert len(set(FEATURE_NAMES)) == 49


@pytest.mark.skip(reason="TODO (Track 1): enable after implementing ml/cv/segmentation.py")
def test_segmentation_contract() -> None:
    """Verify single-bean and multi-bean segmentation outputs match contract."""


@pytest.mark.skip(reason="TODO (Track 2): enable after implementing ml/cv/features.py")
def test_feature_extraction_contract() -> None:
    """Verify 49 extracted features are finite and ordered per FEATURE_NAMES."""


@pytest.mark.skip(reason="TODO (Track 3): enable after implementing ml/train.py & ml/inference.py")
def test_classifier_inference_contract() -> None:
    """Verify end-to-end single & batch inference output structure."""
