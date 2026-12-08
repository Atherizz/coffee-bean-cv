"""Unit tests for the provisional classification rules (no image, no HTTP)."""

from __future__ import annotations

import pytest

from backend.modules.inspection.domain.entities import (
    BeanPrediction,
    FeatureGroups,
    ShapeDescriptors,
    tally_beans,
)
from backend.modules.inspection.domain.rules import classify_shape, score_classes


def _shape(**overrides: float) -> ShapeDescriptors:
    base = {
        "area": 32_000.0,
        "perimeter": 650.0,
        "circularity": 0.95,
        "eccentricity": 0.70,
        "solidity": 0.99,
    }
    base.update(overrides)
    return ShapeDescriptors(**base)


def test_round_intact_bean_is_peaberry() -> None:
    predicted, confidence, probabilities = classify_shape(
        _shape(eccentricity=0.0, circularity=1.0, solidity=1.0)
    )

    assert predicted == "Peaberry"
    assert confidence == max(probabilities.values())
    assert pytest.approx(sum(probabilities.values()), abs=1e-3) == 1.0


def test_damaged_surface_is_defect() -> None:
    predicted, _, _ = classify_shape(_shape(solidity=0.85, circularity=0.50, eccentricity=0.70))

    assert predicted == "Defect"


def test_regular_intact_oval_is_premium() -> None:
    predicted, _, _ = classify_shape(
        _shape(eccentricity=0.75, circularity=0.90, solidity=0.99)
    )

    assert predicted == "Premium"


def test_scoring_is_deterministic() -> None:
    shape = _shape(eccentricity=0.62, circularity=0.88, solidity=0.96)

    assert score_classes(shape) == score_classes(shape)
    assert classify_shape(shape) == classify_shape(shape)


def test_tally_counts_and_percentages() -> None:
    def bean(index: int, label: str) -> BeanPrediction:
        return BeanPrediction(
            bean_index=index,
            bbox=(0, 0, 10, 10),
            predicted_class=label,  # type: ignore[arg-type]
            confidence=0.9,
            probabilities={"Defect": 0.0, "Peaberry": 0.0, "Premium": 0.0},
            features=FeatureGroups(),
        )

    tally = tally_beans([bean(1, "Premium"), bean(2, "Premium"), bean(3, "Defect")])

    assert tally.total == 3
    assert tally.counts == {"Defect": 1, "Peaberry": 0, "Premium": 2}
    assert tally.percentages == {"Defect": 33.3, "Peaberry": 0.0, "Premium": 66.7}
