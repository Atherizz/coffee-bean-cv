"""Provisional classification rules: pure arithmetic over contour descriptors.

Stand-in until Track 2 (49 features) and Track 3 (trained model) land, so every
response built here is stamped `is_mock`. Thresholds follow the class definitions
in the project brief: Defect loses solidity/circularity to surface damage,
Peaberry is the round single bean, Premium the regular intact oval.
"""

from __future__ import annotations

import math

from .entities import CLASS_NAMES, BeanClass, ShapeDescriptors

DEFECT_SOLIDITY_FLOOR: float = 0.93
DEFECT_CIRCULARITY_FLOOR: float = 0.60
PEABERRY_ECCENTRICITY_CEIL: float = 0.60
PEABERRY_CIRCULARITY_FLOOR: float = 0.80
PREMIUM_ECCENTRICITY_FLOOR: float = 0.50
PREMIUM_SOLIDITY_FLOOR: float = 0.93

# Softmax temperature: higher spreads the three scores further apart.
_SCORE_TEMPERATURE: float = 1.6


def score_classes(shape: ShapeDescriptors) -> dict[str, float]:
    """Return one unbounded score per class; higher means a better match."""
    defect = (
        max(0.0, DEFECT_SOLIDITY_FLOOR - shape.solidity) / 0.10
        + max(0.0, DEFECT_CIRCULARITY_FLOOR - shape.circularity) / 0.20
    )
    peaberry = (
        max(0.0, PEABERRY_ECCENTRICITY_CEIL - shape.eccentricity) / 0.20
        + max(0.0, shape.circularity - PEABERRY_CIRCULARITY_FLOOR) / 0.20
    )
    premium = (
        max(0.0, shape.eccentricity - PREMIUM_ECCENTRICITY_FLOOR) / 0.30
        + max(0.0, shape.solidity - PREMIUM_SOLIDITY_FLOOR) / 0.05
    )
    return {"Defect": defect, "Peaberry": peaberry, "Premium": premium}


def probabilities_from_scores(scores: dict[str, float]) -> dict[str, float]:
    """Convert scores into a probability distribution summing to 1.0."""
    peak = max(scores.values())
    shifted = {
        name: math.exp((value - peak) / _SCORE_TEMPERATURE) for name, value in scores.items()
    }
    total = sum(shifted.values()) or 1.0
    return {name: round(shifted[name] / total, 4) for name in CLASS_NAMES}


def decide(probabilities: dict[str, float]) -> tuple[BeanClass, float]:
    """Pick the most probable class and its confidence."""
    predicted = max(probabilities, key=lambda name: probabilities[name])
    return predicted, float(probabilities[predicted])  # type: ignore[return-value]


def classify_shape(shape: ShapeDescriptors) -> tuple[BeanClass, float, dict[str, float]]:
    """Classify one bean from its contour geometry alone."""
    probabilities = probabilities_from_scores(score_classes(shape))
    predicted, confidence = decide(probabilities)
    return predicted, confidence, probabilities
