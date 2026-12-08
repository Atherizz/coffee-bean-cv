"""Inspection domain value objects.

No NumPy, OpenCV, SQLAlchemy, or FastAPI here: everything below is plain data so
the rules can be unit-tested without an image or a database.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

BeanClass = Literal["Defect", "Peaberry", "Premium"]
InspectMode = Literal["single", "batch"]
UsedMode = Literal["single", "batch"]

CLASS_NAMES: tuple[BeanClass, ...] = ("Defect", "Peaberry", "Premium")

ALLOWED_INSPECT_MODES: tuple[str, ...] = ("single", "batch")
ALLOWED_IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)


@dataclass(frozen=True)
class ShapeDescriptors:
    """Contour geometry of one segmented bean."""

    area: float
    perimeter: float
    circularity: float
    eccentricity: float
    solidity: float


@dataclass(frozen=True)
class FeatureGroups:
    """The 49-feature vector split into its three domains."""

    color: dict[str, float] = field(default_factory=dict)
    texture: dict[str, float] = field(default_factory=dict)
    shape: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class BeanPrediction:
    """One classified bean inside an inspection."""

    bean_index: int
    bbox: tuple[int, int, int, int]
    predicted_class: BeanClass
    confidence: float
    probabilities: dict[str, float]
    features: FeatureGroups


@dataclass(frozen=True)
class ClassTally:
    """Counts and percentages of predicted classes across all beans."""

    counts: dict[str, int]
    percentages: dict[str, float]
    total: int


@dataclass(frozen=True)
class InspectionOutcome:
    """Result of running segmentation + classification on one image."""

    mode_used: UsedMode
    model_name: str
    is_mock: bool
    inference_ms: float
    beans: list[BeanPrediction]


@dataclass(frozen=True)
class VisualPaths:
    """Relative storage paths of the four pipeline stage images."""

    original_path: str
    lab_path: str
    mask_path: str
    overlay_path: str


@dataclass(frozen=True)
class InspectionRecord:
    """A persisted inspection, complete with beans and visual paths."""

    id: int
    created_at: str
    filename: str
    mode_requested: InspectMode
    mode_used: UsedMode
    model_name: str
    is_mock: bool
    inference_ms: float
    beans: list[BeanPrediction]
    visuals: VisualPaths

    @property
    def tally(self) -> ClassTally:
        return tally_beans(self.beans)


@dataclass(frozen=True)
class InspectionSummary:
    """One row of the history table."""

    id: int
    created_at: str
    filename: str
    mode_requested: InspectMode
    mode_used: UsedMode
    total_beans: int
    defect_count: int
    peaberry_count: int
    premium_count: int
    model_name: str
    inference_ms: float
    overlay_path: str | None


@dataclass(frozen=True)
class SampleImage:
    """A demo image bundled under `ml/artifacts/samples/`."""

    id: str
    name: str
    filename: str
    mode_hint: InspectMode | None = None
    description: str | None = None
    expected_class: str | None = None


def tally_beans(beans: list[BeanPrediction]) -> ClassTally:
    """Count predictions per class and convert them to one-decimal percentages."""
    counts = {name: 0 for name in CLASS_NAMES}
    for bean in beans:
        counts[bean.predicted_class] = counts.get(bean.predicted_class, 0) + 1
    total = len(beans)
    divisor = total or 1
    percentages = {name: round(counts[name] * 100.0 / divisor, 1) for name in CLASS_NAMES}
    return ClassTally(counts=counts, percentages=percentages, total=total)
