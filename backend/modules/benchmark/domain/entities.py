"""Value objects for the benchmark report.

The report is a validated document rather than an aggregate with behaviour, so the
domain entity is a Pydantic value model (allowed by the layering rules: `domain/`
may use Pydantic for value objects, never FastAPI or a database driver).

Its shape is fixed by `BenchmarkReport` in `frontend/src/lib/types.ts`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

BeanClass = Literal["Defect", "Peaberry", "Premium"]


class PerClassMetrics(BaseModel):
    precision: float
    recall: float
    f1: float
    support: int


class BenchmarkModel(BaseModel):
    """One algorithm × one feature representation."""

    name: str
    variant: str
    uses_pca: bool
    n_features: int
    cv_accuracy: float
    val_accuracy: float
    test_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    roc_auc: float
    best_params: dict[str, str | int | float | bool | None]
    confusion_matrix: list[list[int]]
    per_class: dict[str, PerClassMetrics]


class AblationRow(BaseModel):
    group: str
    n_features: int
    best_model: str
    test_accuracy: float
    macro_f1: float


class MdiFeatureImportance(BaseModel):
    feature: str
    group: str
    importance: float


class DatasetSummary(BaseModel):
    name: str
    classes: list[BeanClass]
    total_samples: int
    per_class: dict[str, int]
    split: dict[str, int]


class Winner(BaseModel):
    name: str
    uses_pca: bool
    test_accuracy: float
    macro_f1: float


class BenchmarkReport(BaseModel):
    """The whole benchmark document served to the web dashboard."""

    is_mock: bool
    dataset_summary: DatasetSummary
    winner: Winner
    models: list[BenchmarkModel]
    ablation: list[AblationRow]
    mdi_feature_importance: list[MdiFeatureImportance] = Field(min_length=1)
    note: str | None = None


__all__ = [
    "AblationRow",
    "BenchmarkModel",
    "BenchmarkReport",
    "DatasetSummary",
    "MdiFeatureImportance",
    "PerClassMetrics",
    "Winner",
]
