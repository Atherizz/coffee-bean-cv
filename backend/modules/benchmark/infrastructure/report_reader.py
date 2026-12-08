"""Read `ml/artifacts/benchmark_report.json`, with a placeholder fallback.

The real file is produced by Track 3 (`ml/train.py`). Until it exists the endpoint
must still answer, otherwise the Benchmark page dies before the model is trained.
The fallback is explicitly labelled `is_mock: true` and carries a `note`, so the
UI shows its mock banner instead of presenting invented numbers as measurements.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from ml.config import (
    COLOR_FEATURE_NAMES,
    FEATURE_NAMES,
    SHAPE_FEATURE_NAMES,
    TEXTURE_FEATURE_NAMES,
)

from ..domain.entities import (
    AblationRow,
    BenchmarkModel,
    BenchmarkReport,
    DatasetSummary,
    MdiFeatureImportance,
    PerClassMetrics,
    Winner,
)

logger = logging.getLogger(__name__)

# Verified split totals from `01_savero_data_and_segmentation.ipynb` (Cell 3).
DATASET_TOTAL = 3616
PER_CLASS = {"Defect": 1216, "Peaberry": 1200, "Premium": 1200}
SPLIT_COUNTS = {"train": 2532, "val": 542, "test": 542}
TEST_SUPPORT = {"Defect": 182, "Peaberry": 180, "Premium": 180}

# (name, params, {variant: (cv, val, test, roc)})
_ALGORITHMS: tuple[tuple[str, dict[str, str | int | float | bool], dict[str, tuple]], ...] = (
    (
        "SVM (RBF)",
        {"C": 10, "gamma": "scale", "kernel": "rbf"},
        {"All Features": (0.948, 0.956, 0.962, 0.990), "PCA": (0.933, 0.941, 0.945, 0.984)},
    ),
    (
        "Random Forest",
        {"n_estimators": 300, "max_depth": None, "criterion": "gini"},
        {"All Features": (0.939, 0.948, 0.951, 0.988), "PCA": (0.921, 0.930, 0.933, 0.980)},
    ),
    (
        "KNN",
        {"n_neighbors": 5, "weights": "distance", "metric": "minkowski"},
        {"All Features": (0.902, 0.912, 0.914, 0.968), "PCA": (0.881, 0.889, 0.892, 0.958)},
    ),
    (
        "LDA",
        {"solver": "svd"},
        {"All Features": (0.874, 0.883, 0.885, 0.955), "PCA": (0.868, 0.876, 0.879, 0.951)},
    ),
)


def read_report(path: Path) -> BenchmarkReport | None:
    """Load and validate the trained report, or return `None` when unusable."""
    report_path = Path(path)
    if not report_path.is_file():
        return None
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        return BenchmarkReport.model_validate(payload)
    except (json.JSONDecodeError, OSError, ValueError) as exc:
        logger.warning("benchmark_report.json tidak terbaca: %s", exc)
        return None


def placeholder_report() -> BenchmarkReport:
    """Build a schema-complete stand-in report for the pre-training period."""
    models: list[BenchmarkModel] = []
    for name, params, variants in _ALGORITHMS:
        for variant, (cv_accuracy, val_accuracy, test_accuracy, roc_auc) in variants.items():
            uses_pca = variant == "PCA"
            macro_f1 = round(test_accuracy - 0.004, 4)
            models.append(
                BenchmarkModel(
                    name=name,
                    variant=variant,
                    uses_pca=uses_pca,
                    n_features=12 if uses_pca else len(FEATURE_NAMES),
                    cv_accuracy=cv_accuracy,
                    val_accuracy=val_accuracy,
                    test_accuracy=test_accuracy,
                    macro_precision=round(test_accuracy - 0.003, 4),
                    macro_recall=round(test_accuracy - 0.002, 4),
                    macro_f1=macro_f1,
                    roc_auc=roc_auc,
                    best_params=params,
                    confusion_matrix=_confusion_matrix(test_accuracy),
                    per_class={
                        cls: PerClassMetrics(
                            precision=round(test_accuracy - 0.004, 4),
                            recall=round(test_accuracy - 0.002, 4),
                            f1=macro_f1,
                            support=TEST_SUPPORT[cls],
                        )
                        for cls in PER_CLASS
                    },
                )
            )

    winner_model = max(models, key=lambda model: model.val_accuracy)

    ablation_groups = (
        ("All Combined", len(FEATURE_NAMES)),
        ("Texture Only", len(TEXTURE_FEATURE_NAMES)),
        ("Color Only", len(COLOR_FEATURE_NAMES)),
        ("Shape Only", len(SHAPE_FEATURE_NAMES)),
    )
    ablation = [
        AblationRow(
            group=group,
            n_features=count,
            best_model=winner_model.name,
            test_accuracy=round(0.962 - 0.05 * index, 4),
            macro_f1=round(0.958 - 0.05 * index, 4),
        )
        for index, (group, count) in enumerate(ablation_groups)
    ]

    weights = {
        **{name: 1.6 for name in COLOR_FEATURE_NAMES},
        **{name: 1.0 for name in TEXTURE_FEATURE_NAMES},
        **{name: 2.2 for name in SHAPE_FEATURE_NAMES},
    }
    total_weight = sum(weights.values())
    mdi = [
        MdiFeatureImportance(
            feature=name,
            group=_feature_group(name),
            importance=round(weights[name] / total_weight, 5),
        )
        for name in FEATURE_NAMES
    ]

    return BenchmarkReport(
        is_mock=True,
        note=(
            "Placeholder: metrik belum diukur. Digantikan ml/artifacts/benchmark_report.json "
            "hasil Track 3."
        ),
        dataset_summary=DatasetSummary(
            name="USK-Coffee (3 Kelas Terpilih)",
            classes=list(PER_CLASS.keys()),  # type: ignore[arg-type]
            total_samples=DATASET_TOTAL,
            per_class=PER_CLASS,
            split=SPLIT_COUNTS,
        ),
        winner=Winner(
            name=f"{winner_model.name} + {winner_model.variant}",
            uses_pca=winner_model.uses_pca,
            test_accuracy=winner_model.test_accuracy,
            macro_f1=winner_model.macro_f1,
        ),
        models=models,
        ablation=ablation,
        mdi_feature_importance=mdi,
    )


def _feature_group(name: str) -> str:
    if name in COLOR_FEATURE_NAMES:
        return "Color"
    if name in TEXTURE_FEATURE_NAMES:
        return "Texture"
    return "Shape"


def _confusion_matrix(accuracy: float) -> list[list[int]]:
    """Build a 3x3 matrix whose diagonal matches `accuracy` for each class."""
    matrix = [[0, 0, 0] for _ in range(3)]
    for row, cls in enumerate(PER_CLASS):
        total = TEST_SUPPORT[cls]
        correct = int(round(total * accuracy))
        wrong = total - correct
        matrix[row][row] = correct
        for offset in (1, 2):
            column = (row + offset) % 3
            matrix[row][column] = wrong // 2 + (wrong % 2 if offset == 1 else 0)
    return matrix


__all__ = ["placeholder_report", "read_report"]
