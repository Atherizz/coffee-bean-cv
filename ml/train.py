"""Train and benchmark 4 classical ML models (All Features vs PCA), Ablation, and MDI Importance."""

from __future__ import annotations


def main() -> None:
    """Train SVM (RBF), Random Forest, KNN, LDA on `data/processed/features.csv`.

    Expected outputs:
        - `ml/artifacts/model_bundle.joblib`: dict with model, scaler, optional pca,
          feature_names, class_names, model_name, uses_pca, is_mock (False).
        - `ml/artifacts/benchmark_report.json`: JSON matching frontend `BenchmarkReport` schema.
    """
    raise NotImplementedError("TODO (Track 3): implement model training, ablation, and evaluation.")


if __name__ == "__main__":
    main()
