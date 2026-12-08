"""Build `features.csv` from `split.csv` by segmenting each image and extracting 49 features.

Mirrors the logic of `ml/notebooks/02_jia_features_and_pca.ipynb`, but runnable from
the command line so the table can be rebuilt without opening Colab. The output has
`filepath`, `class_name`, `split` followed by the 49 names in `FEATURE_NAMES` order.

Owned by Track 2 (Jia) per AGENTS.md; implemented here so the pipeline is
reproducible. Any change to `ml/cv/segmentation.py` or `ml/cv/features.py` changes
the output, so rerun this rather than editing the CSV by hand.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import pandas as pd

from ml.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, FEATURE_NAMES, IMAGE_SIZE

META_COLUMNS: list[str] = ["filepath", "class_name", "split"]


def _extract_one(task: tuple[str, str, str, str]) -> dict[str, object]:
    """Segment one image and return its meta columns plus the 49 features.

    Runs in a worker process, so it imports lazily and takes only plain values.
    """
    from ml.cv.features import extract_features
    from ml.cv.segmentation import segment_single_bean

    filepath, class_name, split, raw_dir = task
    image = cv2.imread(str(Path(raw_dir) / filepath))
    if image is None:
        raise ValueError(f"gambar tidak dapat dibaca: {filepath}")

    segmentation = segment_single_bean(image, size=IMAGE_SIZE)
    features = extract_features(segmentation["roi_bgr"], segmentation["mask"])

    return {"filepath": filepath, "class_name": class_name, "split": split, **features}


def build_feature_table(
    split_df: pd.DataFrame,
    raw_dir: Path = DATA_RAW_DIR,
    workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return `(feature_table, failures)` for every row in `split_df`.

    `feature_table` is ordered exactly like `split_df` and has 52 columns. A row
    that fails is reported in `failures` instead of being dropped silently.
    """
    missing = [column for column in META_COLUMNS if column not in split_df.columns]
    if missing:
        raise ValueError(f"split.csv tidak punya kolom wajib: {missing}")

    tasks = [
        (str(row.filepath), str(row.class_name), str(row.split), str(raw_dir))
        for row in split_df.itertuples(index=False)
    ]

    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []

    if workers <= 1:
        for task in tasks:
            try:
                rows.append(_extract_one(task))
            except Exception as exc:
                failures.append(_failure(task, exc))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_extract_one, task): task for task in tasks}
            for done, future in enumerate(as_completed(futures), start=1):
                task = futures[future]
                try:
                    rows.append(future.result())
                except Exception as exc:
                    failures.append(_failure(task, exc))
                if done % 250 == 0 or done == len(tasks):
                    print(f"  extracted {done}/{len(tasks)}", flush=True)

    # `as_completed` yields out of order; restore the split.csv ordering so the
    # CSV is byte-identical between runs.
    order = {str(row.filepath): index for index, row in enumerate(split_df.itertuples())}
    rows.sort(key=lambda row: order[str(row["filepath"])])

    columns = META_COLUMNS + list(FEATURE_NAMES)
    table = pd.DataFrame(rows, columns=columns)
    return table, pd.DataFrame(failures, columns=[*META_COLUMNS, "error"])


def _failure(task: tuple[str, str, str, str], exc: Exception) -> dict[str, str]:
    filepath, class_name, split, _ = task
    return {
        "filepath": filepath,
        "class_name": class_name,
        "split": split,
        "error": f"{type(exc).__name__}: {exc}",
    }


def main() -> None:
    """Run segmentation + feature extraction over `split.csv` and export `features.csv`."""
    parser = argparse.ArgumentParser(description="Build features.csv from split.csv.")
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=DATA_PROCESSED_DIR / "split.csv",
        help="Input split table produced by prepare_split.py.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DATA_RAW_DIR,
        help="Root folder the filepath column is relative to.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DATA_PROCESSED_DIR / "features.csv",
        help="Destination for the 52-column feature table.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(6, (os.cpu_count() or 4) - 1)),
        help="Number of worker processes for batch feature extraction.",
    )
    args = parser.parse_args()

    if not args.split_csv.is_file():
        raise SystemExit(f"split.csv tidak ditemukan: {args.split_csv}")

    split_df = pd.read_csv(args.split_csv)
    print(f"split.csv: {len(split_df)} baris | raw: {args.raw_dir} | workers: {args.workers}")

    table, failures = build_feature_table(
        split_df, raw_dir=args.raw_dir, workers=args.workers
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    if not failures.empty:
        failed_path = args.output_csv.parent / "features_failed.csv"
        failures.to_csv(failed_path, index=False)
        raise SystemExit(
            f"{len(failures)} dari {len(split_df)} gambar gagal diekstraksi; "
            f"detail di {failed_path}. features.csv tidak ditulis agar tabel tidak "
            f"kehilangan baris tanpa disadari."
        )

    table.to_csv(args.output_csv, index=False)

    print(f"Saved features.csv -> {args.output_csv}")
    print(f"  baris : {len(table)}")
    print(f"  kolom : {len(table.columns)} ({len(META_COLUMNS)} meta + {len(FEATURE_NAMES)} fitur)")
    print(table.groupby("split").size().to_string())


if __name__ == "__main__":
    main()
