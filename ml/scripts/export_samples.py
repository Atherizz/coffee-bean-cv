"""Export the demo images served by `/api/samples` from an existing `split.csv`.

`prepare_split.py` already exports samples, but it re-scans and re-verifies the whole
raw dataset first, which on a Drive mount takes minutes. This script reuses the same
export helper and only needs `split.csv` plus the raw folder, so samples can be
refreshed on any machine that has both.

Writes `sample_<class>_<nn>.jpg` per class into the samples folder. The composite
tray image `sample_batch_mixed.jpg` is also produced by the shared helper, but the
API hides tray images because the application only inspects single beans.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ml.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, SAMPLES_DIR
from ml.scripts.prepare_split import export_demo_samples


def main() -> None:
    """Copy test-split demo images into the samples folder."""
    parser = argparse.ArgumentParser(description="Export demo samples from split.csv.")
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
        "--samples-dir",
        type=Path,
        default=SAMPLES_DIR,
        help="Destination folder served at /samples.",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=1,
        help="How many test images to copy per class.",
    )
    args = parser.parse_args()

    if not args.split_csv.is_file():
        raise SystemExit(f"split.csv tidak ditemukan: {args.split_csv}")
    if not args.raw_dir.is_dir():
        raise SystemExit(f"folder dataset tidak ditemukan: {args.raw_dir}")

    split_df = pd.read_csv(args.split_csv)
    exported = export_demo_samples(
        split_df,
        raw_dir=args.raw_dir,
        samples_dir=args.samples_dir,
        per_class=args.per_class,
    )

    if not exported:
        raise SystemExit(
            "Tidak ada sampel yang terekspor. Pastikan split.csv memuat baris "
            "split == 'test' dan berkas citranya ada di folder dataset."
        )

    print(f"Exported {len(exported)} sample(s) -> {args.samples_dir}")
    for path in exported:
        print(f"  {path.name}")


if __name__ == "__main__":
    main()
