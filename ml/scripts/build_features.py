"""Extract 49 CV features for every image in `data/processed/split.csv` into `features.csv`."""

from __future__ import annotations

import argparse
import os


def main() -> None:
    """Run segmentation + feature extraction over `split.csv` and export `data/processed/features.csv`."""
    parser = argparse.ArgumentParser(description="Build features.csv from split.csv.")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(6, (os.cpu_count() or 4) - 1)),
        help="Number of worker processes for batch feature extraction.",
    )
    _ = parser.parse_args()
    raise NotImplementedError("TODO (Track 2): implement batch feature table builder.")


if __name__ == "__main__":
    main()
