"""Prepare stratified train/val/test `split.csv` and demo samples from `data/raw/`."""

from __future__ import annotations

import argparse


def main() -> None:
    """Validate raw class images, build 70/15/15 stratified `data/processed/split.csv`, and save samples."""
    parser = argparse.ArgumentParser(description="Create stratified train/val/test split CSV.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional per-class cap.")
    _ = parser.parse_args()
    raise NotImplementedError("TODO (Track 1): implement dataset split preparation.")


if __name__ == "__main__":
    main()
