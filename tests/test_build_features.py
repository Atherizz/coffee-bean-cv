"""Tests for `ml/scripts/build_features.py`: schema, ordering, determinism, failures."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from ml.config import FEATURE_NAMES
from ml.scripts.build_features import META_COLUMNS, build_feature_table, main

CLASSES = [("defect", "Defect"), ("peaberry", "Peaberry"), ("premium", "Premium")]


def _write_dataset(root: Path, per_class: int = 10) -> pd.DataFrame:
    """Create a small raw dataset plus a split table pointing at it."""
    raw = root / "raw"
    rows: list[dict[str, str]] = []

    for cls_idx, (folder, class_name) in enumerate(CLASSES):
        cls_dir = raw / folder
        cls_dir.mkdir(parents=True)
        for index in range(per_class):
            image = np.full((600, 600, 3), 245, dtype=np.uint8)
            cv2.ellipse(
                image,
                (300, 300),
                (60 + cls_idx * 8, 95 + cls_idx * 5),
                10 + index,
                0,
                360,
                (62 + cls_idx * 10, 92, 118),
                -1,
            )
            cv2.imwrite(str(cls_dir / f"{index:02d}.jpg"), image)

            split = "train" if index < per_class - 4 else "val" if index < per_class - 2 else "test"
            rows.append(
                {"filepath": f"{folder}/{index:02d}.jpg", "class_name": class_name, "split": split}
            )

    split_df = pd.DataFrame(rows)
    split_df.to_csv(root / "split.csv", index=False)
    return split_df


def test_feature_table_matches_the_49_feature_contract(tmp_path: Path) -> None:
    split_df = _write_dataset(tmp_path)

    table, failures = build_feature_table(split_df, raw_dir=tmp_path / "raw", workers=1)

    assert failures.empty
    assert list(table.columns) == META_COLUMNS + list(FEATURE_NAMES)
    assert table.shape == (len(split_df), 52)
    assert not table.isna().any().any()

    values = table[list(FEATURE_NAMES)].to_numpy(dtype=float)
    assert np.isfinite(values).all()
    # `area` is a pixel count, so it must be a positive integer for every bean.
    assert (table["area"] > 0).all()


def test_rows_keep_the_split_csv_order(tmp_path: Path) -> None:
    split_df = _write_dataset(tmp_path)
    shuffled = split_df.sample(frac=1.0, random_state=7).reset_index(drop=True)

    table, _ = build_feature_table(shuffled, raw_dir=tmp_path / "raw", workers=1)

    assert table["filepath"].tolist() == shuffled["filepath"].tolist()


def test_output_is_deterministic_across_runs_and_worker_counts(tmp_path: Path) -> None:
    split_df = _write_dataset(tmp_path, per_class=6)
    raw = tmp_path / "raw"

    first, _ = build_feature_table(split_df, raw_dir=raw, workers=1)
    second, _ = build_feature_table(split_df, raw_dir=raw, workers=1)
    parallel, _ = build_feature_table(split_df, raw_dir=raw, workers=2)

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(first, parallel)


def test_unreadable_image_is_reported_not_dropped(tmp_path: Path) -> None:
    split_df = _write_dataset(tmp_path, per_class=4)
    (tmp_path / "raw" / "defect" / "broken.jpg").write_bytes(b"not-an-image")

    broken = pd.DataFrame(
        [{"filepath": "defect/broken.jpg", "class_name": "Defect", "split": "train"}]
    )
    combined = pd.concat([split_df, broken], ignore_index=True)

    table, failures = build_feature_table(combined, raw_dir=tmp_path / "raw", workers=1)

    assert len(table) == len(split_df)
    assert len(failures) == 1
    assert failures.loc[0, "filepath"] == "defect/broken.jpg"
    assert "gambar tidak dapat dibaca" in failures.loc[0, "error"]


def test_missing_meta_column_is_rejected(tmp_path: Path) -> None:
    split_df = _write_dataset(tmp_path, per_class=2).drop(columns=["split"])

    with pytest.raises(ValueError, match="kolom wajib"):
        build_feature_table(split_df, raw_dir=tmp_path / "raw", workers=1)


def test_cli_refuses_to_write_a_short_table(tmp_path: Path, monkeypatch) -> None:
    split_df = _write_dataset(tmp_path, per_class=4)
    (tmp_path / "raw" / "defect" / "broken.jpg").write_bytes(b"not-an-image")
    pd.concat(
        [
            split_df,
            pd.DataFrame(
                [{"filepath": "defect/broken.jpg", "class_name": "Defect", "split": "train"}]
            ),
        ],
        ignore_index=True,
    ).to_csv(tmp_path / "split.csv", index=False)

    output = tmp_path / "features.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_features",
            "--split-csv",
            str(tmp_path / "split.csv"),
            "--raw-dir",
            str(tmp_path / "raw"),
            "--output-csv",
            str(output),
            "--workers",
            "1",
        ],
    )

    with pytest.raises(SystemExit) as excinfo:
        main()

    assert "gagal diekstraksi" in str(excinfo.value)
    assert not output.exists(), "features.csv tidak boleh ditulis saat ada baris gagal"
    assert (tmp_path / "features_failed.csv").is_file()


def test_cli_writes_the_full_table(tmp_path: Path, monkeypatch) -> None:
    _write_dataset(tmp_path, per_class=4)
    output = tmp_path / "features.csv"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_features",
            "--split-csv",
            str(tmp_path / "split.csv"),
            "--raw-dir",
            str(tmp_path / "raw"),
            "--output-csv",
            str(output),
            "--workers",
            "1",
        ],
    )
    main()

    written = pd.read_csv(output)
    assert list(written.columns) == META_COLUMNS + list(FEATURE_NAMES)
    assert len(written) == len(pd.read_csv(tmp_path / "split.csv"))
