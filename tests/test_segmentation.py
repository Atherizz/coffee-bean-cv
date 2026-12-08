"""Dedicated Track 1 unit tests covering edge cases in segmentation and split preparation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ml.config import CLASS_NAMES, IMAGE_SIZE
from ml.cv.segmentation import resize_with_white_pad, segment_multi_beans, segment_single_bean
from ml.scripts.prepare_split import build_stratified_split, export_demo_samples


def test_resize_with_white_pad_preserves_aspect_ratio_and_handles_bgra() -> None:
    rect_bgr = np.full((200, 400, 3), (40, 80, 120), dtype=np.uint8)
    padded = resize_with_white_pad(rect_bgr, size=IMAGE_SIZE)

    assert padded.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert padded.dtype == np.uint8
    # Top and bottom bands are pure white padding
    assert np.all(padded[10, 250] == 255)
    assert np.all(padded[490, 250] == 255)
    # Center preserves bean color
    assert np.allclose(padded[250, 250], (40, 80, 120), atol=2)

    # Transparent BGRA pixels should composite onto white rather than black
    bgra = np.zeros((100, 100, 4), dtype=np.uint8)
    bgra[30:70, 30:70] = (50, 70, 90, 255)
    padded_bgra = resize_with_white_pad(bgra, size=IMAGE_SIZE)
    assert np.all(padded_bgra[10, 10] == 255)
    assert np.allclose(padded_bgra[250, 250], (50, 70, 90), atol=2)


def test_segment_single_bean_rejects_specks_and_handles_nonzero_holes() -> None:
    img = np.full((600, 420, 3), (242, 242, 242), dtype=np.uint8)
    # Main centered coffee bean with a small interior glare spot
    cv2.ellipse(img, (210, 300), (75, 110), -12, 0, 360, (55, 85, 110), -1)
    cv2.circle(img, (210, 300), 6, (230, 230, 230), -1)
    # Stray noise speck near corner
    cv2.circle(img, (40, 40), 5, (30, 30, 30), -1)

    res = segment_single_bean(img, size=IMAGE_SIZE)
    mask = res["mask"]

    assert res["roi_bgr"].shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert mask.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert set(np.unique(mask).tolist()) == {0, 255}
    # Corner speck removed; interior hole filled
    assert mask[33, 33] == 0
    assert mask[250, 250] == 255
    x, y, w, h = res["bbox"]
    assert w > 80 and h > 100 and x > 0 and y > 0


def test_segment_multi_beans_separates_touching_beans() -> None:
    canvas = np.full((700, 900, 3), (245, 245, 245), dtype=np.uint8)
    # Two beans slightly touching/overlapping near center, plus a third isolated bean
    cv2.ellipse(canvas, (300, 320), (70, 95), 0, 0, 360, (58, 86, 112), -1)
    cv2.ellipse(canvas, (430, 320), (70, 95), 0, 0, 360, (68, 96, 122), -1)
    cv2.ellipse(canvas, (710, 350), (60, 85), 25, 0, 360, (52, 78, 104), -1)

    res = segment_multi_beans(canvas, min_area=800, bean_size=IMAGE_SIZE, max_dim=1000)
    beans = res["beans"]

    assert len(beans) == 3
    assert [b["bean_index"] for b in beans] == [1, 2, 3]
    for bean in beans:
        assert bean["roi_bgr"].shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
        assert bean["mask"].shape == (IMAGE_SIZE, IMAGE_SIZE)
        assert set(np.unique(bean["mask"]).tolist()) == {0, 255}
        assert int((bean["mask"] == 255).sum()) > 10_000


def test_segment_multi_beans_does_not_oversplit_elongated_bean_with_glare() -> None:
    canvas = np.full((600, 600, 3), (245, 245, 245), dtype=np.uint8)
    # Single elongated pale-yellow bean with a bright interior glare spot
    cv2.ellipse(canvas, (300, 300), (65, 115), -15, 0, 360, (105, 165, 200), -1)
    cv2.circle(canvas, (315, 270), 8, (240, 240, 240), -1)

    res = segment_multi_beans(canvas, min_area=800, bean_size=IMAGE_SIZE, max_dim=1000)
    assert len(res["beans"]) == 1


def test_prepare_split_and_demo_sample_export(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    samples_dir = tmp_path / "samples"

    # Create synthetic class dataset (20 images per class) + an ignored 'longberry' folder
    for cls_idx, folder_name in enumerate(["defect", "peaberry", "premium", "longberry"]):
        cls_dir = raw_dir / folder_name
        cls_dir.mkdir(parents=True)
        for i in range(20):
            img = np.full((300, 300, 3), 245, dtype=np.uint8)
            cv2.ellipse(
                img,
                (150, 150),
                (50 + cls_idx * 3, 75),
                i * 5,
                0,
                360,
                (60 + cls_idx * 10, 85, 110),
                -1,
            )
            cv2.imwrite(str(cls_dir / f"img_{i:02d}.jpg"), img)

    # Also add one corrupted file that should be skipped gracefully
    (raw_dir / "defect" / "corrupt.jpg").write_bytes(b"not-an-image")

    split_df = build_stratified_split(raw_dir=raw_dir)
    assert list(split_df.columns) == ["filepath", "class_name", "split"]
    assert len(split_df) == 60  # 20 x 3 classes; 'longberry' and 'corrupt.jpg' excluded
    assert set(split_df["class_name"].unique()) == set(CLASS_NAMES)
    assert set(split_df["split"].unique()) == {"train", "val", "test"}

    # 70 / 15 / 15 on 60 samples -> 42 train, 9 val, 9 test (3 per class in val & test)
    assert (split_df["split"] == "train").sum() == 42
    assert (split_df["split"] == "val").sum() == 9
    assert (split_df["split"] == "test").sum() == 9

    exported = export_demo_samples(split_df, raw_dir=raw_dir, samples_dir=samples_dir, per_class=1)
    assert len(exported) == 4  # 3 single-bean samples + 1 composite sample_batch_mixed.jpg
    for p in exported:
        assert p.is_file()
        loaded = cv2.imread(str(p))
        assert loaded is not None and loaded.size > 0
