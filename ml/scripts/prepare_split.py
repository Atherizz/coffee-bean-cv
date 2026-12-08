"""Prepare stratified train/val/test `split.csv` and demo samples from `data/raw/`."""

from __future__ import annotations

import argparse
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from ml.config import (
    CLASS_NAMES,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    IMAGE_SIZE,
    RANDOM_STATE,
    SAMPLES_DIR,
)

_IMAGE_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _is_valid_image(img_path: Path) -> bool:
    """Quickly verify an image file is non-empty and has a valid readable image header."""
    try:
        if img_path.stat().st_size == 0:
            return False
        with Image.open(img_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def scan_raw_dataset(
    raw_dir: Path = DATA_RAW_DIR,
    max_per_class: int | None = None,
    seed: int = RANDOM_STATE,
    verify_images: bool = True,
    workers: int = 12,
) -> pd.DataFrame:
    """Scan class folders under `raw_dir`, validate readable images, and return a curated table."""
    raw_path = Path(raw_dir)
    if not raw_path.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_path}")

    class_lookup = {name.lower(): name for name in CLASS_NAMES}
    rows: list[dict[str, str]] = []
    corrupted: list[str] = []

    for sub in sorted(raw_path.iterdir()):
        if not sub.is_dir():
            continue
        canonical = class_lookup.get(sub.name.lower())
        if canonical is None:
            continue

        candidates: list[Path] = []
        for root_str, _, filenames in os.walk(sub):
            root_p = Path(root_str)
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                if Path(fname).suffix.lower() not in _IMAGE_EXTS:
                    continue
                candidates.append(root_p / fname)

        candidates.sort()
        print(f"[{canonical}] Found {len(candidates)} candidate files...", flush=True)

        if max_per_class is not None and len(candidates) > max_per_class and not verify_images:
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(candidates), size=max_per_class, replace=False)
            candidates = [candidates[int(i)] for i in sorted(indices)]

        valid_paths: list[Path] = []
        if not verify_images:
            valid_paths = candidates
        else:
            total_c = len(candidates)
            if total_c > 0:
                results: dict[int, bool] = {}
                with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                    future_map = {
                        pool.submit(_is_valid_image, p): idx for idx, p in enumerate(candidates)
                    }
                    done_count = 0
                    for fut in as_completed(future_map):
                        idx = future_map[fut]
                        results[idx] = bool(fut.result())
                        done_count += 1
                        if done_count % 250 == 0 or done_count == total_c:
                            print(
                                f"  [{canonical}] Verified {done_count}/{total_c} files...",
                                flush=True,
                            )
                for idx, p in enumerate(candidates):
                    if results.get(idx, False):
                        valid_paths.append(p)
                    else:
                        corrupted.append(str(p))

        class_rows = [
            {
                "filepath": p.relative_to(raw_path).as_posix(),
                "class_name": canonical,
            }
            for p in valid_paths
        ]

        if max_per_class is not None and len(class_rows) > max_per_class:
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(class_rows), size=max_per_class, replace=False)
            class_rows = [class_rows[int(i)] for i in sorted(indices)]

        rows.extend(class_rows)

    if corrupted:
        print(f"[WARN] Skipped {len(corrupted)} unreadable image(s): {corrupted[:5]}", flush=True)

    if not rows:
        raise RuntimeError(
            f"No valid images found under {raw_path}. "
            f"Expected folders: {[c.lower() for c in CLASS_NAMES]}"
        )

    return pd.DataFrame(rows)


def build_stratified_split(
    raw_dir: Path = DATA_RAW_DIR,
    max_per_class: int | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = RANDOM_STATE,
    verify_images: bool = True,
    workers: int = 12,
) -> pd.DataFrame:
    """Create a 70/15/15 stratified train/val/test split DataFrame."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0; got {total_ratio:.4f}")

    df = scan_raw_dataset(
        raw_dir=raw_dir,
        max_per_class=max_per_class,
        seed=seed,
        verify_images=verify_images,
        workers=workers,
    )

    n_total = len(df)
    n_val = int(round(n_total * val_ratio))
    n_test = int(round(n_total * test_ratio))
    if n_val > 0 and n_test > 0:
        train_df, temp_df = train_test_split(
            df,
            test_size=(n_val + n_test),
            stratify=df["class_name"],
            random_state=seed,
        )
        val_df, test_df = train_test_split(
            temp_df,
            test_size=n_test,
            stratify=temp_df["class_name"],
            random_state=seed,
        )
    else:
        train_df, temp_df = train_test_split(
            df,
            test_size=round(val_ratio + test_ratio, 6),
            stratify=df["class_name"],
            random_state=seed,
        )
        rel_test = test_ratio / (val_ratio + test_ratio)
        val_df, test_df = train_test_split(
            temp_df,
            test_size=rel_test,
            stratify=temp_df["class_name"],
            random_state=seed,
        )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    split_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    return split_df[["filepath", "class_name", "split"]]


def create_batch_demo_image(
    test_items: list[tuple[str, Path]],
    output_path: Path,
    canvas_size: int = 900,
) -> Path | None:
    """Compose a synthetic multi-bean tray image from real test beans for batch/Watershed demos."""
    from ml.cv.segmentation import segment_single_bean

    if not test_items:
        return None

    canvas = np.full((canvas_size, canvas_size, 3), 245, dtype=np.uint8)
    slots = [
        (220, 230),
        (650, 230),
        (435, 455),
        (230, 675),
        (650, 665),
    ]
    placed = 0
    for idx, (_, img_path) in enumerate(test_items[: len(slots)]):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        seg = segment_single_bean(bgr, size=IMAGE_SIZE)
        x, y, w, h = seg["bbox"]
        if w <= 0 or h <= 0:
            continue

        crop_bgr = seg["roi_bgr"][y : y + h, x : x + w]
        crop_mask = seg["mask"][y : y + h, x : x + w]

        target_max = 220
        scale = min(1.0, target_max / float(max(w, h)))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        bean_patch = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        mask_patch = cv2.resize(crop_mask, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0

        cx, cy = slots[idx]
        x0 = max(0, min(canvas_size - nw, cx - nw // 2))
        y0 = max(0, min(canvas_size - nh, cy - nh // 2))
        roi_slice = canvas[y0 : y0 + nh, x0 : x0 + nw]
        roi_slice[mask_patch] = bean_patch[mask_patch]
        placed += 1

    if placed == 0:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path


def export_demo_samples(
    split_df: pd.DataFrame,
    raw_dir: Path = DATA_RAW_DIR,
    samples_dir: Path = SAMPLES_DIR,
    per_class: int = 1,
) -> list[Path]:
    """Copy representative single-bean test images plus one composite multi-bean sample."""
    raw_path = Path(raw_dir)
    out_dir = Path(samples_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exported: list[Path] = []
    batch_inputs: list[tuple[str, Path]] = []

    test_df = split_df[split_df["split"] == "test"]
    for cls_name in CLASS_NAMES:
        cls_rows = test_df[test_df["class_name"] == cls_name]
        for idx, (_, row) in enumerate(cls_rows.head(per_class).iterrows(), start=1):
            src = raw_path / row["filepath"]
            if not src.is_file():
                continue
            dst = out_dir / f"sample_{cls_name.lower()}_{idx:02d}{src.suffix.lower()}"
            shutil.copy2(src, dst)
            exported.append(dst)
            batch_inputs.append((cls_name, src))

        # Grab one extra bean per class (if available) to make a 5-bean mixed tray demo
        extra = cls_rows.iloc[per_class : per_class + 1]
        for _, row in extra.iterrows():
            src = raw_path / row["filepath"]
            if src.is_file():
                batch_inputs.append((cls_name, src))

    batch_out = create_batch_demo_image(batch_inputs, out_dir / "sample_batch_mixed.jpg")
    if batch_out is not None:
        exported.append(batch_out)

    return exported


def main() -> None:
    """Validate raw class images, build 70/15/15 stratified `split.csv`, and save samples."""
    parser = argparse.ArgumentParser(description="Create stratified train/val/test split CSV.")
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR, help="Raw dataset directory.")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DATA_PROCESSED_DIR / "split.csv",
        help="Output split CSV path.",
    )
    parser.add_argument(
        "--samples-dir", type=Path, default=SAMPLES_DIR, help="Demo samples directory."
    )
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional per-class cap.")
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip per-image header decode verification for faster scans on slow network mounts.",
    )
    parser.add_argument(
        "--workers", type=int, default=12, help="Concurrent file verification threads."
    )
    args = parser.parse_args()

    split_df = build_stratified_split(
        raw_dir=args.raw_dir,
        max_per_class=args.max_per_class,
        verify_images=not args.skip_verify,
        workers=args.workers,
    )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(args.output_csv, index=False)

    exported = export_demo_samples(split_df, raw_dir=args.raw_dir, samples_dir=args.samples_dir)
    print(f"Saved split.csv -> {args.output_csv} ({len(split_df)} rows)")
    print(pd.crosstab(split_df["split"], split_df["class_name"], margins=True))
    print(f"Exported {len(exported)} demo sample(s) -> {args.samples_dir}")


if __name__ == "__main__":
    main()
