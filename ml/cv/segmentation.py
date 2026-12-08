"""Classical computer vision segmentation for single-bean and multi-bean coffee inspection.

Implements:
    - Aspect-preserving white-padded ROI normalization (Septiarini et al., 2024)
    - Single-bean CIE L*a*b* + K-means (K=2) + morphological filtering
    - Multi-bean separation via Distance Transform + local peak markers + Watershed
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.feature import peak_local_max

from ml.config import IMAGE_SIZE, RANDOM_STATE

_WHITE_BGR: tuple[int, int, int] = (255, 255, 255)


def _ensure_bgr_uint8(image: np.ndarray) -> np.ndarray:
    """Validate an image array and normalize grayscale/BGRA inputs to 3-channel BGR uint8."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")

    arr = image
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(arr.max()) <= 1.0:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        # Composite transparent regions onto white studio backdrop instead of black
        bgr = arr[:, :, :3].astype(np.float32)
        alpha = (arr[:, :, 3:4].astype(np.float32)) / 255.0
        composited = bgr * alpha + 255.0 * (1.0 - alpha)
        return np.clip(composited, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr.copy()

    raise ValueError(f"Unsupported image shape: {arr.shape}")


def _resize_with_pad(
    image: np.ndarray,
    size: int,
    pad_value: int | tuple[int, int, int],
    interpolation: int | None = None,
) -> np.ndarray:
    """Resize 2D or 3D image keeping aspect ratio and center-pad into a square `(size, size)` canvas."""
    if size <= 0:
        raise ValueError(f"Target size must be positive; got {size}.")

    h, w = image.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Input image has zero height or width.")

    scale = min(size / float(w), size / float(h))
    new_w = max(1, min(size, int(round(w * scale))))
    new_h = max(1, min(size, int(round(h * scale))))

    interp = interpolation
    if interp is None:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    if image.ndim == 2:
        canvas = np.full((size, size), int(pad_value), dtype=np.uint8)
    else:
        canvas = np.full((size, size, image.shape[2]), pad_value, dtype=np.uint8)

    y_off = (size - new_h) // 2
    x_off = (size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def _kmeans_lab_foreground(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Segment foreground coffee beans from bright studio background in CIE L*a*b* via K-means (K=2).

    Returns:
        Tuple of `(fg_mask, lab_vis_bgr)` where `fg_mask` is `(H, W)` uint8 in `{0, 255}`.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]

    pixels = lab.reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(RANDOM_STATE)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels_flat, centers = cv2.kmeans(
        pixels,
        2,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    labels = labels_flat.reshape(h, w)

    # Select foreground cluster deterministically:
    # 1) Prefer the cluster with significantly lower outer-border occupancy.
    # 2) Break ties using lower CIE L* lightness (darker bean vs bright background).
    border = max(3, min(h, w) // 25)
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:border, :] = True
    border_mask[-border:, :] = True
    border_mask[:, :border] = True
    border_mask[:, -border:] = True

    border_labels = labels[border_mask]
    border_frac_0 = float(np.mean(border_labels == 0))
    border_frac_1 = float(np.mean(border_labels == 1))

    if abs(border_frac_0 - border_frac_1) >= 0.05:
        fg_cluster = 0 if border_frac_0 < border_frac_1 else 1
    else:
        fg_cluster = 0 if float(centers[0, 0]) <= float(centers[1, 0]) else 1

    fg_mask = np.where(labels == fg_cluster, 255, 0).astype(np.uint8)
    return fg_mask, lab


def _keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Retain only the largest connected foreground component in a binary `{0, 255}` mask."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(mask, dtype=np.uint8)

    # Label 0 is background; pick foreground label >= 1 with maximum pixel area.
    fg_areas = stats[1:, cv2.CC_STAT_AREA]
    best_label = 1 + int(np.argmax(fg_areas))
    return np.where(labels == best_label, 255, 0).astype(np.uint8)


def _fill_small_holes(mask: np.ndarray, max_hole_area: int) -> np.ndarray:
    """Fill small interior background pinholes inside foreground masks without bridging inter-bean gaps."""
    inv = cv2.bitwise_not(mask)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    filled = mask.copy()
    h, w = mask.shape[:2]
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        touches_border = x == 0 or y == 0 or (x + bw) >= w or (y + bh) >= h
        if not touches_border and area <= max_hole_area:
            filled[labels == label_id] = 255
    return filled


def _find_watershed_seeds(
    fg_mask: np.ndarray,
    min_area: int,
) -> list[tuple[int, int]]:
    """Locate foreground bean peak coordinates `(row, col)` using Distance Transform."""
    dist = cv2.distanceTransform(fg_mask, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist, (9, 9), 0)

    num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    seeds: list[tuple[int, int]] = []

    for comp_id in range(1, num_cc):
        area = int(cc_stats[comp_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        comp_mask = cc_labels == comp_id
        comp_max = float(dist_smooth[comp_mask].max())
        if comp_max <= 0.0:
            continue

        # Enforce >1x bean radius peak spacing so elongated single beans are not split in two
        min_dist = max(24, int(round(1.15 * comp_max)))
        thresh_abs = max(5.0, 0.40 * comp_max)
        coords = peak_local_max(
            dist_smooth,
            min_distance=min_dist,
            threshold_abs=thresh_abs,
            labels=comp_mask.astype(np.int32),
            exclude_border=False,
        )

        if len(coords) == 0:
            # Guarantee at least one seed for every valid foreground component.
            masked_dist = np.where(comp_mask, dist_smooth, -1.0)
            r, c = np.unravel_index(int(np.argmax(masked_dist)), dist_smooth.shape)
            seeds.append((int(r), int(c)))
        else:
            for r, c in coords:
                seeds.append((int(r), int(c)))

    return seeds


def resize_with_white_pad(image_bgr: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize BGR image preserving aspect ratio and pad to `(size, size, 3)` uint8."""
    bgr = _ensure_bgr_uint8(image_bgr)
    return _resize_with_pad(bgr, size=size, pad_value=_WHITE_BGR)


def segment_single_bean(image_bgr: np.ndarray, size: int = IMAGE_SIZE) -> dict[str, Any]:
    """Segment one coffee bean using CIE L*a*b* + K-means (K=2) + morphology."""
    roi_bgr = resize_with_white_pad(image_bgr, size=size)
    raw_mask, lab_vis_bgr = _kmeans_lab_foreground(roi_bgr)

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, close_k)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, open_k)
    cleaned = _keep_largest_component(cleaned)
    cleaned = cv2.dilate(cleaned, dilate_k, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros((size, size), dtype=np.uint8)
    largest_contour: np.ndarray | None = None
    bbox: list[int] = [0, 0, 0, 0]

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
        x, y, w, h = cv2.boundingRect(largest_contour)
        bbox = [int(x), int(y), int(w), int(h)]

    # Build clean isolated visualization: fade background slightly and outline contour + bbox
    faded_bg = (roi_bgr.astype(np.float32) * 0.25 + 255.0 * 0.75).astype(np.uint8)
    mask_overlay_bgr = np.where(mask[:, :, None] > 0, roi_bgr, faded_bg)
    if largest_contour is not None:
        cv2.drawContours(mask_overlay_bgr, [largest_contour], -1, (94, 197, 34), 2)
        x, y, w, h = bbox
        cv2.rectangle(mask_overlay_bgr, (x, y), (x + w, y + h), (11, 158, 245), 2)

    return {
        "roi_bgr": roi_bgr,
        "mask": mask,
        "lab_vis_bgr": lab_vis_bgr,
        "mask_overlay_bgr": mask_overlay_bgr,
        "bbox": bbox,
        "contour": largest_contour,
    }


def segment_multi_beans(
    image_bgr: np.ndarray,
    min_area: int = 800,
    bean_size: int = IMAGE_SIZE,
    max_dim: int = 1000,
) -> dict[str, Any]:
    """Segment multiple (potentially touching) coffee beans using Distance-Transform + Watershed."""
    orig_bgr = _ensure_bgr_uint8(image_bgr)
    orig_h, orig_w = orig_bgr.shape[:2]

    scale_to_work = min(1.0, float(max_dim) / float(max(orig_h, orig_w)))
    if scale_to_work < 1.0:
        work_w = max(1, int(round(orig_w * scale_to_work)))
        work_h = max(1, int(round(orig_h * scale_to_work)))
        work_bgr = cv2.resize(orig_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_bgr = orig_bgr.copy()
        work_h, work_w = orig_h, orig_w

    raw_mask, lab_vis_bgr = _kmeans_lab_foreground(work_bgr)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, close_k)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, open_k)
    fg_mask = _fill_small_holes(fg_mask, max_hole_area=max(300, min_area // 2))

    # Remove tiny background specks below min_area // 4 before distance transform
    num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    speck_thresh = max(64, min_area // 4)
    filtered_fg = np.zeros_like(fg_mask, dtype=np.uint8)
    for comp_id in range(1, num_cc):
        if int(cc_stats[comp_id, cv2.CC_STAT_AREA]) >= speck_thresh:
            filtered_fg[cc_labels == comp_id] = 255
    fg_mask = filtered_fg

    seeds = _find_watershed_seeds(fg_mask, min_area=min_area)
    if not seeds:
        empty_vis = np.zeros_like(work_bgr, dtype=np.uint8)
        return {
            "beans": [],
            "work_bgr": work_bgr,
            "scale_to_work": float(scale_to_work),
            "mask_full_bgr": empty_vis,
            "lab_vis_bgr": lab_vis_bgr,
        }

    # Build marker map: background=1, unknown=0, bean seeds=2, 3, ...
    sure_bg = cv2.dilate(fg_mask, np.ones((3, 3), dtype=np.uint8), iterations=3)
    markers = np.zeros((work_h, work_w), dtype=np.int32)
    markers[sure_bg == 0] = 1

    seed_k = np.ones((3, 3), dtype=np.uint8)
    for idx, (r, c) in enumerate(seeds, start=2):
        seed_patch = np.zeros((work_h, work_w), dtype=np.uint8)
        seed_patch[r, c] = 255
        seed_patch = cv2.dilate(seed_patch, seed_k, iterations=1)
        markers[(seed_patch > 0) & (fg_mask > 0)] = idx

    ws_markers = cv2.watershed(work_bgr.copy(), markers)

    # Extract each separated bean instance
    raw_beans: list[dict[str, Any]] = []
    for label_id in range(2, len(seeds) + 2):
        inst_mask = np.where((ws_markers == label_id) & (fg_mask > 0), 255, 0).astype(np.uint8)
        if int((inst_mask == 255).sum()) < min_area:
            continue

        contours, _ = cv2.findContours(inst_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < min_area:
            continue

        # Solidify interior holes caused by seed borders
        solid_mask = np.zeros_like(inst_mask, dtype=np.uint8)
        cv2.drawContours(solid_mask, [largest], -1, 255, thickness=cv2.FILLED)

        wx, wy, ww, wh = cv2.boundingRect(largest)
        pad = max(4, int(round(0.05 * max(ww, wh))))
        x0 = max(0, wx - pad)
        y0 = max(0, wy - pad)
        x1 = min(work_w, wx + ww + pad)
        y1 = min(work_h, wy + wh + pad)

        crop_bgr = work_bgr[y0:y1, x0:x1].copy()
        crop_mask = solid_mask[y0:y1, x0:x1].copy()
        crop_fg = fg_mask[y0:y1, x0:x1]

        # Mask out neighboring touching beans inside crop bbox so ROI stays isolated
        other_beans = (crop_fg > 0) & (crop_mask == 0)
        crop_bgr[other_beans] = _WHITE_BGR

        roi_bgr = _resize_with_pad(crop_bgr, size=bean_size, pad_value=_WHITE_BGR)
        roi_mask = _resize_with_pad(
            crop_mask,
            size=bean_size,
            pad_value=0,
            interpolation=cv2.INTER_NEAREST,
        )

        # Map work_bgr bbox back to original image coordinates
        ox = max(0, int(round(wx / scale_to_work)))
        oy = max(0, int(round(wy / scale_to_work)))
        ow = max(1, min(orig_w - ox, int(round(ww / scale_to_work))))
        oh = max(1, min(orig_h - oy, int(round(wh / scale_to_work))))

        raw_beans.append(
            {
                "work_bbox": [wx, wy, ww, wh],
                "bbox": [ox, oy, ow, oh],
                "roi_bgr": roi_bgr,
                "mask": roi_mask,
            }
        )

    # Sort deterministically by row band then X coordinate
    raw_beans.sort(key=lambda item: (item["bbox"][1] // 60, item["bbox"][0]))

    mask_full_bgr = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
    mask_full_bgr[ws_markers == -1] = (68, 68, 239)

    beans: list[dict[str, Any]] = []
    for bean_idx, item in enumerate(raw_beans, start=1):
        wx, wy, ww, wh = item["work_bbox"]
        cv2.rectangle(mask_full_bgr, (wx, wy), (wx + ww, wy + wh), (94, 197, 34), 2)
        cv2.putText(
            mask_full_bgr,
            f"#{bean_idx}",
            (wx, max(16, wy - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (11, 158, 245),
            2,
            cv2.LINE_AA,
        )
        beans.append(
            {
                "bean_index": bean_idx,
                "bbox": item["bbox"],
                "roi_bgr": item["roi_bgr"],
                "mask": item["mask"],
            }
        )

    return {
        "beans": beans,
        "work_bgr": work_bgr,
        "scale_to_work": float(scale_to_work),
        "mask_full_bgr": mask_full_bgr,
        "lab_vis_bgr": lab_vis_bgr,
    }
