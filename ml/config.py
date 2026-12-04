"""Shared configuration and data schema contract across CV, ML, and backend modules.

Adjust values here together as a team before starting branch implementations,
since downstream feature extraction, training, inference, and the web frontend
depend on exact class order, image normalization size, and 49-feature naming.
"""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "ml" / "artifacts"
SAMPLES_DIR: Path = ARTIFACTS_DIR / "samples"
MODEL_BUNDLE_PATH: Path = ARTIFACTS_DIR / "model_bundle.joblib"
BENCHMARK_REPORT_PATH: Path = ARTIFACTS_DIR / "benchmark_report.json"

CLASS_NAMES: list[str] = ["Defect", "Peaberry", "Premium"]
IMAGE_SIZE: int = 500
RANDOM_STATE: int = 42

# OpenCV BGR overlay bounding-box colors aligned with frontend CLASS_META hex values
LABEL_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Premium": (94, 197, 34),
    "Peaberry": (11, 158, 245),
    "Defect": (68, 68, 239),
}

GLCM_PROPERTIES: tuple[str, ...] = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
    "ASM",
)
GLCM_ANGLES_DEG: tuple[int, ...] = (0, 45, 90, 135)

COLOR_FEATURE_NAMES: list[str] = [
    "rgb_r_mean", "rgb_g_mean", "rgb_b_mean",
    "rgb_r_std", "rgb_g_std", "rgb_b_std",
    "hsv_h_mean", "hsv_s_mean", "hsv_v_mean",
    "hsv_h_std", "hsv_s_std", "hsv_v_std",
    "lab_l_mean", "lab_a_mean", "lab_b_mean",
    "lab_l_std", "lab_a_std", "lab_b_std",
]

TEXTURE_FEATURE_NAMES: list[str] = [
    f"{prop}_deg{angle}"
    for prop in GLCM_PROPERTIES
    for angle in GLCM_ANGLES_DEG
] + ["gray_mean", "gray_std"]

SHAPE_FEATURE_NAMES: list[str] = [
    "area",
    "perimeter",
    "circularity",
    "eccentricity",
    "solidity",
]

FEATURE_NAMES: list[str] = (
    COLOR_FEATURE_NAMES + TEXTURE_FEATURE_NAMES + SHAPE_FEATURE_NAMES
)
