"""Image processing algorithms organized by category."""

from .contours import ContourFilterOptions, find_people
from .detection import detect_people, load_faster_rcnn
from .enhancement import apply_clahe
from .filters import (
    apply_bilateral_filter,
    apply_fastnlmeans_denoising,
    apply_gaussian_blur,
    apply_median_blur,
    BlurMethod,
)
from .morphology import apply_closing, apply_opening, create_morphology_kernel
from .thresholding import (
    apply_adaptive_threshold,
    apply_manual_threshold,
    apply_otsu_threshold,
    combine_thresholds,
    ThresholdMethod,
)

__all__ = [
    # Contours
    "ContourFilterOptions",
    "find_people",
    # Detection
    "detect_people",
    "load_faster_rcnn",
    # Enhancement
    "apply_clahe",
    # Filters
    "apply_bilateral_filter",
    "apply_fastnlmeans_denoising",
    "apply_gaussian_blur",
    "apply_median_blur",
    "BlurMethod",
    # Morphology
    "apply_closing",
    "apply_opening",
    "create_morphology_kernel",
    # Thresholding
    "apply_adaptive_threshold",
    "apply_manual_threshold",
    "apply_otsu_threshold",
    "combine_thresholds",
    "ThresholdMethod",
]

