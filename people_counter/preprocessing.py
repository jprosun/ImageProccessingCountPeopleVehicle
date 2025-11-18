"""Image preprocessing helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .algorithms.enhancement import apply_clahe
from .algorithms.filters import apply_filter


def convert_bgr_to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to grayscale manually using ITU-R BT.601 standard weights.
    
    Formula: Gray = 0.114*B + 0.587*G + 0.299*R
    This matches OpenCV's cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) behavior.
    
    Args:
        image: Input BGR image (H, W, 3) with values in range [0, 255]
    
    Returns:
        Grayscale image (H, W) with values in range [0, 255]
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Input image must be BGR format (H, W, 3)")
    
    # Extract B, G, R channels
    b = image[:, :, 0].astype(np.float32)
    g = image[:, :, 1].astype(np.float32)
    r = image[:, :, 2].astype(np.float32)
    
    # Apply ITU-R BT.601 standard weights
    # These weights reflect human eye sensitivity to different colors
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    
    # Clip values to valid range and convert back to uint8
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    
    return gray


@dataclass
class PreprocessOptions:
    """Configurable options for preprocessing."""

    use_clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8

    blur_method: str = "gaussian"  # gaussian | median | bilateral | fastnlmeans | none
    blur_ksize: int = 5  # must be odd for gaussian/median
    bilateral_d: int = 9
    bilateral_sigma_color: int = 75
    bilateral_sigma_space: int = 75
    nlm_h: int = 10
    nlm_template_size: int = 7
    nlm_search_size: int = 21


@dataclass
class PreprocessResult:
    """Container for preprocessing outputs."""

    gray: np.ndarray
    clahe: Optional[np.ndarray]
    filtered: np.ndarray
    options: PreprocessOptions


def preprocess_image(
    image: np.ndarray, options: Optional[PreprocessOptions] = None
) -> PreprocessResult:
    """Convert to grayscale and apply configurable filters to reduce noise."""
    if options is None:
        options = PreprocessOptions()

    gray = convert_bgr_to_grayscale(image)
    enhanced = None
    working = gray

    if options.use_clahe:
        enhanced = apply_clahe(
            gray,
            clip_limit=options.clahe_clip_limit,
            grid_size=options.clahe_grid_size,
        )
        working = enhanced

    blurred = apply_filter(
        working,
        method=options.blur_method,
        kernel_size=options.blur_ksize,
        d=options.bilateral_d,
        sigma_color=options.bilateral_sigma_color,
        sigma_space=options.bilateral_sigma_space,
        h=options.nlm_h,
        template_window_size=options.nlm_template_size,
        search_window_size=options.nlm_search_size,
    )

    return PreprocessResult(
        gray=gray,
        clahe=enhanced,
        filtered=blurred,
        options=options,
    )

