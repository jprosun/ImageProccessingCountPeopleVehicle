"""Image preprocessing helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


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


def _ensure_odd(value: int) -> int:
    return value if value % 2 == 1 else value + 1


def preprocess_image(
    image: np.ndarray, options: Optional[PreprocessOptions] = None
) -> PreprocessResult:
    """Convert to grayscale and apply configurable filters to reduce noise."""
    if options is None:
        options = PreprocessOptions()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enhanced = None
    working = gray

    if options.use_clahe:
        clahe = cv2.createCLAHE(
            clipLimit=max(options.clahe_clip_limit, 0.1),
            tileGridSize=(max(options.clahe_grid_size, 1), max(options.clahe_grid_size, 1)),
        )
        enhanced = clahe.apply(gray)
        working = enhanced

    blur_method = options.blur_method.lower()
    blurred = working

    if blur_method == "gaussian":
        ksize = _ensure_odd(max(options.blur_ksize, 1))
        blurred = cv2.GaussianBlur(working, (ksize, ksize), 0)
    elif blur_method == "median":
        ksize = _ensure_odd(max(options.blur_ksize, 1))
        blurred = cv2.medianBlur(working, ksize)
    elif blur_method == "bilateral":
        d = max(options.bilateral_d, 1)
        sigma_color = max(options.bilateral_sigma_color, 1)
        sigma_space = max(options.bilateral_sigma_space, 1)
        blurred = cv2.bilateralFilter(working, d, sigma_color, sigma_space)
    elif blur_method == "fastnlmeans":
        h_val = max(options.nlm_h, 1)
        template = _ensure_odd(max(options.nlm_template_size, 1))
        search = _ensure_odd(max(options.nlm_search_size, 1))
        blurred = cv2.fastNlMeansDenoising(working, None, h_val, template, search)
    elif blur_method == "none":
        blurred = working
    else:
        # fallback to gaussian if invalid option provided
        ksize = _ensure_odd(max(options.blur_ksize, 1))
        blurred = cv2.GaussianBlur(working, (ksize, ksize), 0)

    return PreprocessResult(
        gray=gray,
        clahe=enhanced,
        filtered=blurred,
        options=options,
    )

