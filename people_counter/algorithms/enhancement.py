"""Image enhancement algorithms (CLAHE, etc.)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    grid_size: int = 8,
) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).

    Args:
        image: Input grayscale image
        clip_limit: Threshold for contrast limiting (default: 2.0)
        grid_size: Size of grid for histogram equalization (default: 8)

    Returns:
        Enhanced grayscale image
    """
    clahe = cv2.createCLAHE(
        clipLimit=max(clip_limit, 0.1),
        tileGridSize=(max(grid_size, 1), max(grid_size, 1)),
    )
    return clahe.apply(image)

