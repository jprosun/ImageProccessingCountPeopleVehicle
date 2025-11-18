"""Morphological operations for image processing."""

from __future__ import annotations

from enum import IntEnum
from typing import Optional

import cv2
import numpy as np


class MorphologyShape(IntEnum):
    """Morphological kernel shapes."""

    RECT = cv2.MORPH_RECT
    ELLIPSE = cv2.MORPH_ELLIPSE
    CROSS = cv2.MORPH_CROSS


def _ensure_odd(value: int) -> int:
    """Ensure value is odd (required for morphological operations)."""
    return value if value % 2 == 1 else value + 1


def create_morphology_kernel(
    kernel_size: int,
    shape: int | MorphologyShape = MorphologyShape.ELLIPSE,
) -> np.ndarray:
    """
    Create a morphological structuring element.

    Args:
        kernel_size: Size of the kernel (will be made odd if needed)
        shape: Shape of the kernel (RECT, ELLIPSE, or CROSS, default: ELLIPSE)

    Returns:
        Structuring element kernel
    """
    ksize = _ensure_odd(max(kernel_size, 1))
    return cv2.getStructuringElement(shape, (ksize, ksize))


def apply_opening(
    image: np.ndarray,
    kernel: np.ndarray,
    iterations: int = 1,
) -> np.ndarray:
    """
    Apply morphological opening operation (erosion followed by dilation).

    Useful for removing small noise and separating objects.

    Args:
        image: Input binary image
        kernel: Structuring element
        iterations: Number of iterations (default: 1)

    Returns:
        Processed binary image
    """
    if iterations <= 0:
        return image
    return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel, iterations=iterations)


def apply_closing(
    image: np.ndarray,
    kernel: np.ndarray,
    iterations: int = 1,
) -> np.ndarray:
    """
    Apply morphological closing operation (dilation followed by erosion).

    Useful for filling holes and connecting nearby objects.

    Args:
        image: Input binary image
        kernel: Structuring element
        iterations: Number of iterations (default: 1)

    Returns:
        Processed binary image
    """
    if iterations <= 0:
        return image
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, iterations=iterations)


def apply_erosion(
    image: np.ndarray,
    kernel: np.ndarray,
    iterations: int = 1,
) -> np.ndarray:
    """
    Apply morphological erosion operation.

    Args:
        image: Input binary image
        kernel: Structuring element
        iterations: Number of iterations (default: 1)

    Returns:
        Eroded image
    """
    if iterations <= 0:
        return image
    return cv2.erode(image, kernel, iterations=iterations)


def apply_dilation(
    image: np.ndarray,
    kernel: np.ndarray,
    iterations: int = 1,
) -> np.ndarray:
    """
    Apply morphological dilation operation.

    Args:
        image: Input binary image
        kernel: Structuring element
        iterations: Number of iterations (default: 1)

    Returns:
        Dilated image
    """
    if iterations <= 0:
        return image
    return cv2.dilate(image, kernel, iterations=iterations)

