"""Image thresholding algorithms for binary segmentation."""

from __future__ import annotations

from enum import Enum
from typing import Optional

import cv2
import numpy as np


class ThresholdMethod(str, Enum):
    """Available thresholding methods."""

    ADAPTIVE_MEAN = "adaptive_mean"
    ADAPTIVE_GAUSSIAN = "adaptive_gaussian"
    OTSU = "otsu"
    MANUAL = "manual"


def _ensure_odd(value: int) -> int:
    """Ensure value is odd (required for adaptive threshold)."""
    return value if value % 2 == 1 else value + 1


def apply_manual_threshold(
    image: np.ndarray,
    threshold_value: int,
    invert: bool = True,
) -> np.ndarray:
    """
    Apply manual thresholding with a fixed threshold value.
    Implemented manually without using cv2.threshold.

    Args:
        image: Input grayscale image
        threshold_value: Threshold value (0-255)
        invert: If True, use THRESH_BINARY_INV (default: True)

    Returns:
        Binary image
    """
    threshold_value = int(np.clip(threshold_value, 0, 255))
    
    if invert:
        # THRESH_BINARY_INV: pixel < threshold → 255, pixel >= threshold → 0
        binary = np.where(image < threshold_value, 255, 0).astype(np.uint8)
    else:
        # THRESH_BINARY: pixel >= threshold → 255, pixel < threshold → 0
        binary = np.where(image >= threshold_value, 255, 0).astype(np.uint8)
    
    return binary


def apply_otsu_threshold(
    image: np.ndarray,
    invert: bool = True,
) -> tuple[int, np.ndarray]:
    """
    Apply Otsu's automatic thresholding method.
    Implemented manually using histogram and between-class variance.

    Args:
        image: Input grayscale image
        invert: If True, use THRESH_BINARY_INV (default: True)

    Returns:
        Tuple of (threshold_value, binary_image)
    """
    # Calculate histogram
    hist, _ = np.histogram(image.flatten(), bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    
    # Normalize histogram to get probability
    total_pixels = image.size
    prob = hist / total_pixels
    
    # Calculate cumulative sums and means
    cumsum = np.cumsum(prob)
    cummean = np.cumsum(prob * np.arange(256))
    
    # Global mean
    global_mean = cummean[-1]
    
    # Calculate between-class variance for each threshold
    max_variance = 0
    optimal_threshold = 0
    
    for t in range(256):
        w0 = cumsum[t]  # Weight of class 0
        if w0 == 0 or w0 == 1:
            continue
        
        w1 = 1 - w0  # Weight of class 1
        mean0 = cummean[t] / w0 if w0 > 0 else 0
        mean1 = (global_mean - cummean[t]) / w1 if w1 > 0 else 0
        
        # Between-class variance
        variance = w0 * w1 * (mean0 - mean1) ** 2
        
        if variance > max_variance:
            max_variance = variance
            optimal_threshold = t
    
    # Apply threshold
    binary = apply_manual_threshold(image, optimal_threshold, invert=invert)
    
    return optimal_threshold, binary


def _calculate_local_mean(image: np.ndarray, block_size: int, x: int, y: int) -> float:
    """Calculate local mean for adaptive thresholding."""
    half = block_size // 2
    y_start = max(0, y - half)
    y_end = min(image.shape[0], y + half + 1)
    x_start = max(0, x - half)
    x_end = min(image.shape[1], x + half + 1)
    
    block = image[y_start:y_end, x_start:x_end]
    return np.mean(block)


def _calculate_local_gaussian(
    image: np.ndarray, block_size: int, x: int, y: int, sigma: float
) -> float:
    """Calculate local weighted mean using Gaussian weights."""
    half = block_size // 2
    y_start = max(0, y - half)
    y_end = min(image.shape[0], y + half + 1)
    x_start = max(0, x - half)
    x_end = min(image.shape[1], x + half + 1)
    
    # Create Gaussian kernel
    center = half
    kernel = np.zeros((block_size, block_size), dtype=np.float64)
    
    for ky in range(block_size):
        for kx in range(block_size):
            dy = ky - center
            dx = kx - center
            kernel[ky, kx] = np.exp(-(dx**2 + dy**2) / (2 * sigma**2))
    
    # Extract block and apply weights
    block = image[y_start:y_end, x_start:x_end].astype(np.float64)
    kernel_crop = kernel[
        center - (y - y_start) : center - (y - y_start) + (y_end - y_start),
        center - (x - x_start) : center - (x - x_start) + (x_end - x_start),
    ]
    
    weighted_sum = np.sum(block * kernel_crop)
    weight_sum = np.sum(kernel_crop)
    
    return weighted_sum / weight_sum if weight_sum > 0 else np.mean(block)


def apply_adaptive_threshold(
    image: np.ndarray,
    method: str = "mean",
    block_size: int = 21,
    c: int = 5,
    invert: bool = True,
) -> np.ndarray:
    """
    Apply adaptive thresholding to handle varying illumination.
    Implemented manually without using cv2.adaptiveThreshold.

    Args:
        image: Input grayscale image
        method: Method type - "mean" or "gaussian" (default: "mean")
        block_size: Size of a pixel neighborhood (must be odd, default: 21)
        c: Constant subtracted from mean (default: 5)
        invert: If True, use THRESH_BINARY_INV (default: True)

    Returns:
        Binary image
    """
    block = _ensure_odd(max(block_size, 3))
    h, w = image.shape
    binary = np.zeros((h, w), dtype=np.uint8)
    
    # Calculate sigma for Gaussian method
    sigma = block / 6.0  # Standard deviation for Gaussian
    
    for y in range(h):
        for x in range(w):
            if method.lower() == "gaussian":
                local_threshold = _calculate_local_gaussian(image, block, x, y, sigma)
            else:  # mean
                local_threshold = _calculate_local_mean(image, block, x, y)
            
            # Subtract constant c
            threshold = local_threshold - c
            
            # Apply threshold
            if invert:
                binary[y, x] = 255 if image[y, x] < threshold else 0
            else:
                binary[y, x] = 255 if image[y, x] >= threshold else 0
    
    return binary


def combine_thresholds(
    binary1: np.ndarray,
    binary2: np.ndarray,
    strategy: str = "and",
) -> np.ndarray:
    """
    Combine two binary images using bitwise operations.
    Implemented manually using numpy operations.

    Args:
        binary1: First binary image
        binary2: Second binary image
        strategy: Combination strategy - "and" or "or" (default: "and")

    Returns:
        Combined binary image
    """
    if strategy.lower() == "or":
        # OR: pixel is 255 if it's 255 in EITHER image
        return np.where((binary1 == 255) | (binary2 == 255), 255, 0).astype(np.uint8)
    else:  # default to "and"
        # AND: pixel is 255 only if it's 255 in BOTH images
        return np.where((binary1 == 255) & (binary2 == 255), 255, 0).astype(np.uint8)
