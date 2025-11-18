"""Image filtering and noise reduction algorithms."""

from __future__ import annotations

from enum import Enum
from typing import Optional

import cv2
import numpy as np


class BlurMethod(str, Enum):
    """Available blur/noise reduction methods."""

    GAUSSIAN = "gaussian"
    MEDIAN = "median"
    BILATERAL = "bilateral"
    FASTNLMEANS = "fastnlmeans"
    NONE = "none"


def _ensure_odd(value: int) -> int:
    """Ensure value is odd (required for some OpenCV operations)."""
    return value if value % 2 == 1 else value + 1


def _create_gaussian_kernel(kernel_size: int, sigma: float) -> np.ndarray:
    """Create a 2D Gaussian kernel manually."""
    if sigma <= 0:
        # Auto-calculate sigma based on kernel size (OpenCV default)
        sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8
    
    center = kernel_size // 2
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float64)
    
    for y in range(kernel_size):
        for x in range(kernel_size):
            dx = x - center
            dy = y - center
            kernel[y, x] = np.exp(-(dx**2 + dy**2) / (2 * sigma**2))
    
    # Normalize kernel so sum = 1
    kernel = kernel / np.sum(kernel)
    return kernel


def _apply_convolution(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply 2D convolution manually."""
    h, w = image.shape
    kh, kw = kernel.shape
    pad_h = kh // 2
    pad_w = kw // 2
    
    # Pad image with edge values
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
    
    # Apply convolution
    output = np.zeros((h, w), dtype=np.float64)
    for y in range(h):
        for x in range(w):
            region = padded[y : y + kh, x : x + kw]
            output[y, x] = np.sum(region * kernel)
    
    return np.clip(output, 0, 255).astype(np.uint8)


def apply_gaussian_blur(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 0,
) -> np.ndarray:
    """
    Apply Gaussian blur to reduce noise.
    Implemented manually using convolution with Gaussian kernel.

    Args:
        image: Input grayscale image
        kernel_size: Size of Gaussian kernel (must be odd, default: 5)
        sigma: Standard deviation (0 = auto, default: 0)

    Returns:
        Blurred image
    """
    ksize = _ensure_odd(max(kernel_size, 1))
    kernel = _create_gaussian_kernel(ksize, sigma)
    return _apply_convolution(image, kernel)


def apply_median_blur(
    image: np.ndarray,
    kernel_size: int = 5,
) -> np.ndarray:
    """
    Apply median blur to reduce salt-and-pepper noise.
    Implemented manually by calculating median for each neighborhood.

    Args:
        image: Input grayscale image
        kernel_size: Size of median filter kernel (must be odd, default: 5)

    Returns:
        Blurred image
    """
    ksize = _ensure_odd(max(kernel_size, 1))
    h, w = image.shape
    half = ksize // 2
    output = np.zeros((h, w), dtype=np.uint8)
    
    for y in range(h):
        for x in range(w):
            # Extract neighborhood
            y_start = max(0, y - half)
            y_end = min(h, y + half + 1)
            x_start = max(0, x - half)
            x_end = min(w, x + half + 1)
            
            neighborhood = image[y_start:y_end, x_start:x_end]
            # Calculate median
            output[y, x] = np.median(neighborhood).astype(np.uint8)
    
    return output


def apply_bilateral_filter(
    image: np.ndarray,
    d: int = 9,
    sigma_color: int = 75,
    sigma_space: int = 75,
) -> np.ndarray:
    """
    Apply bilateral filter to reduce noise while preserving edges.

    Args:
        image: Input grayscale image
        d: Diameter of pixel neighborhood (default: 9)
        sigma_color: Filter sigma in the color space (default: 75)
        sigma_space: Filter sigma in the coordinate space (default: 75)

    Returns:
        Filtered image
    """
    d = max(d, 1)
    sigma_color = max(sigma_color, 1)
    sigma_space = max(sigma_space, 1)
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def apply_fastnlmeans_denoising(
    image: np.ndarray,
    h: int = 10,
    template_window_size: int = 7,
    search_window_size: int = 21,
) -> np.ndarray:
    """
    Apply Fast Non-Local Means denoising algorithm.

    Args:
        image: Input grayscale image
        h: Parameter regulating filter strength (default: 10)
        template_window_size: Size of template patch (must be odd, default: 7)
        search_window_size: Size of search window (must be odd, default: 21)

    Returns:
        Denoised image
    """
    h_val = max(h, 1)
    template = _ensure_odd(max(template_window_size, 1))
    search = _ensure_odd(max(search_window_size, 1))
    return cv2.fastNlMeansDenoising(image, None, h_val, template, search)


def apply_filter(
    image: np.ndarray,
    method: str | BlurMethod,
    **kwargs,
) -> np.ndarray:
    """
    Apply a filter method based on the specified method name.

    Args:
        image: Input grayscale image
        method: Filter method name (gaussian, median, bilateral, fastnlmeans, none)
        **kwargs: Additional parameters for specific filter methods

    Returns:
        Filtered image
    """
    method_str = str(method).lower()

    if method_str == BlurMethod.GAUSSIAN:
        kernel_size = kwargs.get("kernel_size", 5)
        sigma = kwargs.get("sigma", 0)
        return apply_gaussian_blur(image, kernel_size, sigma)
    elif method_str == BlurMethod.MEDIAN:
        kernel_size = kwargs.get("kernel_size", 5)
        return apply_median_blur(image, kernel_size)
    elif method_str == BlurMethod.BILATERAL:
        d = kwargs.get("d", 9)
        sigma_color = kwargs.get("sigma_color", 75)
        sigma_space = kwargs.get("sigma_space", 75)
        return apply_bilateral_filter(image, d, sigma_color, sigma_space)
    elif method_str == BlurMethod.FASTNLMEANS:
        h = kwargs.get("h", 10)
        template_size = kwargs.get("template_window_size", 7)
        search_size = kwargs.get("search_window_size", 21)
        return apply_fastnlmeans_denoising(image, h, template_size, search_size)
    elif method_str == BlurMethod.NONE:
        return image
    else:
        # Fallback to Gaussian blur
        kernel_size = kwargs.get("kernel_size", 5)
        return apply_gaussian_blur(image, kernel_size)

