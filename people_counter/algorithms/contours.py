"""Contour extraction and filtering algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


def _within(value: float, min_val: Optional[float], max_val: Optional[float]) -> bool:
    """Check if value is within the specified range."""
    if min_val is not None and value < min_val:
        return False
    if max_val is not None and value > max_val:
        return False
    return True


@dataclass
class ContourFilterOptions:
    """Options for filtering contours by geometry."""

    max_area: Optional[int] = None
    min_perimeter: Optional[float] = None
    max_perimeter: Optional[float] = None
    min_aspect_ratio: Optional[float] = None
    max_aspect_ratio: Optional[float] = None
    min_fill_ratio: Optional[float] = None  # contour area / bbox area
    max_fill_ratio: Optional[float] = None


def find_contours(
    binary_mask: np.ndarray,
    mode: int = cv2.RETR_EXTERNAL,
    method: int = cv2.CHAIN_APPROX_SIMPLE,
) -> List[np.ndarray]:
    """
    Find contours in a binary image.

    Args:
        binary_mask: Binary input image
        mode: Contour retrieval mode (default: RETR_EXTERNAL)
        method: Contour approximation method (default: CHAIN_APPROX_SIMPLE)

    Returns:
        List of contours
    """
    contours, _ = cv2.findContours(binary_mask, mode, method)
    return contours


def filter_contours(
    contours: List[np.ndarray],
    min_area: int = 0,
    filter_options: Optional[ContourFilterOptions] = None,
) -> List[np.ndarray]:
    """
    Filter contours based on geometric properties.

    Args:
        contours: List of contours to filter
        min_area: Minimum contour area (default: 0)
        filter_options: Additional filtering options

    Returns:
        Filtered list of contours
    """
    filtered: List[np.ndarray] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        if filter_options and filter_options.max_area is not None:
            if area > filter_options.max_area:
                continue

        perimeter = cv2.arcLength(cnt, True)
        if filter_options:
            if filter_options.min_perimeter and perimeter < filter_options.min_perimeter:
                continue
            if filter_options.max_perimeter and perimeter > filter_options.max_perimeter:
                continue

        x, y, w, h = cv2.boundingRect(cnt)
        bbox_area = w * h
        aspect_ratio = w / h if h > 0 else 0
        fill_ratio = area / bbox_area if bbox_area > 0 else 0

        if filter_options:
            if not _within(
                aspect_ratio,
                filter_options.min_aspect_ratio,
                filter_options.max_aspect_ratio,
            ):
                continue
            if not _within(
                fill_ratio,
                filter_options.min_fill_ratio,
                filter_options.max_fill_ratio,
            ):
                continue

        filtered.append(cnt)

    return filtered


def find_people(
    binary_mask: np.ndarray,
    min_area: int,
    filter_options: Optional[ContourFilterOptions] = None,
) -> Tuple[int, List[np.ndarray]]:
    """
    Find contours in the binary mask and apply geometric filtering.

    Args:
        binary_mask: Binary input image
        min_area: Minimum contour area threshold
        filter_options: Optional filtering options

    Returns:
        Tuple of (count, list of filtered contours)
    """
    contours = find_contours(binary_mask)
    filtered = filter_contours(contours, min_area, filter_options)
    return len(filtered), filtered

