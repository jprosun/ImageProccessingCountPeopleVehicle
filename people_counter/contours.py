"""Contour extraction and filtering utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


def _within(value: float, min_val: Optional[float], max_val: Optional[float]) -> bool:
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


def find_people(
    binary_mask: np.ndarray,
    min_area: int,
    filter_options: Optional[ContourFilterOptions] = None,
) -> Tuple[int, List[np.ndarray]]:
    """Find contours in the binary mask and apply geometric filtering."""
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    people_contours: List[np.ndarray] = []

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
            if not _within(aspect_ratio, filter_options.min_aspect_ratio, filter_options.max_aspect_ratio):
                continue
            if not _within(fill_ratio, filter_options.min_fill_ratio, filter_options.max_fill_ratio):
                continue

        people_contours.append(cnt)

    return len(people_contours), people_contours

