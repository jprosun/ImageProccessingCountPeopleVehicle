"""High-level pipeline utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .algorithms.contours import ContourFilterOptions, find_people
from .algorithms.detection import detect_people
from .preprocessing import PreprocessOptions
from .segmentation import SegmentationOptions, segment_foreground
from .visualization import draw_results


@dataclass
class CountResult:
    """Aggregates outputs of the counting pipeline."""

    count: int
    contours: List[np.ndarray]
    binary_mask: np.ndarray
    visualization: np.ndarray
    boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None
    scores: Optional[Sequence[float]] = None
    steps: Optional[dict[str, np.ndarray]] = None


def count_people_in_image(
    image_path: Path,
    min_area: int = 750,
    detector=None,
    score_thresh: float = 0.5,
    min_overlap: float = 0.1,
    preprocess_options: Optional[PreprocessOptions] = None,
    segmentation_options: Optional[SegmentationOptions] = None,
    contour_options: Optional[ContourFilterOptions] = None,
) -> CountResult:
    """Run the full counting pipeline on an image path."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    if detector is None:
        return count_people_from_array(
            image,
            min_area=min_area,
            preprocess_options=preprocess_options,
            segmentation_options=segmentation_options,
            contour_options=contour_options,
        )

    return count_people_combined(
        image,
        detector=detector,
        min_area=min_area,
        score_thresh=score_thresh,
        min_overlap=min_overlap,
        preprocess_options=preprocess_options,
        segmentation_options=segmentation_options,
        contour_options=contour_options,
    )


def count_people_from_array(
    image: np.ndarray,
    min_area: int = 500,
    preprocess_options: Optional[PreprocessOptions] = None,
    segmentation_options: Optional[SegmentationOptions] = None,
    contour_options: Optional[ContourFilterOptions] = None,
) -> CountResult:
    """Run the full counting pipeline on an image array."""
    segmentation = segment_foreground(
        image,
        preprocess_options=preprocess_options,
        segmentation_options=segmentation_options,
    )
    binary_mask = segmentation.mask
    count, contours = find_people(
        binary_mask,
        min_area=min_area,
        filter_options=contour_options,
    )
    visualization = draw_results(image, contours, count)
    return CountResult(
        count=count,
        contours=contours,
        binary_mask=binary_mask,
        visualization=visualization,
        steps=segmentation.to_steps(),
    )


def count_people_combined(
    image: np.ndarray,
    detector,
    min_area: int = 750,
    score_thresh: float = 0.5,
    min_overlap: float = 0.1,
    preprocess_options: Optional[PreprocessOptions] = None,
    segmentation_options: Optional[SegmentationOptions] = None,
    contour_options: Optional[ContourFilterOptions] = None,
) -> CountResult:
    """Combine classical segmentation with detector outputs."""
    segmentation = segment_foreground(
        image,
        preprocess_options=preprocess_options,
        segmentation_options=segmentation_options,
    )
    binary_mask = segmentation.mask
    _, contours = find_people(
        binary_mask,
        min_area=min_area,
        filter_options=contour_options,
    )

    detections = detect_people(detector, image, score_thresh=score_thresh)
    h, w = binary_mask.shape[:2]

    boxes: List[Tuple[int, int, int, int]] = []
    scores: List[float] = []
    mask_counts = 0

    mask = (binary_mask > 0).astype(np.uint8)

    for (x1, y1, x2, y2), score in detections:
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w - 1))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h - 1))
        if x2 <= x1 or y2 <= y1:
            continue

        box_area = (x2 - x1) * (y2 - y1)
        if box_area <= 0:
            continue

        mask_roi = mask[y1:y2, x1:x2]
        overlap = cv2.countNonZero(mask_roi)
        overlap_ratio = overlap / float(box_area)

        if overlap_ratio >= min_overlap:
            boxes.append((x1, y1, x2, y2))
            scores.append(score)
            mask_counts += 1

    final_count = mask_counts if boxes else len(contours)

    visualization = draw_results(
        image,
        contours,
        final_count,
        boxes=boxes,
        scores=scores,
    )

    return CountResult(
        count=final_count,
        contours=contours,
        binary_mask=binary_mask,
        visualization=visualization,
        boxes=boxes,
        scores=scores,
        steps=segmentation.to_steps(),
    )

