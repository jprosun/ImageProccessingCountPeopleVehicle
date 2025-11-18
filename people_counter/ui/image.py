"""Helpers for processing uploaded images in the Streamlit app."""

from __future__ import annotations

from typing import BinaryIO, Optional

import cv2
import numpy as np

from people_counter.pipeline import (
    CountResult,
    count_people_combined,
    count_people_from_array,
)
from people_counter.preprocessing import PreprocessOptions
from people_counter.algorithms.contours import ContourFilterOptions
from people_counter.segmentation import SegmentationOptions


def load_image_from_upload(uploaded_file: BinaryIO) -> np.ndarray:
    """Load a BGR image from an uploaded file-like object."""
    uploaded_file.seek(0)
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Không thể đọc ảnh từ tập tin đã tải lên.")
    return image


def process_image(
    uploaded_file: BinaryIO,
    min_area: int,
    detector=None,
    score_thresh: float = 0.5,
    min_overlap: float = 0.1,
    preprocess_options: Optional[PreprocessOptions] = None,
    segmentation_options: Optional[SegmentationOptions] = None,
    contour_options: Optional[ContourFilterOptions] = None,
) -> CountResult:
    """Process an uploaded image and return the counting result."""
    image = load_image_from_upload(uploaded_file)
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
