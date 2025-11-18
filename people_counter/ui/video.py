"""Helpers for processing uploaded videos in the Streamlit app."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import BinaryIO, Callable, List, Optional, Tuple

import cv2

from people_counter.pipeline import (
    CountResult,
    count_people_combined,
    count_people_from_array,
)
from people_counter.preprocessing import PreprocessOptions
from people_counter.segmentation import SegmentationOptions
from people_counter.algorithms.contours import ContourFilterOptions


def _save_upload_to_temp(uploaded_file: BinaryIO, suffix: str) -> Path:
    uploaded_file.seek(0)
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        return Path(tmp.name)


def process_video_upload(
    uploaded_file: BinaryIO,
    min_area: int,
    detector=None,
    score_thresh: float = 0.5,
    min_overlap: float = 0.1,
    preprocess_options: Optional[PreprocessOptions] = None,
    segmentation_options: Optional[SegmentationOptions] = None,
    contour_options: Optional[ContourFilterOptions] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[Path, List[int]]:
    """Process an uploaded video, returning path to annotated video and per-frame counts."""
    input_path = _save_upload_to_temp(uploaded_file, suffix=".mp4")
    output_path = input_path.with_suffix(".annotated.mp4")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError("Không thể mở video đã tải lên.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if width == 0 or height == 0:
        cap.release()
        raise ValueError("Không đọc được kích thước khung hình của video.")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    counts: List[int] = []
    processed = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if detector is None:
                result = count_people_from_array(
                    frame,
                    min_area=min_area,
                    preprocess_options=preprocess_options,
                    segmentation_options=segmentation_options,
                    contour_options=contour_options,
                )
            else:
                result = count_people_combined(
                    frame,
                    detector=detector,
                    min_area=min_area,
                    score_thresh=score_thresh,
                    min_overlap=min_overlap,
                    preprocess_options=preprocess_options,
                    segmentation_options=segmentation_options,
                    contour_options=contour_options,
                )
            counts.append(result.count)
            writer.write(result.visualization)
            processed += 1
            if progress_callback is not None:
                progress_callback(processed, total_frames)
    finally:
        cap.release()
        writer.release()

    if not counts:
        raise ValueError("Không xử lý được khung hình nào trong video.")

    return output_path, counts

