"""Foreground segmentation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .preprocessing import PreprocessOptions, PreprocessResult, preprocess_image


@dataclass
class SegmentationOptions:
    """Configurable options for thresholding and morphology."""

    primary_method: str = "adaptive_mean"  # adaptive_mean | adaptive_gaussian | otsu | manual
    adaptive_block_size: int = 21
    adaptive_c: int = 5
    combine_with_otsu: bool = False
    combine_strategy: str = "and"  # and | or
    manual_threshold: Optional[int] = None  # 0-255, overrides primary if provided

    morph_kernel: int = 3
    apply_open: bool = True
    open_iterations: int = 2
    apply_close: bool = True
    close_iterations: int = 2


@dataclass
class SegmentationResult:
    """Container for segmentation intermediate results."""

    preprocessing: PreprocessResult
    binary_adaptive: Optional[np.ndarray]
    binary_otsu: Optional[np.ndarray]
    binary_combined: np.ndarray
    binary_opened: Optional[np.ndarray]
    mask: np.ndarray
    options: SegmentationOptions

    def to_steps(self) -> dict[str, np.ndarray]:
        steps = {
            "gray": self.preprocessing.gray,
            "filtered": self.preprocessing.filtered,
            "binary_mask": self.mask,
        }
        if self.preprocessing.clahe is not None:
            steps["clahe"] = self.preprocessing.clahe
        if self.binary_adaptive is not None:
            steps["binary_adaptive"] = self.binary_adaptive
        if self.binary_otsu is not None:
            steps["binary_otsu"] = self.binary_otsu
        steps["binary_combined"] = self.binary_combined
        if self.binary_opened is not None:
            steps["binary_opened"] = self.binary_opened
        return steps


def _ensure_odd(value: int) -> int:
    return value if value % 2 == 1 else value + 1


def segment_foreground(
    image: np.ndarray,
    preprocess_options: Optional[PreprocessOptions] = None,
    segmentation_options: Optional[SegmentationOptions] = None,
) -> SegmentationResult:
    """Segment the foreground using configurable thresholding and morphology."""
    preprocessing = preprocess_image(image, options=preprocess_options)
    seg_opts = segmentation_options or SegmentationOptions()

    filtered = preprocessing.filtered
    manual_thresh = None
    if seg_opts.manual_threshold is not None:
        manual_thresh = int(np.clip(seg_opts.manual_threshold, 0, 255))

    binary_adaptive = None
    binary_otsu = None

    if manual_thresh is not None:
        _, primary_binary = cv2.threshold(
            filtered,
            manual_thresh,
            255,
            cv2.THRESH_BINARY_INV,
        )
    else:
        method = seg_opts.primary_method.lower()
        if method.startswith("adaptive") or seg_opts.combine_with_otsu:
            block = _ensure_odd(max(seg_opts.adaptive_block_size, 3))
            c_value = seg_opts.adaptive_c
            adaptive_type = (
                cv2.ADAPTIVE_THRESH_MEAN_C
                if method == "adaptive_mean"
                else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
            )
            binary_adaptive = cv2.adaptiveThreshold(
                filtered,
                255,
                adaptive_type,
                cv2.THRESH_BINARY_INV,
                block,
                c_value,
            )
        if method == "otsu" or seg_opts.combine_with_otsu or manual_thresh is None:
            _, binary_otsu = cv2.threshold(
                filtered,
                0,
                255,
                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
            )

        if method == "otsu":
            primary_binary = binary_otsu
        elif method.startswith("adaptive"):
            primary_binary = binary_adaptive
        else:
            primary_binary = binary_adaptive if binary_adaptive is not None else binary_otsu

    combined = primary_binary
    if seg_opts.combine_with_otsu and binary_otsu is not None:
        if seg_opts.combine_strategy == "or":
            combined = cv2.bitwise_or(primary_binary, binary_otsu)
        else:
            combined = cv2.bitwise_and(primary_binary, binary_otsu)

    kernel_size = max(seg_opts.morph_kernel, 1)
    kernel_size = _ensure_odd(kernel_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    opened = combined
    if seg_opts.apply_open and seg_opts.open_iterations > 0:
        opened = cv2.morphologyEx(
            combined,
            cv2.MORPH_OPEN,
            kernel,
            iterations=seg_opts.open_iterations,
        )

    closed = opened
    if seg_opts.apply_close and seg_opts.close_iterations > 0:
        closed = cv2.morphologyEx(
            opened,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=seg_opts.close_iterations,
        )

    return SegmentationResult(
        preprocessing=preprocessing,
        binary_adaptive=binary_adaptive,
        binary_otsu=binary_otsu,
        binary_combined=combined,
        binary_opened=opened if opened is not combined else None,
        mask=closed,
        options=seg_opts,
    )

