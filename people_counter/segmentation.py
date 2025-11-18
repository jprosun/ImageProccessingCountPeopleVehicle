"""Foreground segmentation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .algorithms.morphology import apply_closing, apply_opening, create_morphology_kernel
from .algorithms.thresholding import (
    apply_adaptive_threshold,
    apply_manual_threshold,
    apply_otsu_threshold,
    combine_thresholds,
)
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
        primary_binary = apply_manual_threshold(filtered, manual_thresh, invert=True)
    else:
        method = seg_opts.primary_method.lower()
        if method.startswith("adaptive") or seg_opts.combine_with_otsu:
            adaptive_method = "mean" if method == "adaptive_mean" else "gaussian"
            binary_adaptive = apply_adaptive_threshold(
                filtered,
                method=adaptive_method,
                block_size=seg_opts.adaptive_block_size,
                c=seg_opts.adaptive_c,
                invert=True,
            )
        if method == "otsu" or seg_opts.combine_with_otsu or manual_thresh is None:
            _, binary_otsu = apply_otsu_threshold(filtered, invert=True)

        if method == "otsu":
            primary_binary = binary_otsu
        elif method.startswith("adaptive"):
            primary_binary = binary_adaptive
        else:
            primary_binary = binary_adaptive if binary_adaptive is not None else binary_otsu

    combined = primary_binary
    if seg_opts.combine_with_otsu and binary_otsu is not None:
        combined = combine_thresholds(primary_binary, binary_otsu, seg_opts.combine_strategy)

    kernel = create_morphology_kernel(seg_opts.morph_kernel)

    opened = combined
    if seg_opts.apply_open and seg_opts.open_iterations > 0:
        opened = apply_opening(combined, kernel, iterations=seg_opts.open_iterations)

    closed = opened
    if seg_opts.apply_close and seg_opts.close_iterations > 0:
        closed = apply_closing(opened, kernel, iterations=seg_opts.close_iterations)

    return SegmentationResult(
        preprocessing=preprocessing,
        binary_adaptive=binary_adaptive,
        binary_otsu=binary_otsu,
        binary_combined=combined,
        binary_opened=opened if opened is not combined else None,
        mask=closed,
        options=seg_opts,
    )

