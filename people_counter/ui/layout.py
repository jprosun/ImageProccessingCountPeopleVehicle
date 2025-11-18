"""Reusable layout helpers for the Streamlit UI."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Sequence

import numpy as np
import streamlit as st

from ..algorithms.contours import ContourFilterOptions
from ..pipeline import count_people_from_array
from ..preprocessing import PreprocessOptions
from ..segmentation import SegmentationOptions

BLUR_METHOD_CHOICES: Sequence[tuple[str, str]] = [
    ("gaussian", "Gaussian blur"),
    ("median", "Median blur"),
    ("bilateral", "Bilateral filter"),
    ("fastnlmeans", "Non-local Means"),
    ("none", "Không làm mịn"),
]
_BLUR_LABEL_MAP = {key: label for key, label in BLUR_METHOD_CHOICES}


@dataclass
class PreprocessPreview:
    key: str
    label: str
    filtered: np.ndarray | None
    mask: np.ndarray
    count: int
    contour_count: int
    foreground_ratio: float


def render_pipeline_overview() -> None:
    """Show an expandable description of the preprocessing/segmentation pipeline."""
    with st.expander("Chi tiết các bước tiền xử lý & phân đoạn", expanded=False):
        st.markdown(
            """
            1. **Chuyển sang ảnh xám:** giảm nhiễu màu, tập trung vào cường độ sáng – nền tảng cho
               phân ngưỡng.
            2. **Tăng cường tương phản (CLAHE - tùy chọn):** chia ảnh thành các lưới nhỏ, cân bằng biểu đồ
               cục bộ để làm nổi bật người trong điều kiện ánh sáng thay đổi.
            3. **Làm mịn/lọc nhiễu:** Gaussian, Median, Bilateral, Non-local Means hoặc giữ nguyên giúp
               loại bỏ nhiễu trước khi phân ngưỡng.
            4. **Phân ngưỡng:** adaptive (Mean/Gaussian), Otsu hoặc ngưỡng cố định chuyển ảnh thành mask nhị phân.
            5. **Kết hợp ngưỡng & hình thái:** kết hợp Otsu nếu chọn, sau đó mở/đóng hình thái học để
               loại bỏ nhiễu nhỏ và lấp đầy lỗ hổng.
            6. **Trích xuất contour & đếm:** đo đạc vùng foreground, loại bỏ contour nhỏ, vẽ kết quả.
            """
        )

def summarize_step_flags(
    step_options: Iterable[tuple[str, str, bool]],
    overrides: dict[str, bool] | None = None,
) -> dict[str, bool]:
    """Create sidebar checkboxes for each intermediate step."""
    return {
        key: st.sidebar.checkbox(
            label,
            value=overrides.get(key, default) if overrides else default,
            key=f"step_{key}",
        )
        for key, label, default in step_options
    }


def blur_method_label(method: str) -> str:
    """Return a human-friendly label for a blur method key."""
    return _BLUR_LABEL_MAP.get(method, method)


def available_blur_methods() -> list[str]:
    """Return the list of blur method keys."""
    return [choice[0] for choice in BLUR_METHOD_CHOICES]


def build_preprocess_previews(
    image: np.ndarray,
    min_area: int,
    base_preprocess: PreprocessOptions,
    segmentation_options: SegmentationOptions,
    contour_options: ContourFilterOptions | None,
    methods: Sequence[str],
) -> list[PreprocessPreview]:
    """Run the pipeline with different blur methods and collect intermediate outputs."""
    previews: list[PreprocessPreview] = []
    for method in methods:
        label = blur_method_label(method)
        opts = replace(base_preprocess, blur_method=method)
        result = count_people_from_array(
            image.copy(),
            min_area=min_area,
            preprocess_options=opts,
            segmentation_options=segmentation_options,
            contour_options=contour_options,
        )
        steps = result.steps or {}
        filtered = steps.get("filtered")
        mask = result.binary_mask
        foreground_ratio = (
            float(np.count_nonzero(mask)) / float(mask.size) * 100.0 if mask.size else 0.0
        )
        previews.append(
            PreprocessPreview(
                key=method,
                label=label,
                filtered=filtered,
                mask=mask,
                count=result.count,
                contour_count=len(result.contours),
                foreground_ratio=foreground_ratio,
            )
        )
    return previews


def render_preprocess_comparison_gallery(
    previews: Sequence[PreprocessPreview],
    *,
    image_width: int = 320,
    max_columns: int = 3,
) -> None:
    """Render comparison images for the selected preprocessing methods."""
    if not previews:
        st.info("Chọn ít nhất một phương pháp để hiển thị ảnh so sánh.")
        return

    for start in range(0, len(previews), max_columns):
        chunk = previews[start : start + max_columns]
        columns = st.columns(len(chunk))
        for col, preview in zip(columns, chunk):
            col.markdown(f"**{preview.label}**")
            if preview.filtered is not None:
                col.image(
                    preview.filtered,
                    caption="Ảnh sau lọc nhiễu",
                    clamp=True,
                    width=image_width,
                )
            col.image(
                preview.mask,
                caption="Mask nhị phân",
                clamp=True,
                width=image_width,
            )
            col.caption(
                f"Số người: {preview.count} • Contour: {preview.contour_count} • "
                f"Tỉ lệ foreground: {preview.foreground_ratio:.1f}%"
            )
