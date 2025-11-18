"""Streamlit interface for the classical people counting pipeline."""

from __future__ import annotations

from pathlib import Path
from statistics import mean

import cv2
import streamlit as st

from people_counter.algorithms.contours import ContourFilterOptions
from people_counter.pipeline import (
    CountResult,
    count_people_combined,
    count_people_from_array,
)
from people_counter.preprocessing import PreprocessOptions
from people_counter.segmentation import SegmentationOptions
from people_counter.ui.image import load_image_from_upload
from people_counter.ui.layout import (
    available_blur_methods,
    blur_method_label,
    build_preprocess_previews,
    render_pipeline_overview,
    render_preprocess_comparison_gallery,
    summarize_step_flags,
)
from people_counter.ui.sidebar import (
    render_config_import,
    render_config_download,
    render_contour_controls,
    render_detector_controls,
    render_preprocess_controls,
    render_segmentation_controls,
)
from people_counter.ui.video import process_video_upload


def _bgr_to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _parse_config_payload(
    config: dict[str, object],
) -> tuple[
    PreprocessOptions | None,
    SegmentationOptions | None,
    ContourFilterOptions | None,
    dict[str, bool] | None,
    int,
]:
    preprocess_cfg = config.get("preprocess")
    segmentation_cfg = config.get("segmentation")
    contour_cfg = config.get("contour")
    step_flags_cfg = config.get("step_flags")
    min_area_cfg = config.get("min_area", 800)

    preprocess_opts = (
        PreprocessOptions(**preprocess_cfg)
        if isinstance(preprocess_cfg, dict)
        else None
    )
    segmentation_opts = (
        SegmentationOptions(**segmentation_cfg)
        if isinstance(segmentation_cfg, dict)
        else None
    )
    contour_opts = (
        ContourFilterOptions(**contour_cfg)
        if isinstance(contour_cfg, dict)
        else None
    )
    step_flags = (
        {str(k): bool(v) for k, v in step_flags_cfg.items()}
        if isinstance(step_flags_cfg, dict)
        else None
    )
    try:
        min_area_val = int(min_area_cfg)
    except (TypeError, ValueError):
        min_area_val = 800
    return preprocess_opts, segmentation_opts, contour_opts, step_flags, min_area_val


def _apply_config_to_session_state(
    preprocess: PreprocessOptions | None,
    segmentation: SegmentationOptions | None,
    contour: ContourFilterOptions | None,
    step_flags: dict[str, bool] | None,
    min_area_value: int | None,
) -> None:
    if preprocess:
        st.session_state["pre_use_clahe"] = preprocess.use_clahe
        st.session_state["pre_clahe_clip"] = float(preprocess.clahe_clip_limit)
        st.session_state["pre_clahe_grid"] = int(preprocess.clahe_grid_size)
        st.session_state["pre_blur_method"] = preprocess.blur_method
        st.session_state["pre_blur_ksize"] = int(preprocess.blur_ksize)
        st.session_state["pre_bilateral_d"] = int(preprocess.bilateral_d)
        st.session_state["pre_bilateral_sigma_color"] = int(preprocess.bilateral_sigma_color)
        st.session_state["pre_bilateral_sigma_space"] = int(preprocess.bilateral_sigma_space)
        st.session_state["pre_nlm_h"] = int(preprocess.nlm_h)
        st.session_state["pre_nlm_template"] = int(preprocess.nlm_template_size)
        st.session_state["pre_nlm_search"] = int(preprocess.nlm_search_size)

    if segmentation:
        st.session_state["seg_primary_method"] = segmentation.primary_method
        if segmentation.manual_threshold is not None:
            st.session_state["seg_manual_threshold"] = int(segmentation.manual_threshold)
        st.session_state["seg_combine_with_otsu"] = segmentation.combine_with_otsu
        st.session_state["seg_combine_strategy"] = segmentation.combine_strategy
        st.session_state["seg_adaptive_block_size"] = int(segmentation.adaptive_block_size)
        st.session_state["seg_adaptive_c"] = int(segmentation.adaptive_c)
        st.session_state["seg_morph_kernel"] = int(segmentation.morph_kernel)
        st.session_state["seg_apply_open"] = segmentation.apply_open
        st.session_state["seg_open_iterations"] = int(segmentation.open_iterations)
        st.session_state["seg_apply_close"] = segmentation.apply_close
        st.session_state["seg_close_iterations"] = int(segmentation.close_iterations)

    if contour:
        st.session_state["contour_enable"] = True
        st.session_state["contour_max_area"] = int(contour.max_area or 0)
        st.session_state["contour_min_aspect"] = float(contour.min_aspect_ratio or 0.3)
        st.session_state["contour_max_aspect"] = float(contour.max_aspect_ratio or 2.5)
        st.session_state["contour_min_fill"] = float(contour.min_fill_ratio or 0.2)
        st.session_state["contour_max_fill"] = float(contour.max_fill_ratio or 0.9)
    elif contour is None:
        st.session_state["contour_enable"] = False

    if step_flags:
        for key, value in step_flags.items():
            st.session_state[f"step_{key}"] = bool(value)

    if min_area_value is not None:
        st.session_state["min_area_slider"] = int(min_area_value)


def main() -> None:
    st.set_page_config(page_title="Đếm người cổ điển", layout="wide")
    st.title("Đếm người bằng xử lý ảnh cổ điển")
    st.caption(
        "Pipeline: chuyển xám → phân ngưỡng thích nghi → xử lý hình thái → contour."
    )
    render_pipeline_overview()

    initial_preprocess: PreprocessOptions | None = None
    initial_segmentation: SegmentationOptions | None = None
    initial_contour: ContourFilterOptions | None = None
    step_overrides: dict[str, bool] | None = None
    min_area_default = st.session_state.get("min_area_slider", 800)

    applied_config = render_config_import()
    if applied_config is not None:
        st.session_state["imported_config"] = applied_config
        (
            initial_preprocess,
            initial_segmentation,
            initial_contour,
            step_overrides,
            min_area_default,
        ) = _parse_config_payload(applied_config)
        _apply_config_to_session_state(
            initial_preprocess,
            initial_segmentation,
            initial_contour,
            step_overrides,
            min_area_default,
        )
    else:
        stored_config = st.session_state.get("imported_config")
        if isinstance(stored_config, dict):
            (
                initial_preprocess,
                initial_segmentation,
                initial_contour,
                step_overrides,
                min_area_default,
            ) = _parse_config_payload(stored_config)

    min_area = st.sidebar.slider(
        "Ngưỡng diện tích contour (pixel)",
        min_value=200,
        max_value=5000,
        value=int(min_area_default),
        step=50,
        help="Giữ lại contour lớn hơn ngưỡng này để giảm nhiễu từ vật thể nhỏ.",
        key="min_area_slider",
    )

    preprocess_options = render_preprocess_controls(initial=initial_preprocess)
    segmentation_options = render_segmentation_controls(initial=initial_segmentation)
    contour_options = render_contour_controls(initial=initial_contour)

    st.sidebar.markdown("### Hiển thị từng bước")
    step_options = [
        ("gray", "Ảnh grayscale", False),
        ("clahe", "Ảnh sau CLAHE", False),
        ("filtered", "Ảnh sau lọc nhiễu", False),
        ("binary_adaptive", "Ảnh nhị phân (adaptive)", False),
        ("binary_otsu", "Ảnh nhị phân (Otsu)", False),
        ("binary_combined", "Ảnh nhị phân kết hợp", False),
        ("binary_opened", "Ảnh sau morphology (open)", False),
        ("binary_mask", "Hiển thị mask nhị phân", True),
    ]
    step_flags = summarize_step_flags(step_options, overrides=step_overrides)

    default_detector_weights = Path("fasterrcnn_resnet50_fpn_coco.pth")
    default_backbone_weights = Path("resnet50_backbone.pth")
    detector, _, score_thresh, min_overlap, detector_config = render_detector_controls(
        default_detector_weights,
        default_backbone_weights,
        initial=None,
    )

    config_payload = {
        "min_area": min_area,
        "preprocess": vars(preprocess_options),
        "segmentation": vars(segmentation_options),
        "contour": vars(contour_options) if contour_options else None,
        "step_flags": step_flags,
    }
    render_config_download(config_payload)

    tab_image, tab_video = st.tabs(["Ảnh", "Video"])

    with tab_image:
        st.header("Xử lý ảnh tĩnh")
        image_file = st.file_uploader(
            "Chọn ảnh",
            type=["jpg", "jpeg", "png", "bmp"],
            key="image-uploader",
            help="Tải lên ảnh đầu vào định dạng phổ biến (JPG/PNG/BMP).",
        )

        if image_file is not None:
            try:
                image = load_image_from_upload(image_file)
                if detector is None:
                    result: CountResult = count_people_from_array(
                        image,
                        min_area=min_area,
                        preprocess_options=preprocess_options,
                        segmentation_options=segmentation_options,
                        contour_options=contour_options,
                    )
                else:
                    result = count_people_combined(
                        image,
                        detector=detector,
                        min_area=min_area,
                        score_thresh=score_thresh,
                        min_overlap=min_overlap,
                        preprocess_options=preprocess_options,
                        segmentation_options=segmentation_options,
                        contour_options=contour_options,
                    )
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.success(f"Phát hiện {result.count} người.")
                st.image(
                    _bgr_to_rgb(result.visualization),
                    caption="Ảnh sau phân tích",
                    width=600,
                )

                if result.steps:
                    selected_steps = [
                        (label, result.steps.get(key))
                        for key, label, _ in step_options
                        if step_flags.get(key) and result.steps.get(key) is not None
                    ]
                    if selected_steps:
                        cols = st.columns(len(selected_steps))
                        for col, (label, image_step) in zip(cols, selected_steps):
                            if image_step.ndim == 2:
                                col.image(
                                    image_step,
                                    caption=label,
                                    width=300,
                                    clamp=True,
                                )
                            else:
                                col.image(
                                    _bgr_to_rgb(image_step),
                                    caption=label,
                                    width=300,
                                )

                success, buffer = cv2.imencode(".png", result.visualization)
                if success:
                    st.download_button(
                        label="Tải ảnh kết quả",
                        data=buffer.tobytes(),
                        file_name="people_count_result.png",
                        mime="image/png",
                    )

                st.markdown("#### So sánh trực quan các phương pháp lọc nhiễu")
                st.caption("Chọn phương pháp và xem ảnh sau lọc cùng mask nhị phân để đối chiếu.")
                available_methods = available_blur_methods()
                default_candidates = [
                    preprocess_options.blur_method,
                    "gaussian",
                    "median",
                ]
                default_methods: list[str] = []
                for candidate in default_candidates:
                    if (
                        candidate in available_methods
                        and candidate not in default_methods
                    ):
                        default_methods.append(candidate)
                if not default_methods and available_methods:
                    default_methods.append(available_methods[0])

                comparison_methods = st.multiselect(
                    "Phương pháp cần hiển thị",
                    options=available_methods,
                    default=default_methods,
                    format_func=blur_method_label,
                    key="preprocess-comparison-selector",
                )
                if comparison_methods:
                    previews = build_preprocess_previews(
                        image,
                        min_area=min_area,
                        base_preprocess=preprocess_options,
                        segmentation_options=segmentation_options,
                        contour_options=contour_options,
                        methods=comparison_methods,
                    )
                    render_preprocess_comparison_gallery(previews, image_width=280)
                else:
                    st.info("Hãy chọn ít nhất một phương pháp để hiển thị ảnh so sánh.")

    with tab_video:
        st.header("Xử lý video")
        video_file = st.file_uploader(
            "Chọn video",
            type=["mp4", "mov", "avi", "mkv"],
            key="video-uploader",
            help="Tải lên video đầu vào để pipeline xử lý từng khung hình.",
        )

        if video_file is not None:
            with st.spinner("Đang xử lý video..."):
                progress_bar = st.progress(0)
                status_placeholder = st.empty()

                def update_progress(processed: int, total: int) -> None:
                    if total > 0:
                        progress = min(processed / total, 1.0)
                        status_placeholder.write(
                            f"Đang xử lý frame {processed}/{total}"
                        )
                    else:
                        progress = min((processed % 100) / 100.0, 0.99)
                        status_placeholder.write(f"Đang xử lý frame {processed}")
                    progress_bar.progress(int(progress * 100))

                try:
                    output_path, counts = process_video_upload(
                        video_file,
                        min_area=min_area,
                        detector=detector,
                        score_thresh=score_thresh,
                        min_overlap=min_overlap,
                        preprocess_options=preprocess_options,
                        segmentation_options=segmentation_options,
                        contour_options=contour_options,
                        progress_callback=update_progress,
                    )
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    progress_bar.progress(100)
                    status_placeholder.success("Đã xử lý xong video.")
                    if counts:
                        st.success(
                            f"Video đã xử lý xong ({len(counts)} khung hình). "
                            f"Số người trung bình: {mean(counts):.2f}, "
                            f"nhỏ nhất: {min(counts)}, lớn nhất: {max(counts)}."
                        )
                    else:
                        st.warning("Không đọc được khung hình nào trong video.")

                    st.video(str(output_path))

                    with open(output_path, "rb") as f:
                        st.download_button(
                            label="Tải video đã annotate",
                            data=f.read(),
                            file_name=Path(output_path).name,
                            mime="video/mp4",
                        )
                finally:
                    progress_bar.empty()
                    status_placeholder.empty()


if __name__ == "__main__":
    main()

