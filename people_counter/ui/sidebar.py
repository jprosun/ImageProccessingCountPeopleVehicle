"""Sidebar helpers for configuring the Streamlit app."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import streamlit as st
import torch

from ..algorithms.contours import ContourFilterOptions
from ..preprocessing import PreprocessOptions
from ..segmentation import SegmentationOptions
from .layout import BLUR_METHOD_CHOICES, blur_method_label


@st.cache_resource(show_spinner=False)
def load_cached_detector(
    weights_path: str,
    backbone_path: str | None,
    device: str,
):
    """Load the Faster R-CNN detector once per session."""
    from ..algorithms.detection import load_faster_rcnn  # local import to avoid eager torch usage

    weights = Path(weights_path)
    if not weights.exists():
        raise FileNotFoundError(f"Không tìm thấy trọng số detector: {weights}")
    backbone = None
    if backbone_path:
        backbone_candidate = Path(backbone_path)
        if not backbone_candidate.exists():
            raise FileNotFoundError(f"Không tìm thấy backbone: {backbone_candidate}")
        backbone = backbone_candidate
    return load_faster_rcnn(weights, backbone_path=backbone, device=device)


def render_config_import() -> Optional[dict[str, object]]:
    """Allow uploading a JSON config and return it when the user applies."""
    st.sidebar.markdown("### Nạp cấu hình")
    uploaded = st.sidebar.file_uploader(
        "Chọn file cấu hình (.json)",
        type=["json"],
        key="config_import_uploader",
        help="Tải lên file JSON đã lưu trước đó để áp dụng tham số.",
    )
    if uploaded is None:
        return None

    try:
        raw = uploaded.getvalue().decode("utf-8")
        parsed = json.loads(raw)
    except Exception as exc:  # pylint: disable=broad-except
        st.sidebar.error(f"Không đọc được JSON: {exc}")
        return None

    st.sidebar.caption("File hợp lệ. Nhấn nút bên dưới để áp dụng tham số.")
    if st.sidebar.button("Áp dụng cấu hình đã tải", key="apply-config-button"):
        return parsed
    return None


def render_preprocess_controls(
    initial: PreprocessOptions | None = None,
) -> PreprocessOptions:
    """Render sliders for preprocessing options and return the configuration."""
    init = initial or PreprocessOptions()
    st.sidebar.markdown("### Tiền xử lý cổ điển")
    use_clahe = st.sidebar.checkbox(
        "Áp dụng CLAHE",
        value=init.use_clahe,
        help="Cân bằng histogram cục bộ để tăng tương phản ở vùng tối/sáng.",
        key="pre_use_clahe",
    )
    clahe_clip = st.sidebar.slider(
        "CLAHE clip limit",
        min_value=1.0,
        max_value=6.0,
        value=float(init.clahe_clip_limit),
        step=0.5,
        disabled=not use_clahe,
        help="Giới hạn cắt histogram; càng cao càng tăng tương phản mạnh, dễ nhiễu.",
        key="pre_clahe_clip",
    )
    clahe_grid = st.sidebar.slider(
        "CLAHE grid size",
        min_value=4,
        max_value=16,
        value=int(init.clahe_grid_size),
        step=2,
        disabled=not use_clahe,
        help="Kích thước ô CLAHE; nhỏ hơn tập trung vào chi tiết cục bộ hơn.",
        key="pre_clahe_grid",
    )

    blur_keys = [choice[0] for choice in BLUR_METHOD_CHOICES]
    default_blur = init.blur_method if init.blur_method in blur_keys else blur_keys[0]
    blur_method = st.sidebar.selectbox(
        "Phương pháp làm mịn",
        options=blur_keys,
        index=blur_keys.index(default_blur),
        format_func=blur_method_label,
        help="Chọn kỹ thuật khử nhiễu trước khi phân ngưỡng.",
        key="pre_blur_method",
    )

    blur_ksize = init.blur_ksize
    bilateral_d = init.bilateral_d
    bilateral_sigma_color = init.bilateral_sigma_color
    bilateral_sigma_space = init.bilateral_sigma_space
    nlm_h = init.nlm_h
    nlm_template_size = init.nlm_template_size
    nlm_search_size = init.nlm_search_size

    if blur_method in {"gaussian", "median"}:
        blur_ksize = st.sidebar.slider(
            "Kích thước kernel (Gaussian/Median)",
            min_value=3,
            max_value=15,
            value=int(init.blur_ksize),
            step=2,
            help="Kernel càng lớn càng làm mờ mạnh, giảm nhiễu nhưng mất chi tiết.",
            key="pre_blur_ksize",
        )
    elif blur_method == "bilateral":
        bilateral_d = st.sidebar.slider(
            "Bilateral d",
            min_value=3,
            max_value=15,
            value=int(init.bilateral_d),
            step=2,
            help="Đường kính vùng lọc Bilateral; lớn hơn làm mịn mạnh hơn.",
            key="pre_bilateral_d",
        )
        bilateral_sigma_color = st.sidebar.slider(
            "Bilateral sigmaColor",
            min_value=10,
            max_value=150,
            value=int(init.bilateral_sigma_color),
            step=5,
            help="Điều khiển độ nhạy theo màu; cao hơn giữ cạnh tốt hơn nhưng ít khử nhiễu.",
            key="pre_bilateral_sigma_color",
        )
        bilateral_sigma_space = st.sidebar.slider(
            "Bilateral sigmaSpace",
            min_value=10,
            max_value=150,
            value=int(init.bilateral_sigma_space),
            step=5,
            help="Phạm vi không gian của Bilateral; cao hơn kết hợp nhiều pixel hơn.",
            key="pre_bilateral_sigma_space",
        )
    elif blur_method == "fastnlmeans":
        nlm_h = st.sidebar.slider(
            "Non-local Means h",
            min_value=1,
            max_value=30,
            value=int(init.nlm_h),
            step=1,
            help="Biên độ khử nhiễu; càng cao càng làm mịn mạnh nhưng dễ mất chi tiết.",
            key="pre_nlm_h",
        )
        nlm_template_size = st.sidebar.slider(
            "Non-local Means template size",
            min_value=3,
            max_value=11,
            value=int(init.nlm_template_size),
            step=2,
            help="Kích thước patch so sánh; patch lớn hơn nhạy với cấu trúc rộng.",
            key="pre_nlm_template",
        )
        nlm_search_size = st.sidebar.slider(
            "Non-local Means search size",
            min_value=7,
            max_value=31,
            value=int(init.nlm_search_size),
            step=2,
            help="Vùng tìm kiếm patch tương tự; lớn hơn cho phép tái sử dụng nhiều thông tin.",
            key="pre_nlm_search",
        )

    return PreprocessOptions(
        use_clahe=use_clahe,
        clahe_clip_limit=clahe_clip,
        clahe_grid_size=clahe_grid,
        blur_method=blur_method,
        blur_ksize=blur_ksize,
        bilateral_d=bilateral_d,
        bilateral_sigma_color=bilateral_sigma_color,
        bilateral_sigma_space=bilateral_sigma_space,
        nlm_h=nlm_h,
        nlm_template_size=nlm_template_size,
        nlm_search_size=nlm_search_size,
    )


def render_segmentation_controls(
    initial: SegmentationOptions | None = None,
) -> SegmentationOptions:
    """Render segmentation settings and return the configuration."""
    init = initial or SegmentationOptions()
    st.sidebar.markdown("### Phân ngưỡng & Hình thái")
    primary_method_label_map = {
        "adaptive_mean": "Adaptive - Mean",
        "adaptive_gaussian": "Adaptive - Gaussian",
        "otsu": "Otsu",
        "manual": "Ngưỡng cố định",
    }
    method_keys = list(primary_method_label_map.keys())
    default_method = init.primary_method if init.primary_method in method_keys else method_keys[0]
    primary_method = st.sidebar.selectbox(
        "Phương pháp chính",
        options=method_keys,
        index=method_keys.index(default_method),
        format_func=lambda key: primary_method_label_map[key],
        help="Chọn thuật toán phân ngưỡng để tách foreground–background.",
        key="seg_primary_method",
    )

    manual_threshold = init.manual_threshold
    if primary_method == "manual":
        manual_threshold = st.sidebar.slider(
            "Giá trị ngưỡng (0-255)",
            min_value=0,
            max_value=255,
            value=int(init.manual_threshold if init.manual_threshold is not None else 128),
            step=1,
            help="Ngưỡng cố định; giá trị thấp giữ lại nhiều vùng sáng hơn.",
            key="seg_manual_threshold",
        )
    else:
        manual_threshold = None

    combine_with_otsu = st.sidebar.checkbox(
        "Kết hợp thêm Otsu",
        value=init.combine_with_otsu,
        disabled=primary_method == "otsu",
        help="Hợp nhất mask Otsu để tăng độ ổn định trong điều kiện ánh sáng khó.",
        key="seg_combine_with_otsu",
    )
    combine_strategy_choices = ["and", "or"]
    combine_strategy = st.sidebar.selectbox(
        "Chiến lược kết hợp",
        options=[("and", "Giao (AND)"), ("or", "Hợp (OR)")],
        index=combine_strategy_choices.index(init.combine_strategy)
        if init.combine_strategy in combine_strategy_choices
        else 0,
        format_func=lambda opt: opt[1],
        disabled=not combine_with_otsu,
        help="Chọn cách hợp nhất mask: AND siết chặt, OR nới lỏng vùng foreground.",
        key="seg_combine_strategy",
    )[0]

    adaptive_block_size = st.sidebar.slider(
        "Kích thước block Adaptive",
        min_value=5,
        max_value=41,
        value=int(init.adaptive_block_size),
        step=2,
        disabled=primary_method not in {"adaptive_mean", "adaptive_gaussian"},
        help="Kích thước vùng local khi tính adaptive threshold; lớn hơn làm mượt hơn.",
        key="seg_adaptive_block_size",
    )
    adaptive_c = st.sidebar.slider(
        "Hệ số C (Adaptive)",
        min_value=-10,
        max_value=10,
        value=int(init.adaptive_c),
        step=1,
        disabled=primary_method not in {"adaptive_mean", "adaptive_gaussian"},
        help="Điều chỉnh độ lệch ngưỡng; tăng/giảm để kiểm soát vùng foreground.",
        key="seg_adaptive_c",
    )

    morph_kernel = st.sidebar.slider(
        "Kernel morphology",
        min_value=1,
        max_value=11,
        value=int(init.morph_kernel),
        step=2,
        help="Kích thước kernel hình thái; lớn hơn tác động mạnh hơn lên mask.",
        key="seg_morph_kernel",
    )
    apply_open = st.sidebar.checkbox(
        "Áp dụng mở (open)",
        value=init.apply_open,
        help="Loại bỏ nhiễu nhỏ bằng phép co giãn rồi giãn nở.",
        key="seg_apply_open",
    )
    open_iterations = st.sidebar.slider(
        "Số lần open",
        min_value=1,
        max_value=5,
        value=int(init.open_iterations),
        step=1,
        disabled=not apply_open,
        help="Lặp lại phép open; cao hơn làm sạch mạnh hơn nhưng dễ mất chi tiết.",
        key="seg_open_iterations",
    )
    apply_close = st.sidebar.checkbox(
        "Áp dụng đóng (close)",
        value=init.apply_close,
        help="Lấp lỗ nhỏ trong mask bằng phép giãn rồi co.",
        key="seg_apply_close",
    )
    close_iterations = st.sidebar.slider(
        "Số lần close",
        min_value=1,
        max_value=5,
        value=int(init.close_iterations),
        step=1,
        disabled=not apply_close,
        help="Lặp lại phép close; cao hơn lấp lỗ tốt hơn nhưng dễ nối vùng gần nhau.",
        key="seg_close_iterations",
    )

    return SegmentationOptions(
        primary_method=primary_method,
        adaptive_block_size=adaptive_block_size,
        adaptive_c=adaptive_c,
        combine_with_otsu=combine_with_otsu,
        combine_strategy=combine_strategy,
        manual_threshold=manual_threshold,
        morph_kernel=morph_kernel,
        apply_open=apply_open,
        open_iterations=open_iterations,
        apply_close=apply_close,
        close_iterations=close_iterations,
    )


def render_contour_controls(
    initial: ContourFilterOptions | None = None,
) -> Optional[ContourFilterOptions]:
    """Render contour filtering section and return options if enabled."""
    st.sidebar.markdown("### Lọc contour")
    enable_contour_filter = st.sidebar.checkbox(
        "Bật lọc hình dạng",
        value=initial is not None,
        help="Loại bỏ contour không phù hợp theo diện tích, tỉ lệ, độ đặc.",
        key="contour_enable",
    )
    if not enable_contour_filter:
        return None

    init = initial or ContourFilterOptions()

    max_area_val = st.sidebar.number_input(
        "Diện tích tối đa (0 = bỏ qua)",
        min_value=0,
        max_value=1000000,
        value=int(init.max_area or 0),
        step=100,
        help="Giới hạn contour quá lớn; nhập 0 để bỏ qua điều kiện này.",
        key="contour_max_area",
    )
    min_aspect = st.sidebar.slider(
        "Tỉ lệ rộng/cao tối thiểu",
        min_value=0.1,
        max_value=3.0,
        value=float(init.min_aspect_ratio or 0.3),
        step=0.05,
        help="Giới hạn contour quá hẹp; tăng nếu muốn loại bỏ đối tượng mảnh.",
        key="contour_min_aspect",
    )
    max_aspect = st.sidebar.slider(
        "Tỉ lệ rộng/cao tối đa",
        min_value=0.5,
        max_value=4.0,
        value=float(init.max_aspect_ratio or 2.5),
        step=0.05,
        help="Giới hạn contour quá dẹt; giảm nếu muốn loại bỏ đối tượng quá rộng.",
        key="contour_max_aspect",
    )
    min_fill = st.sidebar.slider(
        "Mật độ pixel tối thiểu",
        min_value=0.0,
        max_value=1.0,
        value=float(init.min_fill_ratio or 0.2),
        step=0.05,
        help="Tối thiểu phần trăm vùng mask được lấp đầy trong bounding box.",
        key="contour_min_fill",
    )
    max_fill = st.sidebar.slider(
        "Mật độ pixel tối đa",
        min_value=0.1,
        max_value=1.0,
        value=float(init.max_fill_ratio or 0.9),
        step=0.05,
        help="Giới hạn contour quá đặc; giảm để loại bỏ vùng mask quá kín.",
        key="contour_max_fill",
    )
    return ContourFilterOptions(
        max_area=max_area_val or None,
        min_aspect_ratio=min_aspect,
        max_aspect_ratio=max_aspect,
        min_fill_ratio=min_fill,
        max_fill_ratio=max_fill,
    )


def render_detector_controls(
    default_detector_weights: Path,
    default_backbone_weights: Path,
    initial: Optional[dict[str, object]] = None,
) -> tuple[Optional[object], Optional[str], float, float, dict[str, object]]:
    """Render detector-related controls, returning detector info and config."""
    init = initial or {}
    st.sidebar.markdown("### Detector (tuỳ chọn)")
    use_detector = st.sidebar.checkbox(
        "Bật hỗ trợ Faster R-CNN",
        value=bool(init.get("enabled", False)),
        help="Kết hợp detector học sâu để cải thiện đếm người.",
        key="det_use",
    )
    detector = None
    detector_error = None
    score_thresh = float(init.get("score_thresh", 0.5))
    min_overlap = float(init.get("min_overlap", 0.1))
    detector_weight_path = str(init.get("weights_path") or "")
    backbone_weight_path = str(init.get("backbone_path") or "")
    device = str(init.get("device") or "cpu")

    if use_detector:
        weight_default_str = (
            detector_weight_path
            if detector_weight_path
            else str(default_detector_weights) if default_detector_weights.exists() else ""
        )
        backbone_default_str = (
            backbone_weight_path
            if backbone_weight_path
            else str(default_backbone_weights) if default_backbone_weights.exists() else ""
        )
        detector_weight_path = st.sidebar.text_input(
            "Đường dẫn trọng số Faster R-CNN (.pth)",
            value=weight_default_str,
            help="Đường dẫn file trọng số đã huấn luyện của detector.",
            key="det_weight_path",
        )
        backbone_weight_path = st.sidebar.text_input(
            "Đường dẫn backbone ResNet50 (.pth, tùy chọn)",
            value=backbone_default_str,
            help="Đường dẫn trọng số backbone nếu cần khởi tạo tùy chỉnh.",
            key="det_backbone_path",
        )

        available_devices = ["cpu"]
        if torch.cuda.is_available():
            available_devices.append("cuda")
        if device not in available_devices:
            device = available_devices[0]
        device = st.sidebar.selectbox(
            "Thiết bị chạy detector",
            options=available_devices,
            index=available_devices.index(device),
            help="Chọn CPU hoặc GPU (nếu có) để chạy mô hình phát hiện.",
            key="det_device",
        )

        score_thresh = st.sidebar.slider(
            "Ngưỡng điểm tin cậy",
            min_value=0.1,
            max_value=0.9,
            value=score_thresh,
            step=0.05,
            help="Bỏ qua dự đoán có độ tin cậy thấp hơn ngưỡng này.",
            key="det_score_thresh",
        )
        min_overlap = st.sidebar.slider(
            "Ngưỡng overlap mask-box",
            min_value=0.0,
            max_value=0.5,
            value=min_overlap,
            step=0.05,
            help="Yêu cầu diện tích chồng lấn giữa mask và bbox tối thiểu để chấp nhận.",
            key="det_min_overlap",
        )

        if detector_weight_path:
            try:
                detector = load_cached_detector(
                    detector_weight_path,
                    backbone_weight_path or None,
                    device,
                )
            except Exception as exc:  # pylint: disable=broad-except
                detector_error = str(exc)
        else:
            detector_error = "Chưa cung cấp đường dẫn trọng số detector."

    if detector_error:
        st.sidebar.error(detector_error)

    detector_config = {
        "enabled": use_detector,
        "weights_path": detector_weight_path,
        "backbone_path": backbone_weight_path,
        "device": device,
        "score_thresh": score_thresh,
        "min_overlap": min_overlap,
    }
    return detector, detector_error, score_thresh, min_overlap, detector_config


def render_config_download(config_payload: dict[str, object]) -> None:
    """Render configuration download section."""
    st.sidebar.markdown("### Lưu cấu hình")
    config_filename = st.sidebar.text_input(
        "Tên file cấu hình",
        value="people_counter_config.json",
        help="Tên file JSON lưu lại toàn bộ tham số hiện tại.",
        key="config_download_filename",
    )
    config_json = json.dumps(config_payload, ensure_ascii=False, indent=2)
    st.sidebar.download_button(
        label="Tải cấu hình hiện tại",
        data=config_json.encode("utf-8"),
        file_name=config_filename or "people_counter_config.json",
        mime="application/json",
        key="download-config-button",
        help="Xuất cấu hình dưới dạng JSON để chia sẻ hoặc dùng lại sau.",
    )

