"""Object detection algorithms (Faster R-CNN, etc.)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection import fasterrcnn_resnet50_fpn


def _require_torchvision() -> None:
    """Check if torchvision is available."""
    if fasterrcnn_resnet50_fpn is None:
        raise ImportError("Không tìm thấy torchvision. Cài đặt torch + torchvision trước.")


def load_faster_rcnn(
    weights_path: Path,
    backbone_path: Optional[Path] = None,
    device: str = "cpu",
) -> FasterRCNN:
    """
    Load Faster R-CNN model with custom weights.

    Args:
        weights_path: Path to model weights file
        backbone_path: Optional path to backbone weights
        device: Device to load model on (default: "cpu")

    Returns:
        Loaded and configured Faster R-CNN model
    """
    _require_torchvision()

    model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)

    if backbone_path is not None:
        backbone_state = torch.load(str(backbone_path), map_location=device)
        model.backbone.body.load_state_dict(backbone_state, strict=False)

    state_dict = torch.load(str(weights_path), map_location=device)
    model.load_state_dict(state_dict, strict=False)

    model.to(device)
    model.eval()
    return model


def _prepare_tensor(image: np.ndarray, device: torch.device) -> torch.Tensor:
    """Prepare image array as tensor for model input."""
    tensor = torch.from_numpy(image[:, :, ::-1].copy()).float().permute(2, 0, 1) / 255.0
    return tensor.to(device)


@torch.no_grad()
def detect_people(
    model: FasterRCNN,
    image: np.ndarray,
    score_thresh: float = 0.5,
) -> List[Tuple[Tuple[int, int, int, int], float]]:
    """
    Run detection and return person bounding boxes with scores.

    Args:
        model: Faster R-CNN model
        image: Input image as numpy array (BGR format)
        score_thresh: Minimum confidence score threshold (default: 0.5)

    Returns:
        List of tuples: ((x1, y1, x2, y2), score) for each detected person
    """
    device = next(model.parameters()).device
    tensor = _prepare_tensor(image, device)
    outputs = model([tensor])[0]

    boxes = outputs["boxes"].detach().cpu().numpy()
    labels = outputs["labels"].detach().cpu().numpy()
    scores = outputs["scores"].detach().cpu().numpy()

    detections: List[Tuple[Tuple[int, int, int, int], float]] = []
    for box, label, score in zip(boxes, labels, scores):
        if int(label) != 1 or float(score) < score_thresh:
            continue
        x1, y1, x2, y2 = box.astype(int)
        detections.append(((x1, y1, x2, y2), float(score)))
    return detections

