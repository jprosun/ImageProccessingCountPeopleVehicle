"""Visualization helpers."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


def draw_results(
    image: np.ndarray,
    contours: List[np.ndarray],
    count: int,
    boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    scores: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Draw contours and count label on a copy of the image."""
    output = image.copy()
    cv2.drawContours(output, contours, -1, (0, 255, 0), 2)

    if boxes:
        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            cv2.rectangle(output, (x1, y1), (x2, y2), (255, 0, 0), 2)
            if scores and idx < len(scores):
                cv2.putText(
                    output,
                    f"{scores[idx]:.2f}",
                    (x1, max(y1 - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    1,
                    cv2.LINE_AA,
                )

    cv2.putText(
        output,
        f"People: {count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    return output

