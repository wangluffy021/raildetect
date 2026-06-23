"""Drawing helpers for inference results."""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from rail_obstacle_detect.constants import CLASS_NAMES


def color_for_class(class_id: int) -> tuple[int, int, int]:
    """Generate a stable BGR color for a class id."""
    palette = {
        0: (60, 179, 113),
        1: (0, 140, 255),
        2: (255, 99, 71),
        3: (180, 105, 255),
        4: (0, 215, 255),
    }
    return palette.get(class_id, (255, 255, 255))


def draw_detections(
    image: np.ndarray,
    boxes: Iterable[tuple[int, int, int, int]],
    class_ids: Iterable[int],
    confidences: Iterable[float],
) -> np.ndarray:
    """Draw boxes and confidence labels onto an image."""
    rendered = image.copy()

    for box, class_id, conf in zip(boxes, class_ids, confidences):
        x1, y1, x2, y2 = box
        color = color_for_class(class_id)
        class_name = CLASS_NAMES.get(class_id, f"class_{class_id}")
        label = f"{class_name} {conf:.2f}"

        cv2.rectangle(rendered, (x1, y1), (x2, y2), color, 2)

        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            2,
        )
        label_top = max(0, y1 - text_h - baseline - 6)
        label_bottom = y1
        cv2.rectangle(
            rendered,
            (x1, label_top),
            (x1 + text_w + 8, label_bottom),
            color,
            thickness=-1,
        )
        cv2.putText(
            rendered,
            label,
            (x1 + 4, label_bottom - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    return rendered
