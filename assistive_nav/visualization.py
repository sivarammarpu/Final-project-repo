from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from .models import DetectionRecord, PriorityItem
from .utils import sector_from_center


def sector_color(sector: str) -> Tuple[int, int, int]:
    if sector == "left":
        return (240, 180, 60)
    if sector == "right":
        return (80, 170, 255)
    return (90, 255, 120)


def draw_overlay(
    frame: np.ndarray,
    detections: List[DetectionRecord],
    priorities: List[PriorityItem],
) -> np.ndarray:
    output = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        sector = sector_from_center(det.cx_norm)
        color = sector_color(sector)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        if det.track_id >= 0:
            track_text = f"id:{det.track_id} "
        else:
            track_text = ""
        label = f"{track_text}{det.label} | {det.depth_m:.2f}m | {det.confidence:.2f}"
        text_y = max(18, y1 - 8)
        cv2.putText(
            output,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

    y = 24
    cv2.putText(
        output,
        "Top Priority Objects",
        (10, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    y += 28

    for idx, item in enumerate(priorities[:3], start=1):
        line = (
            f"{idx}. {item.label} | {item.sector} | "
            f"depth={item.distance_m:.2f}m | priority={item.score:.1f}"
        )
        cv2.putText(
            output,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (80, 255, 120),
            2,
            cv2.LINE_AA,
        )
        y += 24

    return output
