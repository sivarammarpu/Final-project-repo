from __future__ import annotations

from typing import Tuple

import torch


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def resolve_compute_device(requested_device: str) -> Tuple[str, int, bool]:
    value = requested_device.strip().lower()

    if value == "auto":
        if torch.cuda.is_available():
            return "cuda:0", 0, True
        return "cpu", -1, False

    if value.startswith("cuda"):
        if not torch.cuda.is_available():
            print("CUDA requested but unavailable. Falling back to CPU.")
            return "cpu", -1, False

        if value == "cuda":
            return "cuda:0", 0, True

        try:
            device_index = int(value.split(":", 1)[1])
        except (IndexError, ValueError):
            device_index = 0

        available_devices = torch.cuda.device_count()
        if available_devices <= 0:
            return "cpu", -1, False

        if device_index < 0 or device_index >= available_devices:
            print(
                f"Requested {value}, but only {available_devices} CUDA device(s) found. "
                "Using cuda:0."
            )
            device_index = 0

        return f"cuda:{device_index}", device_index, True

    if value != "cpu":
        print(f"Unknown device '{requested_device}'. Falling back to CPU.")
    return "cpu", -1, False


def sector_from_center(cx_norm: float) -> str:
    if cx_norm < 0.33:
        return "left"
    if cx_norm > 0.67:
        return "right"
    return "center"


def center_priority(cx_norm: float) -> float:
    return 1.0 - min(abs(cx_norm - 0.5) / 0.5, 1.0)


def bbox_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    intersection = inter_w * inter_h
    if intersection <= 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0

    return intersection / union
