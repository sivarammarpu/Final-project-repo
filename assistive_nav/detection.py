from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image
from transformers import pipeline
from ultralytics import YOLO

from .models import DetectionRecord, RawDetection
from .utils import clamp


class YOLO11Detector:
    def __init__(
        self,
        model_name: str,
        conf_threshold: float,
        img_size: int,
        device: str,
        use_half: bool,
        track_enabled: bool,
        tracker_config: str,
    ) -> None:
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold
        self.img_size = img_size
        self.device = device
        self.use_half = bool(use_half and device.startswith("cuda"))
        self.track_enabled = track_enabled
        self.tracker_config = tracker_config

        if self.device.startswith("cuda"):
            self.model.to(self.device)

    def detect(self, frame: np.ndarray) -> List[RawDetection]:
        if self.track_enabled:
            results = self.model.track(
                source=frame,
                persist=True,
                conf=self.conf_threshold,
                imgsz=self.img_size,
                tracker=self.tracker_config,
                device=self.device,
                half=self.use_half,
                verbose=False,
            )
        else:
            results = self.model.predict(
                source=frame,
                conf=self.conf_threshold,
                imgsz=self.img_size,
                device=self.device,
                half=self.use_half,
                verbose=False,
            )

        if not results:
            return []

        result = results[0]
        if result.boxes is None:
            return []

        output: List[RawDetection] = []
        names = result.names
        boxes = result.boxes
        xyxy = boxes.xyxy.detach().cpu().numpy()
        cls_ids = boxes.cls.detach().cpu().numpy().astype(int)
        confs = boxes.conf.detach().cpu().numpy()

        if boxes.id is not None:
            track_ids = boxes.id.detach().cpu().numpy().astype(int)
        else:
            track_ids = np.full(len(xyxy), -1, dtype=int)

        for idx in range(len(xyxy)):
            cls_idx = int(cls_ids[idx])
            conf = float(confs[idx])
            x1, y1, x2, y2 = xyxy[idx].tolist()
            output.append(
                RawDetection(
                    label=str(names.get(cls_idx, f"class_{cls_idx}")),
                    confidence=conf,
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    track_id=int(track_ids[idx]),
                )
            )
        return output


class DepthEstimatorV2:
    def __init__(
        self,
        model_name: str,
        max_depth_m: float,
        invert_depth: bool = True,
        norm_low_pct: float = 5.0,
        norm_high_pct: float = 95.0,
        calibration_ref_depth: float = 0.0,
        calibration_ref_distance: float = 0.0,
        hf_device: int = -1,
    ) -> None:
        self.model = pipeline("depth-estimation", model=model_name, device=hf_device)
        self.max_depth_m = max_depth_m
        self.invert_depth = invert_depth
        self.norm_low_pct = clamp(norm_low_pct, 0.0, 90.0)
        self.norm_high_pct = clamp(norm_high_pct, 10.0, 100.0)
        if self.norm_high_pct <= self.norm_low_pct:
            self.norm_high_pct = min(100.0, self.norm_low_pct + 5.0)

        if calibration_ref_depth > 0 and calibration_ref_distance > 0:
            self.calibration_scale = calibration_ref_distance / calibration_ref_depth
        else:
            self.calibration_scale = 1.0

    @property
    def effective_max_depth_m(self) -> float:
        return self.max_depth_m * self.calibration_scale

    def estimate_depth_map(self, frame: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        depth_result = self.model(Image.fromarray(rgb))

        depth = np.asarray(depth_result["depth"], dtype=np.float32)
        depth = cv2.resize(
            depth,
            (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_CUBIC,
        )

        low_value = float(np.percentile(depth, self.norm_low_pct))
        high_value = float(np.percentile(depth, self.norm_high_pct))
        if high_value > low_value:
            depth = (depth - low_value) / (high_value - low_value)
        else:
            depth -= depth.min()
            max_value = depth.max()
            if max_value > 0:
                depth /= max_value

        depth = np.clip(depth, 0.0, 1.0)

        if self.invert_depth:
            depth = 1.0 - depth

        depth_m = 0.25 + depth * (self.max_depth_m - 0.25)
        if self.calibration_scale != 1.0:
            depth_m *= self.calibration_scale
        depth_m = np.clip(depth_m, 0.25, self.effective_max_depth_m)
        return depth_m


def estimate_object_depth(depth_map: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = bbox
    h, w = depth_map.shape[:2]

    x1 = int(clamp(x1, 0, w - 1))
    x2 = int(clamp(x2, 1, w))
    y1 = int(clamp(y1, 0, h - 1))
    y2 = int(clamp(y2, 1, h))

    if x2 <= x1 or y2 <= y1:
        return float(depth_map.mean())

    box_w = x2 - x1
    box_h = y2 - y1

    # Use center area of bounding box for more stable depth.
    rx1 = x1 + box_w // 4
    rx2 = x2 - box_w // 4
    ry1 = y1 + box_h // 4
    ry2 = y2 - box_h // 4

    roi = depth_map[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        roi = depth_map[y1:y2, x1:x2]
    if roi.size == 0:
        return float(depth_map.mean())

    return float(np.median(roi))


def analyze_frame(
    frame: np.ndarray,
    timestamp: float,
    detector: YOLO11Detector,
    depth_estimator: DepthEstimatorV2,
    cached_depth_map: np.ndarray | None,
    refresh_depth_map: bool,
) -> Tuple[List[DetectionRecord], np.ndarray | None]:
    detections = detector.detect(frame)

    depth_map = cached_depth_map
    if refresh_depth_map or depth_map is None:
        depth_map = depth_estimator.estimate_depth_map(frame)
    elif depth_map.shape[:2] != frame.shape[:2]:
        depth_map = depth_estimator.estimate_depth_map(frame)

    if not detections or depth_map is None:
        return [], depth_map

    height, width = frame.shape[:2]

    analyzed: List[DetectionRecord] = []
    for item in detections:
        x1, _, x2, _ = item.bbox
        cx_norm = clamp(((x1 + x2) / 2.0) / max(width, 1), 0.0, 1.0)
        analyzed.append(
            DetectionRecord(
                label=item.label,
                confidence=item.confidence,
                depth_m=estimate_object_depth(depth_map, item.bbox),
                cx_norm=cx_norm,
                bbox=item.bbox,
                timestamp=timestamp,
                track_id=item.track_id,
            )
        )
    return analyzed, depth_map
