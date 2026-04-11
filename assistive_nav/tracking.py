from __future__ import annotations

from typing import Dict, List

from .models import DetectionRecord, TrackState
from .utils import bbox_iou, clamp


class IoUTracker:
    def __init__(self, iou_threshold: float, max_age_sec: float) -> None:
        self.iou_threshold = clamp(iou_threshold, 0.05, 0.95)
        self.max_age_sec = max(max_age_sec, 0.1)
        self.next_track_id = 1
        self.tracks: Dict[int, TrackState] = {}

    def _prune_stale(self, current_time: float) -> None:
        stale_ids = [
            track_id
            for track_id, state in self.tracks.items()
            if (current_time - state.last_seen) > self.max_age_sec
        ]
        for track_id in stale_ids:
            del self.tracks[track_id]

    def update(self, detections: List[DetectionRecord], timestamp: float) -> List[DetectionRecord]:
        if not detections:
            self._prune_stale(timestamp)
            return detections

        used_track_ids = set()
        for det in detections:
            best_track_id = -1
            best_iou = 0.0

            for track_id, state in self.tracks.items():
                if state.label != det.label or track_id in used_track_ids:
                    continue

                iou = bbox_iou(det.bbox, state.bbox)
                if iou >= self.iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_track_id = track_id

            if best_track_id < 0:
                best_track_id = self.next_track_id
                self.next_track_id += 1
                self.tracks[best_track_id] = TrackState(
                    track_id=best_track_id,
                    label=det.label,
                    bbox=det.bbox,
                    last_seen=timestamp,
                )
            else:
                state = self.tracks[best_track_id]
                state.bbox = det.bbox
                state.last_seen = timestamp

            used_track_ids.add(best_track_id)
            det.track_id = best_track_id

        self._prune_stale(timestamp)
        return detections
