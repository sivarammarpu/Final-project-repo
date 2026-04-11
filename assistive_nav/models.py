from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


CLASS_RISK: Dict[str, float] = {
    "person": 1.0,
    "bicycle": 0.85,
    "motorcycle": 0.9,
    "car": 0.95,
    "bus": 0.95,
    "truck": 0.95,
    "dog": 0.8,
    "cat": 0.65,
    "chair": 0.7,
    "bench": 0.7,
    "table": 0.65,
    "stroller": 0.9,
}


@dataclass
class RawDetection:
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    track_id: int = -1


@dataclass
class DetectionRecord:
    label: str
    confidence: float
    depth_m: float
    cx_norm: float
    bbox: Tuple[int, int, int, int]
    timestamp: float
    track_id: int = -1


@dataclass
class FrameAnalysis:
    timestamp: float
    frame_id: int
    detections: List[DetectionRecord]


@dataclass
class ObjectAggregate:
    label: str
    sector: str
    confidences: List[float] = field(default_factory=list)
    center_scores: List[float] = field(default_factory=list)
    long_depths: List[float] = field(default_factory=list)
    short_depths: List[float] = field(default_factory=list)
    long_count: int = 0
    short_count: int = 0


@dataclass
class PriorityItem:
    key: str
    label: str
    sector: str
    score: float
    distance_m: float
    approach_score: float
    long_count: int
    short_count: int


@dataclass
class TrackState:
    track_id: int
    label: str
    bbox: Tuple[int, int, int, int]
    last_seen: float
