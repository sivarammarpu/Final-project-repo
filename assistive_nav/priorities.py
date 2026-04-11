from __future__ import annotations

from statistics import mean
from typing import Dict, List

from .models import CLASS_RISK, DetectionRecord, ObjectAggregate, PriorityItem
from .utils import center_priority, clamp, sector_from_center


def calculate_priorities(
    long_window_records: List[DetectionRecord],
    short_window_records: List[DetectionRecord],
    max_depth_m: float,
) -> List[PriorityItem]:
    aggregates: Dict[str, ObjectAggregate] = {}

    def get_aggregate(record: DetectionRecord, sector: str) -> ObjectAggregate:
        if record.track_id >= 0:
            key = f"{record.label}:track_{record.track_id}"
        else:
            key = f"{record.label}:{sector}"

        if key not in aggregates:
            aggregates[key] = ObjectAggregate(label=record.label, sector=sector)
        else:
            aggregates[key].sector = sector

        return aggregates[key]

    for rec in long_window_records:
        sector = sector_from_center(rec.cx_norm)
        agg = get_aggregate(rec, sector)
        agg.long_count += 1
        agg.long_depths.append(rec.depth_m)
        agg.confidences.append(rec.confidence)
        agg.center_scores.append(center_priority(rec.cx_norm))

    for rec in short_window_records:
        sector = sector_from_center(rec.cx_norm)
        agg = get_aggregate(rec, sector)
        agg.short_count += 1
        agg.short_depths.append(rec.depth_m)
        agg.confidences.append(rec.confidence)
        agg.center_scores.append(center_priority(rec.cx_norm))

    priorities: List[PriorityItem] = []
    for key, agg in aggregates.items():
        long_depth = mean(agg.long_depths) if agg.long_depths else None
        short_depth = mean(agg.short_depths) if agg.short_depths else None

        distance_m = short_depth if short_depth is not None else long_depth
        if distance_m is None:
            continue

        near_score = clamp(1.0 - (distance_m / max(max_depth_m, 0.1)), 0.0, 1.0)
        center_score = mean(agg.center_scores) if agg.center_scores else 0.0
        persistence_score = clamp(agg.long_count / 6.0, 0.0, 1.0)
        recent_score = clamp(agg.short_count / 4.0, 0.0, 1.0)

        approach_score = 0.0
        if long_depth is not None and short_depth is not None and short_depth < long_depth:
            approach_score = clamp(
                (long_depth - short_depth) / max(long_depth, 0.1),
                0.0,
                1.0,
            )

        confidence_score = clamp(mean(agg.confidences) if agg.confidences else 0.0, 0.0, 1.0)
        risk_score = CLASS_RISK.get(agg.label, 0.55)

        final_score = 100.0 * (
            0.34 * near_score
            + 0.14 * center_score
            + 0.14 * persistence_score
            + 0.12 * recent_score
            + 0.16 * approach_score
            + 0.05 * confidence_score
            + 0.05 * risk_score
        )

        priorities.append(
            PriorityItem(
                key=key,
                label=agg.label,
                sector=agg.sector,
                score=round(final_score, 2),
                distance_m=round(distance_m, 2),
                approach_score=round(approach_score, 2),
                long_count=agg.long_count,
                short_count=agg.short_count,
            )
        )

    priorities.sort(key=lambda item: item.score, reverse=True)
    return priorities


def calculate_cycle_priorities(
    cycle_records: List[DetectionRecord],
    max_depth_m: float,
) -> List[PriorityItem]:
    if not cycle_records:
        return []

    if len(cycle_records) == 1:
        return calculate_priorities(cycle_records, cycle_records, max_depth_m)

    timestamps = [rec.timestamp for rec in cycle_records]
    start_ts = min(timestamps)
    end_ts = max(timestamps)

    if end_ts <= start_ts:
        return calculate_priorities(cycle_records, cycle_records, max_depth_m)

    mid_ts = start_ts + ((end_ts - start_ts) / 2.0)
    before_records = [rec for rec in cycle_records if rec.timestamp <= mid_ts]
    after_records = [rec for rec in cycle_records if rec.timestamp > mid_ts]

    if not before_records:
        before_records = cycle_records
    if not after_records:
        after_records = cycle_records

    return calculate_priorities(before_records, after_records, max_depth_m)


def priority_to_sentence(item: PriorityItem) -> str:
    if item.sector == "center":
        position = "ahead"
    else:
        position = f"on your {item.sector}"

    if item.distance_m < 0.8:
        distance_text = "very close"
    else:
        distance_text = f"{item.distance_m:.1f} meters"

    return f"{item.label} {distance_text} {position}"


def build_speech_message(
    priorities: List[PriorityItem],
    top_k: int,
    min_priority: float,
) -> str:
    selected = [item for item in priorities if item.score >= min_priority][:top_k]
    if not selected and priorities:
        selected = priorities[:top_k]
    if not selected:
        return "No obstacles detected right now."

    chunks = [priority_to_sentence(item) for item in selected]
    return "Warning: " + "; ".join(chunks) + "."
