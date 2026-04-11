from __future__ import annotations

import signal
import threading
import time
from typing import List

import cv2
import numpy as np
import torch

from .cli import parse_args
from .detection import DepthEstimatorV2, YOLO11Detector, analyze_frame
from .models import DetectionRecord, PriorityItem
from .priorities import build_speech_message, calculate_priorities
from .speech import SpeechWorker
from .tracking import IoUTracker
from .utils import resolve_compute_device
from .visualization import draw_overlay


def run() -> None:
    args = parse_args()

    if args.short_window_sec > args.long_window_sec:
        raise ValueError("short-window-sec must be <= long-window-sec")

    print("Loading YOLO11 and depth models... this can take time on first run.")

    yolo_device, hf_device, use_cuda = resolve_compute_device(args.device)
    use_fp16 = bool(args.fp16 and use_cuda)

    if use_cuda:
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = True

        try:
            gpu_name = torch.cuda.get_device_name(hf_device)
        except Exception:
            gpu_name = "Unknown GPU"

        print(f"CUDA acceleration enabled on {yolo_device} ({gpu_name}).")
        if use_fp16:
            print("FP16 inference enabled for YOLO.")
    else:
        print("Running with CPU inference.")

    detector = YOLO11Detector(
        model_name=args.yolo_model,
        conf_threshold=args.conf_threshold,
        img_size=args.img_size,
        device=yolo_device,
        use_half=use_fp16,
        track_enabled=args.yolo_track,
        tracker_config=args.yolo_tracker,
    )
    depth_estimator = DepthEstimatorV2(
        model_name=args.depth_model,
        max_depth_m=args.max_depth,
        invert_depth=args.invert_depth,
        norm_low_pct=args.norm_low_pct,
        norm_high_pct=args.norm_high_pct,
        calibration_ref_depth=args.calibration_ref_depth,
        calibration_ref_distance=args.calibration_ref_distance,
        hf_device=hf_device,
    )
    tracker = IoUTracker(
        iou_threshold=args.track_iou_threshold,
        max_age_sec=args.track_max_age,
    )
    priority_max_depth = depth_estimator.effective_max_depth_m

    if depth_estimator.calibration_scale != 1.0:
        print(
            "Depth calibration enabled with scale "
            f"{depth_estimator.calibration_scale:.3f}"
        )
    speaker = SpeechWorker(
        rate=args.speech_rate,
        volume=args.speech_volume,
        min_gap_sec=args.min_speech_gap,
        tts_engine=args.tts_engine,
        edge_voice=args.edge_voice,
        edge_rate=args.edge_rate,
        debug=args.tts_debug,
        fallback_on_error=not args.no_tts_fallback,
    )
    print(f"TTS backend: {speaker.engine_name()}")
    print(
        "Continuous tracking mode: process frames continuously and announce every "
        f"{max(args.analysis_interval, 0.5):.1f}s."
    )
    if args.yolo_track:
        print(f"YOLO tracking enabled with {args.yolo_tracker}.")
    print(f"Depth refresh interval: every {max(args.depth_every_n_frames, 1)} frame(s).")

    stop_event = threading.Event()

    def handle_stop(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, handle_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handle_stop)

    if hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(args.camera_index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        speaker.stop()
        raise RuntimeError(f"Could not open camera index {args.camera_index}")
    if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if args.preview:
        print("Camera opened. Preview is ON. Press 'q' to quit.")
    else:
        print("Camera opened. Preview is OFF.")

    latest_priorities: List[PriorityItem] = []
    latest_detections: List[DetectionRecord] = []
    recent_records: List[DetectionRecord] = []
    frame_id = 0
    sample_interval = 1.0 / max(args.process_fps, 0.1)
    announce_interval = max(args.analysis_interval, 0.5)
    history_window = max(args.buffer_seconds, args.long_window_sec, args.short_window_sec, 0.1)

    next_sample_time = time.time()
    next_speech_time = time.time() + announce_interval
    last_depth_map: np.ndarray | None = None
    depth_stride = max(args.depth_every_n_frames, 1)

    try:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            now = time.time()

            if now >= next_sample_time:
                frame_id += 1
                refresh_depth_map = (frame_id % depth_stride == 0) or (last_depth_map is None)
                detections, last_depth_map = analyze_frame(
                    frame=frame,
                    timestamp=now,
                    detector=detector,
                    depth_estimator=depth_estimator,
                    cached_depth_map=last_depth_map,
                    refresh_depth_map=refresh_depth_map,
                )

                if args.yolo_track and detections and all(det.track_id >= 0 for det in detections):
                    tracked_detections = detections
                else:
                    tracked_detections = tracker.update(detections, now)
                latest_detections = tracked_detections

                if tracked_detections:
                    recent_records.extend(tracked_detections)

                cutoff_ts = now - history_window
                if recent_records:
                    recent_records = [rec for rec in recent_records if rec.timestamp >= cutoff_ts]

                long_cutoff = now - max(args.long_window_sec, 0.1)
                short_cutoff = now - max(args.short_window_sec, 0.1)
                long_window_records = [rec for rec in recent_records if rec.timestamp >= long_cutoff]
                short_window_records = [rec for rec in recent_records if rec.timestamp >= short_cutoff]

                latest_priorities = calculate_priorities(
                    long_window_records=long_window_records,
                    short_window_records=short_window_records,
                    max_depth_m=priority_max_depth,
                )
                next_sample_time = now + sample_interval

            if now >= next_speech_time:
                message = build_speech_message(
                    priorities=latest_priorities,
                    top_k=args.top_k,
                    min_priority=args.min_priority,
                )

                if args.tts_debug:
                    print(
                        "[CYCLE] "
                        f"announce_interval={announce_interval:.1f}s, "
                        f"tracked_now={len(latest_detections)}, "
                        f"history={len(recent_records)}, "
                        f"priorities={len(latest_priorities)}, "
                        f"tts_pending={speaker.pending_count()}",
                        flush=True,
                    )

                speaker.speak(message)

                next_speech_time = now + announce_interval

            if args.preview:
                overlay = draw_overlay(frame, latest_detections, latest_priorities)
                cv2.imshow("Assistive Object Priority", overlay)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stop_event.set()
                    break

    finally:
        cap.release()
        if args.preview:
            cv2.destroyAllWindows()
        speaker.stop()


def main() -> None:
    run()
