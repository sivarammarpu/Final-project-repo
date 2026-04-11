from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuous object + depth guidance for blind navigation",
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--yolo-model", type=str, default="yolo11s.pt")
    parser.add_argument(
        "--depth-model",
        type=str,
        default="depth-anything/Depth-Anything-V2-Small-hf",
    )
    parser.add_argument("--process-fps", type=float, default=2.0)
    parser.add_argument("--analysis-interval", type=float, default=3.0)
    parser.add_argument("--long-window-sec", type=float, default=3.0)
    parser.add_argument("--short-window-sec", type=float, default=3.0)
    parser.add_argument("--buffer-seconds", type=float, default=8.0)
    parser.add_argument("--max-depth", type=float, default=8.0)
    parser.add_argument("--norm-low-pct", type=float, default=5.0)
    parser.add_argument("--norm-high-pct", type=float, default=95.0)
    parser.add_argument("--calibration-ref-depth", type=float, default=0.0)
    parser.add_argument("--calibration-ref-distance", type=float, default=0.0)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto, cpu, cuda, or cuda:N",
    )
    parser.set_defaults(fp16=True)
    parser.add_argument("--fp16", dest="fp16", action="store_true")
    parser.add_argument("--no-fp16", dest="fp16", action="store_false")
    parser.set_defaults(yolo_track=True)
    parser.add_argument("--yolo-track", dest="yolo_track", action="store_true")
    parser.add_argument("--no-yolo-track", dest="yolo_track", action="store_false")
    parser.add_argument("--yolo-tracker", type=str, default="bytetrack.yaml")
    parser.add_argument("--depth-every-n-frames", type=int, default=3)
    parser.add_argument("--track-iou-threshold", type=float, default=0.35)
    parser.add_argument("--track-max-age", type=float, default=1.2)
    parser.add_argument("--conf-threshold", type=float, default=0.35)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-priority", type=float, default=30.0)
    parser.add_argument("--urgent-score", type=float, default=70.0)
    parser.add_argument(
        "--tts-engine",
        type=str,
        default="pyttsx3",
        choices=["pyttsx3", "edge"],
    )
    parser.add_argument("--edge-voice", type=str, default="en-US-AriaNeural")
    parser.add_argument("--edge-rate", type=str, default="+0%")
    parser.add_argument("--tts-debug", action="store_true")
    parser.add_argument("--no-tts-fallback", action="store_true")
    parser.add_argument("--speech-rate", type=int, default=180)
    parser.add_argument("--speech-volume", type=float, default=1.0)
    parser.add_argument("--min-speech-gap", type=float, default=1.0)
    parser.set_defaults(preview=True)
    parser.add_argument("--preview", dest="preview", action="store_true")
    parser.add_argument("--no-preview", dest="preview", action="store_false")
    parser.add_argument("--invert-depth", action="store_true", default=True)
    parser.add_argument("--no-invert-depth", action="store_false", dest="invert_depth")
    return parser.parse_args()
