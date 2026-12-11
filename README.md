# Assistive Object Detection with Priority Speech

This app continuously captures camera frames and runs:

- YOLO11 for object detection
- Depth-Anything V2 for depth estimation
- A priority algorithm for blind-navigation alerts
- Text-to-speech output in a continuous loop

## How the loop works

1. The app collects frames for a fixed cycle window (default 3 seconds).
2. During that window it estimates depth, tracks objects, and stores detections.
3. At the end of the window it compares depth changes and computes priorities.
4. It speaks the warning message synchronously (blocking).
5. Then it starts the next cycle and repeats.

## Priority algorithm

Each object gets a score from 0 to 100 using weighted factors:

- Nearness (closer objects are more dangerous)
- Center alignment (objects ahead are higher risk)
- Persistence in 3-second window
- Recent presence in 2-second window
- Approaching trend (short-window depth < long-window depth)
- Detection confidence
- Class risk weight (for example: person, car > chair)

Objects are sorted by this score. Top objects are spoken first.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

Press `q` to quit preview mode.

Run without camera window if needed:

```bash
python app.py --no-preview
```

## Useful options

```bash
python app.py \
  --camera-index 0 \
  --yolo-model yolo11s.pt \
  --depth-model depth-anything/Depth-Anything-V2-Small-hf \
  --analysis-interval 3 \
  --process-fps 4 \
  --img-size 896 \
  --conf-threshold 0.45 \
  --norm-low-pct 5 \
  --norm-high-pct 95 \
  --track-iou-threshold 0.35 \
  --track-max-age 1.2 \
  --tts-engine edge \
  --edge-voice en-US-AriaNeural \
  --min-priority 30
```

## TTS engine options

- Default (offline, local):

```bash
python app.py --tts-engine pyttsx3
```

- Advanced neural voice (online):

```bash
python app.py --tts-engine edge --edge-voice en-US-AriaNeural --edge-rate +0%
```

- TTS troubleshooting (prints detailed queue/speak/error events):

```bash
python app.py --tts-engine edge --tts-debug
```

- Disable automatic fallback from edge to pyttsx3:

```bash
python app.py --tts-engine edge --no-tts-fallback
```

If `edge-tts` is unavailable, the app automatically falls back to `pyttsx3`.

## One-point calibration

To improve metric depth, use a known reference distance.

1. Place a clear object at a known distance (for example 2.0m).
2. Run once and note the displayed depth value for that object (pseudo depth), for example 1.6m.
3. Re-run with calibration:

```bash
python app.py \
  --calibration-ref-depth 1.6 \
  --calibration-ref-distance 2.0
```

## Notes

- First run may download models from the internet.
- If depth appears reversed, run with:

```bash
python app.py --no-invert-depth
```
- For better real-time speed, use a smaller YOLO11 model and lower process FPS.


## Contributors

- [@LikhithDeveloper](https://github.com/LikhithDeveloper)
- [@sivarammarpu](https://github.com/sivarammarpu)
