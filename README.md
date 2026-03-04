# Hand Tracking Gesture Control

Control macOS applications hands-free using your webcam. Move your hand left or right to navigate photos, and open the app with an open-palm gesture — no mouse or keyboard needed.

Built with [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide) and Python, designed for Apple Silicon Macs.

---

## How it works

The app reads your webcam in real time, detects your hand with MediaPipe, and translates movements into keyboard events.

```
Webcam → MediaPipe Hand Landmarker → EMA Smoother → Gesture Classifier → Key Press
```

Three gestures are supported out of the box:

| Gesture | Action |
|---|---|
| Point with index finger, flick → | Next photo |
| Point with index finger, flick ← | Previous photo |
| Open left palm and hold (~⅓ sec) | Launch Photos.app |

Swipes are triggered by a **pointing gesture** — index finger extended, other three curled — so casual hand movement never accidentally changes the photo. The **Active Zone** (central 80% of the frame) is mapped to the full screen range, so a small wrist flick is enough. An **EMA filter** (α = 0.3) smooths landmark jitter.

---

## Requirements

- macOS (Apple Silicon recommended)
- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- Webcam access granted to Terminal (`System Settings → Privacy & Security → Camera`)
- Accessibility access granted to Terminal (required for `pyautogui` key events — `System Settings → Privacy & Security → Accessibility`)

---

## Installation

```bash
# 1. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clone and enter the project
git clone <repo-url>
cd hand-tracking

# 3. Install all dependencies
~/.local/bin/uv sync
```

The MediaPipe hand landmarker model (~15 MB) is downloaded automatically on first run.

---

## Usage

```bash
~/.local/bin/uv run hand-tracking
```

- An OpenCV preview window opens showing your webcam feed with overlays.
- Press **`q`** in the preview window to quit cleanly.

### Debug overlay

| Overlay element | Meaning |
|---|---|
| Cyan rectangle | Active Zone — gesture detection area |
| Green skeleton | EMA-smoothed hand landmarks |
| Bottom-left text | Detected hand (`Left`/`Right`) and wrist screen-space position |
| Top bar (cyan fill) | Open-palm hold progress — fills up as you hold the pose |
| "Filter RESET" label | EMA state was cleared after hand disappeared for >5 frames |

---

## Gestures in detail

### Swipe (navigate photos)

**Form a pointing gesture** — extend only your index finger, keep the other three curled. Then flick your finger left or right across the Active Zone. A swipe fires when the index fingertip travels more than **15% of the zone width** within an 8-frame window. The orange dot on the tip confirms the system is tracking you. After firing there is an 800 ms cooldown.

Dropping the pointing pose (e.g. opening your hand) resets the window so no partial motion accumulates between gestures.

### Open Palm (launch Photos.app)

Hold your **left hand** open (all four fingers pointing up) for about **⅓ second** (~10 frames at 30 fps). Photos.app opens via `open -a Photos`. A 3-second cooldown prevents accidental re-launches.

> **Tip:** If the wrong hand triggers the gesture, set `open_app_hand: right` in `config/default.yaml`.

---

## Configuration

All behaviour is controlled by [`config/default.yaml`](config/default.yaml) — no code changes needed.

```yaml
camera:
  index: 0          # webcam index (0 = built-in)
  width: 640
  height: 480
  fps: 30

detection:
  min_hand_confidence: 0.7
  swipe_threshold_fraction: 0.15   # fraction of zone width required for a swipe
  cooldown_ms: 800                 # ms between swipe events
  window_frames: 8                 # sliding window size for swipe detection

  # Smoothing & Active Zone
  ema_alpha: 0.3                   # EMA smoothing (lower = smoother, more lag)
  active_zone_fraction: 0.8        # central fraction of frame used as input range
  lost_hand_reset_frames: 5        # frames without hand before EMA resets
  mirror_x: true                   # flip x axis for front-facing cameras

  # Open-palm gesture
  open_app_hand: left              # "left" or "right"
  palm_hold_frames: 10             # frames to hold pose (~333 ms at 30 fps)
  palm_cooldown_ms: 3000           # ms before gesture can fire again

active_app: photos

apps:
  photos:
    gestures:
      SWIPE_LEFT: previous_photo
      SWIPE_RIGHT: next_photo
      OPEN_PALM: open_photos
```

---

## Project structure

```
hand-tracking/
├── config/
│   └── default.yaml          # runtime config — edit this to tune behaviour
├── models/                   # auto-downloaded model (gitignored)
│   └── hand_landmarker.task
├── src/hand_tracking/
│   ├── main.py               # entry point, wires all layers
│   ├── config.py             # YAML → Pydantic AppConfig
│   ├── camera/
│   │   └── source.py         # OpenCV VideoCapture wrapper
│   ├── detection/
│   │   ├── models.py         # GestureType, GestureEvent, SmoothedLandmarks
│   │   ├── detector.py       # MediaPipe wrapper, EMA filter, Active Zone
│   │   └── classifier.py     # Swipe state machine + open-palm detector
│   ├── dispatch/
│   │   └── dispatcher.py     # GestureEvent → action name → adapter
│   ├── adapters/
│   │   ├── base.py           # AppAdapterProtocol
│   │   ├── __init__.py       # AdapterRegistry
│   │   └── photos.py         # Photos.app: arrow keys + open -a Photos
│   └── ui/
│       └── preview.py        # OpenCV imshow window
└── tests/
    └── unit/
        ├── test_ema_filter.py
        ├── test_active_zone.py
        ├── test_classifier.py
        ├── test_open_palm.py
        └── test_config.py
```

The pipeline has **4 clean layers** — data flows strictly downward, no layer imports from above it:

```
CameraSource → GestureDetector → ActionDispatcher → AppAdapter
```

---

## Development

```bash
# Run unit tests (no webcam required)
~/.local/bin/uv run pytest tests/unit/ -v

# Lint and auto-fix
~/.local/bin/uv run ruff check src/ tests/ --fix

# Type check
~/.local/bin/uv run mypy src/

# Log stderr to file while running
~/.local/bin/uv run hand-tracking 2>debug.log
```

See [`COMMANDS.md`](COMMANDS.md) for the full command reference.

---

## Extending the project

### Add a new gesture

1. Add the gesture to `GestureType` in [`detection/models.py`](src/hand_tracking/detection/models.py)
2. Add detection logic in [`detection/classifier.py`](src/hand_tracking/detection/classifier.py)
3. Map it in `config/default.yaml` under the relevant app
4. Add the action to the adapter (e.g., [`adapters/photos.py`](src/hand_tracking/adapters/photos.py))

### Add a new app (e.g., Keynote)

1. Create `adapters/keynote.py` implementing `AppAdapterProtocol`
2. Register it in [`adapters/__init__.py`](src/hand_tracking/adapters/__init__.py)
3. Add a `keynote:` section to `config/default.yaml`
4. Switch with `active_app: keynote` in the config

No changes to the detector, dispatcher, camera, or main loop in either case.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Black screen on startup | Grant camera access: `System Settings → Privacy & Security → Camera` |
| Swipes fire but no key events | Grant accessibility access: `System Settings → Privacy & Security → Accessibility` |
| Directions are swapped | Set `mirror_x: false` in `config/default.yaml` |
| Wrong hand opens Photos | Change `open_app_hand: right` in `config/default.yaml` |
| Too many false swipes | Increase `swipe_threshold_fraction` (e.g., `0.20`) or `cooldown_ms` |
| Gesture feels laggy | Decrease `ema_alpha` toward `0.5`, or reduce `palm_hold_frames` |
| `mediapipe` import error | Don't install `opencv-contrib-python` alongside `mediapipe` (dylib conflict on arm64) |

---

## License

MIT
