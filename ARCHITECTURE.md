# Hand Tracking Gesture Control — Architecture Plan

## Context
Building a macOS gesture control app (Python) that uses the MacBook webcam + MediaPipe to detect hand swipes and send keyboard events to Photos.app. Designed to be easily extended with new gestures and new app adapters.

**User choices:** swipe left/right only · CLI process · OpenCV preview with landmark overlay · pyautogui keyboard dispatch

---

## 1. Tooling

| Decision | Choice | Reason |
|---|---|---|
| Python version | **3.12** | MediaPipe 0.10.x ships arm64 wheels; typing improvements |
| Dependency manager | **uv + pyproject.toml** | Faster than Poetry; standard format; better arm64 resolution |
| Config format | **YAML** (PyYAML) | Human-editable runtime config outside `src/` |
| Config validation | **Pydantic v2** | Typed, fast, clear error messages |
| Linter/formatter | **ruff** | Replaces flake8+isort+black |
| Type checking | **mypy (strict)** | Catch interface violations between layers |
| Testing | **pytest + pytest-mock** | Unit tests need no hardware |

---

## 2. Project Structure

```
hand-tracking/
├── pyproject.toml                  # deps, tool config, entry point
├── config/
│   └── default.yaml                # runtime config (thresholds, key bindings)
├── src/
│   └── hand_tracking/
│       ├── __init__.py
│       ├── main.py                 # CLI entry, layer wiring, main loop
│       ├── config.py               # YAML load → Pydantic AppConfig
│       ├── camera/
│       │   └── source.py           # OpenCV VideoCapture wrapper
│       ├── detection/
│       │   ├── models.py           # GestureType enum, GestureEvent dataclass
│       │   ├── detector.py         # MediaPipe Hands wrapper
│       │   └── classifier.py       # Stateful swipe state machine + debounce
│       ├── dispatch/
│       │   └── dispatcher.py       # GestureEvent → action name → adapter
│       ├── adapters/
│       │   ├── base.py             # AppAdapterProtocol
│       │   ├── __init__.py         # AdapterRegistry dict
│       │   └── photos.py           # Photos.app: arrow key bindings
│       └── ui/
│           └── preview.py          # imshow overlay + quit detection
└── tests/
    ├── conftest.py
    ├── unit/
    │   ├── test_classifier.py      # Synthetic landmarks, no camera
    │   ├── test_dispatcher.py      # Mock adapter
    │   ├── test_adapters.py        # Mock pyautogui
    │   └── test_config.py          # YAML parsing
    └── integration/
        └── test_pipeline.py        # Full wiring with blank frames
```

**`src/` layout rationale:** prevents accidental root-level imports, forces proper install, PyPA-recommended.

---

## 3. Architecture: 4 Clean Layers

Data flows strictly downward. No layer imports from a layer above it. Shared types live in `detection/models.py`.

```
CameraSource  →  GestureDetector  →  ActionDispatcher  →  AppAdapter
(frame)          (GestureEvent|None,  (action: str)        (keypress)
                  annotated_frame)
```

### Shared types (`detection/models.py`) — designed first
```
GestureType(Enum): SWIPE_LEFT, SWIPE_RIGHT  (+ future: SWIPE_UP/DOWN, PINCH)
GestureEvent(frozen dataclass): gesture_type, confidence, timestamp, hand_index
```

### Layer 1 — CameraSource (`camera/source.py`)
- Protocol: `frames() -> Iterator[np.ndarray]`, `release() -> None`
- Concrete: `OpenCVCameraSource` — context manager, validates first frame is non-empty (camera permission check), raises `CameraPermissionError` with actionable message if black
- Config slice: `CameraConfig(index, width, height, fps)`

### Layer 2 — GestureDetector (`detection/detector.py` + `classifier.py`)
- Protocol: `process(frame) -> tuple[GestureEvent | None, np.ndarray]`
  - Returns annotated frame (detector has landmark data, so it draws the overlay — keeps UI layer dumb)
- `MediaPipeGestureDetector`: wraps `mp.solutions.hands.Hands`, delegates to `GestureClassifier`
- `GestureClassifier` state machine: `IDLE → TRACKING → FIRED → COOLDOWN → IDLE`
  - Sliding window of wrist X positions (last N frames)
  - Fires when `delta_x > swipe_threshold_fraction * frame_width`
  - Cooldown blocks re-fire for N ms
- Config slice: `DetectionConfig(model_complexity, min_hand_confidence, swipe_threshold_fraction, cooldown_ms, window_frames)`

### Layer 3 — ActionDispatcher (`dispatch/dispatcher.py`)
- Protocol: `dispatch(event: GestureEvent) -> None`
- Concrete: `ConfigurableActionDispatcher(adapter, gesture_map: dict[GestureType, str])`
  - `gesture_map` is built from YAML at startup and injected — dispatcher never reads YAML directly
- Future: add `active_app_resolver: Callable[[], str]` + `dict[str, AppAdapterProtocol]` for multi-app routing

### Layer 4 — AppAdapter (`adapters/`)
- Protocol (`base.py`): `app_name: str`, `execute(action: str) -> None`, `supported_actions() -> list[str]`
- `PhotosAdapter._ACTION_MAP = {"next_photo": ("right",), "previous_photo": ("left",)}`
- Adapter knows action_name → keypress; it never knows about GestureType (decoupled)

### Main loop (`main.py`)
```python
# All on main thread (macOS OpenCV requirement)
with camera:
    for frame in camera.frames():
        event, annotated_frame = detector.process(frame)
        if event:
            dispatcher.dispatch(event)
        preview.show(annotated_frame)
        if preview.should_quit():  # waitKey(1) == ord('q')
            break
```
SIGINT handler sets a `threading.Event` so `camera.release()` always runs.

### Config flow
```
load_config(path) → AppConfig
  .camera     → CameraConfig       → CameraSource(config.camera)
  .detection  → DetectionConfig    → GestureDetector(config.detection)
  .apps[active_app].gestures       → gesture_map → ActionDispatcher(...)
  .active_app → AdapterRegistry    → PhotosAdapter()
```
Constructor injection only — no global config, no service locator.

### YAML structure (`config/default.yaml`)
```yaml
camera: {index: 0, width: 640, height: 480, fps: 30}
detection:
  model_complexity: 0
  min_hand_confidence: 0.7
  swipe_threshold_fraction: 0.15
  cooldown_ms: 800
  window_frames: 8
active_app: photos
apps:
  photos:
    gestures: {SWIPE_LEFT: previous_photo, SWIPE_RIGHT: next_photo}
  keynote:                          # Future
    gestures: {SWIPE_LEFT: previous_slide, SWIPE_RIGHT: next_slide}
```

---

## 4. Technical Risks & Mitigations

| Risk | Root Cause | Mitigation |
|---|---|---|
| **Camera silent black frames** | macOS TCC camera permission not granted to terminal app | Validate first frame is non-zero at startup; raise `CameraPermissionError` with exact System Settings path |
| **pyautogui silent no-op** | Accessibility permission not granted | Call `AXIsProcessTrustedWithOptions` via ctypes at startup; print actionable error and exit if not trusted |
| **OpenCV imshow crash/hang** | macOS requires GUI on main thread | Never thread camera capture; keep entire loop on main thread; always call `waitKey(1)` |
| **MediaPipe arm64 conflict** | MediaPipe bundles its own OpenCV; dual install causes dylib conflicts | Don't install both `opencv-contrib-python` and `mediapipe`; pin `protobuf>=3.20,<5.0`; verify with `arch -arm64 python -c "import mediapipe"` |
| **False positive swipe spam** | 30fps × gesture duration = 10-20 identical events | State machine cooldown (800ms default) + velocity threshold + confidence filter |
| **Latency > 33ms budget** | Sync pipeline: capture(10ms) + inference(15ms) + dispatch(5ms) + preview(3ms) ≈ 33ms | `model_complexity=0`, `max_num_hands=1`, resolution 640×480, skip MediaPipe on every 2nd frame if needed |

---

## 5. Extensibility Contracts

**Add a new gesture (e.g., PINCH):**
1. `detection/models.py` — add `PINCH` to `GestureType`
2. `detection/classifier.py` — add landmark detection logic
3. `config/default.yaml` — add `PINCH: zoom_in` under app gestures
4. `adapters/photos.py` — add `"zoom_in"` to `_ACTION_MAP`
5. `tests/unit/test_classifier.py` — add test

**Add a new app adapter (e.g., Keynote):**
1. `adapters/keynote.py` — implement `AppAdapterProtocol`
2. `adapters/__init__.py` — register in `AdapterRegistry`
3. `config/default.yaml` — add `keynote:` section
4. Switch via `active_app: keynote` in config or `--app keynote` CLI flag

No changes to dispatcher, detector, camera, or main loop in either case.

---

## 6. Verification Plan
1. `uv run hand-tracking --help` — entry point resolves
2. `uv run pytest tests/unit/` — all unit tests pass without webcam
3. `uv run hand-tracking` — OpenCV window opens, hand landmarks visible
4. Swipe left → Photos.app navigates to previous photo
5. Swipe right → Photos.app navigates to next photo
6. Press `q` in preview window → clean shutdown, no zombie camera process
