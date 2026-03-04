"""MediaPipe Hands wrapper — Layer 2 of the pipeline.

Feature 1: Stable Hand Tracking & Coordinate Mapping
=====================================================
- EMALandmarkFilter   — per-hand exponential moving average over 21×3 landmarks.
                        Resets automatically when the hand disappears for > N frames.
- ActiveZone          — maps the central `fraction` of the camera frame to the full
                        [0, 1] screen-space range, improving precision away from edges.
- MediaPipeGestureDetector.process() — applies filter → active zone → draws debug
                        overlay (zone box + smoothed landmarks) → calls classifier.

MediaPipe 0.10+ uses the Tasks API exclusively (mp.solutions was removed).
The hand_landmarker.task model file is downloaded on first run to models/.
"""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.core import base_options as mp_base

from hand_tracking.detection.classifier import GestureClassifier, _is_index_pointing
from hand_tracking.detection.models import GestureEvent, SmoothedLandmarks


# ---------------------------------------------------------------------------
# Model download
# ---------------------------------------------------------------------------

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
_DEFAULT_MODEL_PATH = Path(__file__).parents[3] / "models" / "hand_landmarker.task"


def ensure_model(path: Path = _DEFAULT_MODEL_PATH) -> Path:
    """Download the hand_landmarker.task model if not already present."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand landmarker model → {path} …")
        urllib.request.urlretrieve(_MODEL_URL, path)
        print("Download complete.")
    return path


# ---------------------------------------------------------------------------
# EMA landmark filter
# ---------------------------------------------------------------------------

class EMALandmarkFilter:
    """Exponential Moving Average filter for a single hand's 21 MediaPipe landmarks.

    smoothed_t = alpha * raw_t + (1 - alpha) * smoothed_{t-1}

    The filter state resets to the raw value when the hand has been absent for
    more than `reset_frames` consecutive frames, preventing a "snap" when the
    hand reappears far from its last position.
    """

    def __init__(self, alpha: float = 0.3, reset_frames: int = 5) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self._alpha = alpha
        self._reset_frames = reset_frames
        self._state: np.ndarray | None = None   # shape (21, 3), float32
        self._frames_missing: int = 0

    def update(self, raw: np.ndarray) -> np.ndarray:
        """Feed a (21, 3) raw landmark array; return EMA-smoothed array."""
        self._frames_missing = 0
        if self._state is None:
            self._state = raw.copy()
        else:
            self._state = self._alpha * raw + (1.0 - self._alpha) * self._state
        return self._state.copy()

    def mark_missing(self) -> None:
        """Call once per frame when no hand is detected for this slot."""
        self._frames_missing += 1
        if self._frames_missing > self._reset_frames:
            self._state = None

    @property
    def is_reset(self) -> bool:
        return self._state is None


# ---------------------------------------------------------------------------
# Active Zone
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ActiveZone:
    """The central fraction of the camera frame mapped to full screen range.

    For a fraction of 0.8 the margins are 10% on each side:
        x_min = 0.10,  x_max = 0.90   (in normalised [0,1] landmark space)

    Mapping:  screen_coord = (landmark_coord - margin) / fraction
    Values outside the zone are clamped to [0, 1].
    """

    fraction: float = 0.8

    @property
    def margin(self) -> float:
        return (1.0 - self.fraction) / 2.0

    def to_screen(self, norm_xy: np.ndarray) -> np.ndarray:
        """Map normalised landmark XY (…, 2) through the active zone → screen XY."""
        return np.clip((norm_xy - self.margin) / self.fraction, 0.0, 1.0).astype(np.float32)

    def pixel_rect(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        """Return (x0, y0, x1, y1) pixel corners for OpenCV drawing."""
        x0 = round(self.margin * frame_w)
        y0 = round(self.margin * frame_h)
        x1 = round((self.margin + self.fraction) * frame_w)
        y1 = round((self.margin + self.fraction) * frame_h)
        return x0, y0, x1, y1


# ---------------------------------------------------------------------------
# Debug drawing helpers
# ---------------------------------------------------------------------------

_ZONE_COLOUR = (0, 255, 255)
_ZONE_LABEL_COLOUR = (0, 200, 200)
_SMOOTH_DOT_COLOUR = (0, 255, 0)
_SMOOTH_CONN_COLOUR = (0, 180, 0)
_POINT_TIP_COLOUR = (0, 165, 255)    # orange — index tip when pointing gesture active

_MP_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def _draw_active_zone(frame: np.ndarray, zone: ActiveZone) -> None:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = zone.pixel_rect(w, h)
    cv2.rectangle(frame, (x0, y0), (x1, y1), _ZONE_COLOUR, 2)
    cv2.putText(
        frame, "Active Zone",
        (x0 + 4, y0 - 6),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, _ZONE_LABEL_COLOUR, 1, cv2.LINE_AA,
    )


def _draw_palm_progress(frame: np.ndarray, progress: float) -> None:
    """Draw a cyan hold-progress bar at the top of the frame (0→1 = filling left→right)."""
    h, w = frame.shape[:2]
    bar_h = 6
    filled_w = round(progress * w)
    cv2.rectangle(frame, (0, 0), (w, bar_h), (40, 40, 40), -1)          # background
    cv2.rectangle(frame, (0, 0), (filled_w, bar_h), _ZONE_COLOUR, -1)   # filled portion
    cv2.putText(
        frame, "Hold palm to open Photos…",
        (8, bar_h + 14),
        cv2.FONT_HERSHEY_SIMPLEX, 0.4, _ZONE_LABEL_COLOUR, 1, cv2.LINE_AA,
    )


def _draw_smoothed_landmarks(frame: np.ndarray, smooth: np.ndarray) -> None:
    h, w = frame.shape[:2]
    px = (smooth[:, :2] * np.array([w, h], dtype=np.float32)).astype(np.int32)
    for a, b in _MP_CONNECTIONS:
        cv2.line(frame, tuple(px[a]), tuple(px[b]), _SMOOTH_CONN_COLOUR, 1, cv2.LINE_AA)
    for pt in px:
        cv2.circle(frame, tuple(pt), 4, _SMOOTH_DOT_COLOUR, -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(pt), 4, (0, 0, 0), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Detector config
# ---------------------------------------------------------------------------

@dataclass
class DetectionConfig:
    model_complexity: int = 0          # kept for config compat; unused in Tasks API
    min_hand_confidence: float = 0.7
    swipe_threshold_fraction: float = 0.15
    cooldown_ms: int = 800
    window_frames: int = 8
    ema_alpha: float = 0.3
    active_zone_fraction: float = 0.8
    lost_hand_reset_frames: int = 5
    open_app_hand: str = "left"
    palm_hold_frames: int = 10
    palm_cooldown_ms: int = 3000
    mirror_x: bool = True              # flip x axis to match user's perspective
    model_path: Path = _DEFAULT_MODEL_PATH


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class MediaPipeGestureDetector:
    """Wraps MediaPipe HandLandmarker (Tasks API); applies EMA + Active Zone.

    Returns (GestureEvent | None, annotated_frame) for each input frame.
    """

    def __init__(self, config: DetectionConfig) -> None:
        self._config = config
        self._zone = ActiveZone(fraction=config.active_zone_fraction)
        self._ema = EMALandmarkFilter(
            alpha=config.ema_alpha,
            reset_frames=config.lost_hand_reset_frames,
        )
        self._classifier = GestureClassifier(
            swipe_threshold_fraction=config.swipe_threshold_fraction,
            cooldown_ms=config.cooldown_ms,
            window_frames=config.window_frames,
            open_app_hand=config.open_app_hand,
            palm_hold_frames=config.palm_hold_frames,
            palm_cooldown_ms=config.palm_cooldown_ms,
        )

        model_path = ensure_model(config.model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_base.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=config.min_hand_confidence,
            min_hand_presence_confidence=config.min_hand_confidence,
            min_tracking_confidence=config.min_hand_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._start_ns = time.monotonic_ns()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, frame: np.ndarray) -> tuple[GestureEvent | None, np.ndarray]:
        """Process one BGR frame; return (event_or_none, annotated_frame)."""
        annotated = frame.copy()
        h, w = frame.shape[:2]

        _draw_active_zone(annotated, self._zone)

        # Tasks API requires RGB mp.Image + monotonically increasing timestamp in ms
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = (time.monotonic_ns() - self._start_ns) // 1_000_000

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        hand_detected = bool(result.hand_landmarks)
        event: GestureEvent | None = None

        if hand_detected:
            # result.hand_landmarks[0] → list[NormalizedLandmark]
            lms = result.hand_landmarks[0]
            raw = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)

            # Handedness: "Left" or "Right" from performer's perspective
            handedness: str | None = (
                result.handedness[0][0].display_name
                if result.handedness else None
            )

            smooth = self._ema.update(raw)
            screen_xy = self._zone.to_screen(smooth[:, :2])
            smoothed = SmoothedLandmarks(raw=raw, smooth=smooth, screen=screen_xy)

            _draw_smoothed_landmarks(annotated, smooth)

            # Detect pointing gesture (only index finger extended)
            is_pointing = _is_index_pointing(smooth)

            # Index-tip screen X — flipped to match user's perspective when mirror_x
            tip_sx = smoothed.screen[8, 0]
            tracking_x: float | None = None
            if is_pointing:
                tracking_x = 1.0 - tip_sx if self._config.mirror_x else tip_sx
                # Highlight index tip in orange so the user can see the active tracking point
                tip_px = (smooth[8, :2] * np.array([w, h], dtype=np.float32)).astype(np.int32)
                cv2.circle(annotated, tuple(tip_px), 10, _POINT_TIP_COLOUR, -1, cv2.LINE_AA)
                cv2.circle(annotated, tuple(tip_px), 10, (0, 0, 0), 1, cv2.LINE_AA)

            # Bottom-left label
            hand_label = handedness or "?"
            if is_pointing:
                label = f"{hand_label} pointing: ({tracking_x:.2f})"  # type: ignore[str-format]
            else:
                wrist_sx = smoothed.screen[0, 0]
                label = f"{hand_label} wrist: ({wrist_sx:.2f})"
            cv2.putText(
                annotated, label,
                (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, _SMOOTH_DOT_COLOUR, 1, cv2.LINE_AA,
            )

            event = self._classifier.update(
                tracking_x=tracking_x,
                frame_width=1.0,
                landmarks=smooth,
                handedness=handedness,
            )

            # Palm hold-progress bar (shown only while accumulating)
            progress = self._classifier.palm_progress
            if progress > 0.0:
                _draw_palm_progress(annotated, progress)

        else:
            self._ema.mark_missing()
            self._classifier.mark_no_hand()

            if self._ema.is_reset:
                cv2.putText(
                    annotated, "Filter RESET",
                    (8, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 100, 255), 1, cv2.LINE_AA,
                )

        return event, annotated

    def close(self) -> None:
        self._landmarker.close()
