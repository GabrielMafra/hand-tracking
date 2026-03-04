"""Stateful gesture classifier — state machine inside Layer 2.

Handles two independent gesture families:

Swipe (SWIPE_LEFT / SWIPE_RIGHT)
---------------------------------
Triggered by a *pointing gesture* — only the index finger extended, other three
curled.  When pointing, the index fingertip X position is fed into a sliding
window.  A swipe fires when the window's delta exceeds swipe_threshold_fraction.

Passing `tracking_x=None` (hand visible but not pointing) resets the window so
partial wrist motion between pointing poses does not accumulate.

Open Palm (OPEN_PALM)
----------------------
Fires when the *target hand* (default: left) holds an open palm for
palm_hold_frames consecutive frames, then enters a long cooldown so the user
isn't bombarded with app-launch events.

"Open palm" = all 4 main fingertips (index/middle/ring/pinky) are above their
respective PIP joints in normalised camera coords (y increases downward, so
tip.y < pip.y means the finger is pointing upward / extended).

Handedness note: MediaPipe labels hands from the *performer's* perspective, so
holding up your actual left hand → "Left".  If the camera feed is mirrored,
this will be flipped; adjust `open_app_hand` in config accordingly.
"""

from __future__ import annotations

import time
from collections import deque
from enum import Enum, auto

import numpy as np

from hand_tracking.detection.models import GestureEvent, GestureType


# (fingertip index, PIP joint index) for the 4 main fingers
_FINGER_TIP_PIP: list[tuple[int, int]] = [
    (8, 6),    # index
    (12, 10),  # middle
    (16, 14),  # ring
    (20, 18),  # pinky
]


def _extended_finger_count(landmarks: np.ndarray) -> int:
    """Count how many of the 4 main fingers are extended (tip.y < pip.y)."""
    return sum(
        1 for tip, pip in _FINGER_TIP_PIP
        if landmarks[tip, 1] < landmarks[pip, 1]
    )


def _is_index_pointing(landmarks: np.ndarray) -> bool:
    """True when only the index finger is extended (pointing gesture).

    Requires:
      - Index tip (8) above its PIP joint (6): extended
      - Middle (12), ring (16), pinky (20) tips at or below their PIPs: curled
    """
    index_up    = landmarks[8,  1] < landmarks[6,  1]
    middle_down = landmarks[12, 1] >= landmarks[10, 1]
    ring_down   = landmarks[16, 1] >= landmarks[14, 1]
    pinky_down  = landmarks[20, 1] >= landmarks[18, 1]
    return bool(index_up and middle_down and ring_down and pinky_down)


class _SwipeState(Enum):
    IDLE = auto()
    TRACKING = auto()
    COOLDOWN = auto()


class GestureClassifier:
    def __init__(
        self,
        # swipe params
        swipe_threshold_fraction: float = 0.15,
        cooldown_ms: int = 800,
        window_frames: int = 8,
        # open-palm params
        open_app_hand: str = "left",
        palm_hold_frames: int = 10,
        palm_cooldown_ms: int = 3000,
    ) -> None:
        # --- swipe state ---
        self._threshold = swipe_threshold_fraction
        self._cooldown_s = cooldown_ms / 1000.0
        self._window: deque[float] = deque(maxlen=window_frames)
        self._swipe_state = _SwipeState.IDLE
        self._swipe_cooldown_until: float = 0.0

        # --- palm state ---
        self._open_app_hand = open_app_hand.capitalize()
        self._palm_hold_frames = palm_hold_frames
        self._palm_cooldown_s = palm_cooldown_ms / 1000.0
        self._palm_counter: int = 0
        self._palm_cooldown_until: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        tracking_x: float | None,
        frame_width: float = 1.0,
        landmarks: np.ndarray | None = None,
        handedness: str | None = None,
    ) -> GestureEvent | None:
        """Feed current frame data; return a GestureEvent or None.

        tracking_x: index-fingertip X in screen space [0,1], or None if the
                    hand is visible but the pointing pose is not active.
        Palm detection runs regardless of tracking_x (higher priority).
        """
        # 1. Palm (higher priority)
        palm_event = self._check_palm(landmarks, handedness)
        if palm_event is not None:
            return palm_event

        # 2. Swipe — only when pointing pose is active
        return self._check_swipe(tracking_x, frame_width)

    def mark_no_hand(self) -> None:
        """Notify the classifier that no hand was detected this frame."""
        self._palm_counter = 0
        if self._swipe_state != _SwipeState.COOLDOWN:
            self._window.clear()
            self._swipe_state = _SwipeState.IDLE

    @property
    def palm_progress(self) -> float:
        """Fraction [0, 1] of the hold-frames threshold accumulated so far."""
        if self._palm_hold_frames == 0:
            return 0.0
        return min(self._palm_counter / self._palm_hold_frames, 1.0)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_palm(
        self,
        landmarks: np.ndarray | None,
        handedness: str | None,
    ) -> GestureEvent | None:
        now = time.monotonic()

        if now < self._palm_cooldown_until:
            self._palm_counter = 0
            return None

        if (
            landmarks is None
            or handedness is None
            or handedness.capitalize() != self._open_app_hand
        ):
            self._palm_counter = 0
            return None

        if _extended_finger_count(landmarks) >= 4:
            self._palm_counter += 1
            if self._palm_counter >= self._palm_hold_frames:
                self._palm_counter = 0
                self._palm_cooldown_until = now + self._palm_cooldown_s
                return GestureEvent(gesture_type=GestureType.OPEN_PALM, confidence=1.0)
        else:
            self._palm_counter = 0

        return None

    def _check_swipe(self, tracking_x: float | None, frame_width: float) -> GestureEvent | None:
        # Hand visible but not pointing — reset window, do not accumulate
        if tracking_x is None:
            if self._swipe_state != _SwipeState.COOLDOWN:
                self._window.clear()
                self._swipe_state = _SwipeState.IDLE
            return None

        now = time.monotonic()

        if self._swipe_state == _SwipeState.COOLDOWN:
            if now < self._swipe_cooldown_until:
                self._window.append(tracking_x)
                return None
            self._swipe_state = _SwipeState.IDLE
            self._window.clear()

        self._window.append(tracking_x)

        if len(self._window) < 2:
            self._swipe_state = _SwipeState.TRACKING
            return None

        delta = self._window[-1] - self._window[0]
        threshold = self._threshold * frame_width

        if abs(delta) >= threshold:
            gesture = GestureType.SWIPE_RIGHT if delta > 0 else GestureType.SWIPE_LEFT
            event = GestureEvent(
                gesture_type=gesture,
                confidence=min(abs(delta) / threshold, 1.0),
            )
            self._swipe_state = _SwipeState.COOLDOWN
            self._swipe_cooldown_until = now + self._cooldown_s
            self._window.clear()
            return event

        self._swipe_state = _SwipeState.TRACKING
        return None
