"""Shared types for the detection pipeline.

These are the only types that cross layer boundaries.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np


class GestureType(Enum):
    SWIPE_LEFT = auto()
    SWIPE_RIGHT = auto()
    OPEN_PALM = auto()   # left-hand open palm → launch app


@dataclass(frozen=True)
class GestureEvent:
    gesture_type: GestureType
    confidence: float
    timestamp: float = field(default_factory=time.monotonic)
    hand_index: int = 0


# ---------------------------------------------------------------------------
# Smoothed landmark type
# ---------------------------------------------------------------------------

@dataclass
class SmoothedLandmarks:
    """Per-hand EMA-smoothed landmark array and derived screen coordinates.

    Attributes:
        raw:     (21, 3) float32 — normalized [0,1] MediaPipe landmarks.
        smooth:  (21, 3) float32 — EMA-smoothed version of `raw`.
        screen:  (21, 2) float32 — landmark XY mapped through the Active Zone
                 to [0, 1] screen-space (may exceed [0,1] outside the zone).
    """

    raw: np.ndarray        # shape (21, 3), dtype float32
    smooth: np.ndarray     # shape (21, 3), dtype float32
    screen: np.ndarray     # shape (21, 2), dtype float32
