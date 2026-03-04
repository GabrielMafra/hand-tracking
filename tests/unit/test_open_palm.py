"""Unit tests for open-palm gesture detection."""

import numpy as np
import pytest

from hand_tracking.detection.classifier import GestureClassifier, _extended_finger_count
from hand_tracking.detection.models import GestureType


# ---------------------------------------------------------------------------
# Landmark builders
# ---------------------------------------------------------------------------

def _make_open_palm() -> np.ndarray:
    """21 landmarks where all 4 main fingertips are above their PIP joints."""
    lms = np.zeros((21, 3), dtype=np.float32)
    lms[:, 1] = 0.5   # everything at y=0.5 by default
    # tip above PIP: tip.y < pip.y  (y increases downward)
    # index: tip=8, pip=6
    lms[8, 1] = 0.2;  lms[6, 1] = 0.5
    # middle: tip=12, pip=10
    lms[12, 1] = 0.2; lms[10, 1] = 0.5
    # ring: tip=16, pip=14
    lms[16, 1] = 0.2; lms[14, 1] = 0.5
    # pinky: tip=20, pip=18
    lms[20, 1] = 0.2; lms[18, 1] = 0.5
    return lms


def _make_closed_fist() -> np.ndarray:
    """21 landmarks where all fingertips are below their PIP joints (fist)."""
    lms = np.zeros((21, 3), dtype=np.float32)
    lms[:, 1] = 0.5
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        lms[tip, 1] = 0.8   # tip below pip → finger curled
        lms[pip, 1] = 0.5
    return lms


# ---------------------------------------------------------------------------
# _extended_finger_count
# ---------------------------------------------------------------------------

class TestExtendedFingerCount:
    def test_open_palm_counts_four(self) -> None:
        assert _extended_finger_count(_make_open_palm()) == 4

    def test_closed_fist_counts_zero(self) -> None:
        assert _extended_finger_count(_make_closed_fist()) == 0

    def test_two_fingers_extended(self) -> None:
        lms = _make_closed_fist()
        lms[8, 1] = 0.2   # index extended
        lms[12, 1] = 0.2  # middle extended
        assert _extended_finger_count(lms) == 2


# ---------------------------------------------------------------------------
# GestureClassifier — open palm
# ---------------------------------------------------------------------------

class TestOpenPalmGesture:
    def _clf(self, hand: str = "left", hold: int = 5, cooldown_ms: int = 0) -> GestureClassifier:
        return GestureClassifier(
            open_app_hand=hand,
            palm_hold_frames=hold,
            palm_cooldown_ms=cooldown_ms,
        )

    def _feed(
        self,
        clf: GestureClassifier,
        n: int,
        landmarks: np.ndarray,
        handedness: str,
    ) -> list:
        return [
            clf.update(tracking_x=0.5, landmarks=landmarks, handedness=handedness)
            for _ in range(n)
        ]

    def test_fires_after_hold_frames(self) -> None:
        clf = self._clf(hand="left", hold=5)
        events = self._feed(clf, 5, _make_open_palm(), "Left")
        assert any(e is not None and e.gesture_type == GestureType.OPEN_PALM for e in events)

    def test_does_not_fire_before_hold_frames(self) -> None:
        clf = self._clf(hand="left", hold=5)
        events = self._feed(clf, 4, _make_open_palm(), "Left")
        assert all(e is None for e in events)

    def test_wrong_hand_does_not_fire(self) -> None:
        clf = self._clf(hand="left", hold=5)
        events = self._feed(clf, 10, _make_open_palm(), "Right")
        assert all(e is None for e in events)

    def test_right_hand_config_fires_on_right(self) -> None:
        clf = self._clf(hand="right", hold=5)
        events = self._feed(clf, 5, _make_open_palm(), "Right")
        assert any(e is not None and e.gesture_type == GestureType.OPEN_PALM for e in events)

    def test_fist_does_not_fire(self) -> None:
        clf = self._clf(hand="left", hold=5)
        events = self._feed(clf, 10, _make_closed_fist(), "Left")
        assert all(e is None for e in events)

    def test_cooldown_blocks_re_fire(self) -> None:
        clf = self._clf(hand="left", hold=5, cooldown_ms=5000)
        self._feed(clf, 5, _make_open_palm(), "Left")    # first fire
        events2 = self._feed(clf, 5, _make_open_palm(), "Left")  # still in cooldown
        assert all(e is None for e in events2)

    def test_counter_resets_on_fist(self) -> None:
        clf = self._clf(hand="left", hold=5)
        self._feed(clf, 3, _make_open_palm(), "Left")          # 3 frames of palm
        self._feed(clf, 1, _make_closed_fist(), "Left")        # break the hold
        events = self._feed(clf, 4, _make_open_palm(), "Left") # restart — needs 5 total
        assert all(e is None for e in events)

    def test_palm_progress_increases(self) -> None:
        clf = self._clf(hand="left", hold=10)
        for i in range(5):
            clf.update(tracking_x=0.5, landmarks=_make_open_palm(), handedness="Left")
        assert clf.palm_progress == pytest.approx(0.5)

    def test_palm_progress_zero_when_no_hand(self) -> None:
        clf = self._clf(hand="left", hold=10)
        clf.update(tracking_x=0.5, landmarks=_make_open_palm(), handedness="Left")
        clf.mark_no_hand()
        assert clf.palm_progress == 0.0

    def test_handedness_case_insensitive(self) -> None:
        clf = self._clf(hand="LEFT", hold=5)
        events = self._feed(clf, 5, _make_open_palm(), "left")
        assert any(e is not None and e.gesture_type == GestureType.OPEN_PALM for e in events)
