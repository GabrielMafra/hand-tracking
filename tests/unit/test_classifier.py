"""Unit tests for GestureClassifier."""

import pytest

from hand_tracking.detection.classifier import GestureClassifier, _is_index_pointing
from hand_tracking.detection.models import GestureType

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _feed_positions(clf: GestureClassifier, positions: list[float]) -> list:
    return [clf.update(tracking_x=x) for x in positions]


def _make_pointing() -> np.ndarray:
    """Index extended, middle/ring/pinky curled."""
    lms = np.zeros((21, 3), dtype=np.float32)
    lms[:, 1] = 0.5
    lms[8, 1] = 0.2;  lms[6, 1] = 0.5   # index: tip above PIP → extended
    lms[12, 1] = 0.8; lms[10, 1] = 0.5  # middle: tip below PIP → curled
    lms[16, 1] = 0.8; lms[14, 1] = 0.5  # ring curled
    lms[20, 1] = 0.8; lms[18, 1] = 0.5  # pinky curled
    return lms


def _make_two_fingers() -> np.ndarray:
    """Index + middle extended — NOT a pointing gesture."""
    lms = _make_pointing().copy()
    lms[12, 1] = 0.2  # middle also extended
    return lms


# ---------------------------------------------------------------------------
# _is_index_pointing
# ---------------------------------------------------------------------------

class TestIsIndexPointing:
    def test_pointing_returns_true(self) -> None:
        assert _is_index_pointing(_make_pointing()) is True

    def test_two_fingers_returns_false(self) -> None:
        assert _is_index_pointing(_make_two_fingers()) is False

    def test_closed_fist_returns_false(self) -> None:
        lms = np.zeros((21, 3), dtype=np.float32)
        lms[:, 1] = 0.5
        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            lms[tip, 1] = 0.8   # all curled
            lms[pip, 1] = 0.5
        assert _is_index_pointing(lms) is False

    def test_all_extended_returns_false(self) -> None:
        lms = np.zeros((21, 3), dtype=np.float32)
        lms[:, 1] = 0.5
        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            lms[tip, 1] = 0.2   # all extended
            lms[pip, 1] = 0.5
        assert _is_index_pointing(lms) is False


# ---------------------------------------------------------------------------
# GestureClassifier — swipe
# ---------------------------------------------------------------------------

class TestGestureClassifier:
    def test_no_event_on_short_motion(self) -> None:
        clf = GestureClassifier(swipe_threshold_fraction=0.15, window_frames=8)
        events = _feed_positions(clf, [0.5, 0.51, 0.52])
        assert all(e is None for e in events)

    def test_swipe_right_detected(self) -> None:
        clf = GestureClassifier(swipe_threshold_fraction=0.15, window_frames=4, cooldown_ms=0)
        events = _feed_positions(clf, [0.3, 0.35, 0.4, 0.5])
        assert any(e is not None and e.gesture_type == GestureType.SWIPE_RIGHT for e in events)

    def test_swipe_left_detected(self) -> None:
        clf = GestureClassifier(swipe_threshold_fraction=0.15, window_frames=4, cooldown_ms=0)
        events = _feed_positions(clf, [0.7, 0.65, 0.6, 0.5])
        assert any(e is not None and e.gesture_type == GestureType.SWIPE_LEFT for e in events)

    def test_cooldown_blocks_immediate_re_fire(self) -> None:
        clf = GestureClassifier(swipe_threshold_fraction=0.15, window_frames=4, cooldown_ms=5000)
        _feed_positions(clf, [0.3, 0.35, 0.4, 0.5])
        events2 = _feed_positions(clf, [0.3, 0.35, 0.4, 0.5])
        assert all(e is None for e in events2)

    def test_none_tracking_x_clears_window(self) -> None:
        """Hand visible but not pointing resets swipe window."""
        clf = GestureClassifier(swipe_threshold_fraction=0.15, window_frames=8)
        _feed_positions(clf, [0.3, 0.35])
        clf.update(tracking_x=None)          # not pointing — window clears
        events = _feed_positions(clf, [0.5, 0.51])
        assert all(e is None for e in events)

    def test_mark_no_hand_clears_window(self) -> None:
        clf = GestureClassifier(swipe_threshold_fraction=0.15, window_frames=8)
        _feed_positions(clf, [0.3, 0.35])
        clf.mark_no_hand()
        events = _feed_positions(clf, [0.5, 0.51])
        assert all(e is None for e in events)

    def test_confidence_in_range(self) -> None:
        clf = GestureClassifier(swipe_threshold_fraction=0.15, window_frames=4, cooldown_ms=0)
        events = _feed_positions(clf, [0.3, 0.35, 0.4, 0.5])
        fired = [e for e in events if e is not None]
        assert fired
        assert 0.0 < fired[0].confidence <= 1.0

    def test_none_mid_swipe_does_not_fire(self) -> None:
        """Dropping pointing pose mid-swipe resets without firing."""
        clf = GestureClassifier(swipe_threshold_fraction=0.15, window_frames=4, cooldown_ms=0)
        clf.update(tracking_x=0.3)
        clf.update(tracking_x=0.35)
        clf.update(tracking_x=None)          # pose lost
        event = clf.update(tracking_x=0.6)  # would have been a swipe if window kept
        assert event is None
