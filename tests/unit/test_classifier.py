"""Unit tests for GestureClassifier."""

import time

import pytest

from hand_tracking.detection.classifier import GestureClassifier
from hand_tracking.detection.models import GestureType


def _feed_positions(clf: GestureClassifier, positions: list[float]) -> list:
    return [clf.update(x) for x in positions]


class TestGestureClassifier:
    def test_no_event_on_short_motion(self) -> None:
        clf = GestureClassifier(swipe_threshold_fraction=0.15, window_frames=8)
        events = _feed_positions(clf, [0.5, 0.51, 0.52])
        assert all(e is None for e in events)

    def test_swipe_right_detected(self) -> None:
        clf = GestureClassifier(swipe_threshold_fraction=0.15, window_frames=4, cooldown_ms=0)
        # Wrist moves from 0.3 to 0.5 — delta = 0.2 > 0.15
        events = _feed_positions(clf, [0.3, 0.35, 0.4, 0.5])
        assert any(
            e is not None and e.gesture_type == GestureType.SWIPE_RIGHT
            for e in events
        )

    def test_swipe_left_detected(self) -> None:
        clf = GestureClassifier(swipe_threshold_fraction=0.15, window_frames=4, cooldown_ms=0)
        events = _feed_positions(clf, [0.7, 0.65, 0.6, 0.5])
        assert any(
            e is not None and e.gesture_type == GestureType.SWIPE_LEFT
            for e in events
        )

    def test_cooldown_blocks_immediate_re_fire(self) -> None:
        clf = GestureClassifier(swipe_threshold_fraction=0.15, window_frames=4, cooldown_ms=5000)
        _feed_positions(clf, [0.3, 0.35, 0.4, 0.5])  # triggers first event
        # Another swipe during cooldown should not fire
        events2 = _feed_positions(clf, [0.3, 0.35, 0.4, 0.5])
        assert all(e is None for e in events2)

    def test_mark_no_hand_clears_window(self) -> None:
        clf = GestureClassifier(swipe_threshold_fraction=0.15, window_frames=8)
        _feed_positions(clf, [0.3, 0.35])
        clf.mark_no_hand()
        # After reset, a small movement should not fire
        events = _feed_positions(clf, [0.5, 0.51])
        assert all(e is None for e in events)

    def test_confidence_in_range(self) -> None:
        clf = GestureClassifier(swipe_threshold_fraction=0.15, window_frames=4, cooldown_ms=0)
        events = _feed_positions(clf, [0.3, 0.35, 0.4, 0.5])
        fired = [e for e in events if e is not None]
        assert fired
        assert 0.0 < fired[0].confidence <= 1.0
