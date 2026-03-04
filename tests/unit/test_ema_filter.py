"""Unit tests for EMALandmarkFilter — Feature 1."""

import numpy as np
import pytest

from hand_tracking.detection.detector import EMALandmarkFilter


def make_lms(x: float, y: float = 0.5, z: float = 0.0) -> np.ndarray:
    a = np.zeros((21, 3), dtype=np.float32)
    a[:, 0] = x
    a[:, 1] = y
    a[:, 2] = z
    return a


class TestEMALandmarkFilter:
    def test_first_update_copies_raw(self) -> None:
        f = EMALandmarkFilter(alpha=0.3)
        raw = make_lms(0.8)
        result = f.update(raw)
        np.testing.assert_array_almost_equal(result, raw)

    def test_second_update_blends(self) -> None:
        f = EMALandmarkFilter(alpha=0.3)
        f.update(make_lms(0.0))          # initialise to 0.0
        result = f.update(make_lms(1.0)) # alpha=0.3 → expected 0.3*1 + 0.7*0 = 0.3
        assert abs(result[0, 0] - 0.3) < 1e-5

    def test_multiple_updates_converge(self) -> None:
        f = EMALandmarkFilter(alpha=0.3)
        for _ in range(50):
            f.update(make_lms(1.0))
        result = f.update(make_lms(1.0))
        np.testing.assert_allclose(result[:, 0], 1.0, atol=1e-3)

    def test_is_not_reset_after_update(self) -> None:
        f = EMALandmarkFilter(alpha=0.3)
        f.update(make_lms(0.5))
        assert not f.is_reset

    def test_reset_after_enough_missing_frames(self) -> None:
        f = EMALandmarkFilter(alpha=0.3, reset_frames=5)
        f.update(make_lms(0.5))
        assert not f.is_reset
        for _ in range(6):            # 6 > reset_frames=5
            f.mark_missing()
        assert f.is_reset

    def test_no_reset_before_threshold(self) -> None:
        f = EMALandmarkFilter(alpha=0.3, reset_frames=5)
        f.update(make_lms(0.5))
        for _ in range(5):            # exactly at threshold — not yet reset
            f.mark_missing()
        assert not f.is_reset

    def test_reappearance_after_reset_starts_fresh(self) -> None:
        f = EMALandmarkFilter(alpha=0.3, reset_frames=3)
        f.update(make_lms(0.0))       # seed at 0.0
        for _ in range(4):
            f.mark_missing()          # trigger reset
        assert f.is_reset
        result = f.update(make_lms(0.9))  # first update after reset
        # Should equal raw (no blending from old state)
        np.testing.assert_array_almost_equal(result[:, 0], 0.9)

    def test_missing_counter_resets_on_update(self) -> None:
        f = EMALandmarkFilter(alpha=0.3, reset_frames=3)
        f.update(make_lms(0.5))
        f.mark_missing()
        f.mark_missing()
        f.update(make_lms(0.5))       # re-detected — counter should reset
        f.mark_missing()
        f.mark_missing()
        assert not f.is_reset         # only 2 missing, below threshold

    def test_invalid_alpha_raises(self) -> None:
        with pytest.raises(ValueError):
            EMALandmarkFilter(alpha=0.0)
        with pytest.raises(ValueError):
            EMALandmarkFilter(alpha=1.1)
