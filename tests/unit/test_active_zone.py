"""Unit tests for ActiveZone — Feature 1."""

import numpy as np
import pytest

from hand_tracking.detection.detector import ActiveZone


class TestActiveZone:
    def setup_method(self) -> None:
        self.zone = ActiveZone(fraction=0.8)  # margin = 0.1

    def test_centre_maps_to_half(self) -> None:
        xy = np.array([[0.5, 0.5]], dtype=np.float32)
        result = self.zone.to_screen(xy)
        np.testing.assert_allclose(result, [[0.5, 0.5]], atol=1e-5)

    def test_inner_left_edge_maps_to_zero(self) -> None:
        # x = margin = 0.1 should map to 0.0
        xy = np.array([[0.1, 0.5]], dtype=np.float32)
        result = self.zone.to_screen(xy)
        np.testing.assert_allclose(result[0, 0], 0.0, atol=1e-5)

    def test_inner_right_edge_maps_to_one(self) -> None:
        # x = margin + fraction = 0.9 should map to 1.0
        xy = np.array([[0.9, 0.5]], dtype=np.float32)
        result = self.zone.to_screen(xy)
        np.testing.assert_allclose(result[0, 0], 1.0, atol=1e-5)

    def test_outside_zone_clamped_to_zero(self) -> None:
        # x = 0.0 is outside left edge — should clamp to 0.0
        xy = np.array([[0.0, 0.5]], dtype=np.float32)
        result = self.zone.to_screen(xy)
        np.testing.assert_allclose(result[0, 0], 0.0, atol=1e-5)

    def test_outside_zone_clamped_to_one(self) -> None:
        xy = np.array([[1.0, 0.5]], dtype=np.float32)
        result = self.zone.to_screen(xy)
        np.testing.assert_allclose(result[0, 0], 1.0, atol=1e-5)

    def test_pixel_rect_640x480(self) -> None:
        x0, y0, x1, y1 = self.zone.pixel_rect(640, 480)
        assert x0 == 64   # 0.1 * 640
        assert y0 == 48   # 0.1 * 480
        assert x1 == 576  # 0.9 * 640
        assert y1 == 432  # 0.9 * 480

    def test_full_fraction_has_no_margin(self) -> None:
        zone = ActiveZone(fraction=1.0)
        assert zone.margin == 0.0
        xy = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        result = zone.to_screen(xy)
        np.testing.assert_allclose(result, xy, atol=1e-5)

    def test_batch_input_shape_preserved(self) -> None:
        xy = np.random.rand(21, 2).astype(np.float32)
        result = self.zone.to_screen(xy)
        assert result.shape == (21, 2)
