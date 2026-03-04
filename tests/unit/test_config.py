"""Unit tests for config loading."""

import textwrap
from pathlib import Path

import pytest

from hand_tracking.config import DetectionConfig, load_config


def test_load_default_config(tmp_path: Path) -> None:
    yaml_text = textwrap.dedent("""
        camera: {index: 0, width: 640, height: 480, fps: 30}
        detection:
          model_complexity: 0
          min_hand_confidence: 0.7
          swipe_threshold_fraction: 0.15
          cooldown_ms: 800
          window_frames: 8
          ema_alpha: 0.3
          active_zone_fraction: 0.8
          lost_hand_reset_frames: 5
        active_app: photos
        apps:
          photos:
            gestures:
              SWIPE_LEFT: previous_photo
              SWIPE_RIGHT: next_photo
    """)
    cfg_file = tmp_path / "test.yaml"
    cfg_file.write_text(yaml_text)
    config = load_config(cfg_file)
    assert config.active_app == "photos"
    assert config.detection.ema_alpha == 0.3
    assert config.detection.active_zone_fraction == 0.8
    assert config.detection.lost_hand_reset_frames == 5
    assert config.apps["photos"].gestures["SWIPE_LEFT"] == "previous_photo"


def test_ema_alpha_validation() -> None:
    with pytest.raises(Exception):
        DetectionConfig(ema_alpha=0.0)   # must be > 0
    with pytest.raises(Exception):
        DetectionConfig(ema_alpha=1.1)   # must be <= 1
