"""YAML config loading and Pydantic validation."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class CameraConfig(BaseModel):
    index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30


class DetectionConfig(BaseModel):
    model_complexity: int = 0
    min_hand_confidence: float = 0.7
    swipe_threshold_fraction: float = 0.15
    cooldown_ms: int = 800
    window_frames: int = 8
    ema_alpha: float = Field(default=0.3, gt=0.0, le=1.0)
    active_zone_fraction: float = Field(default=0.8, gt=0.0, le=1.0)
    lost_hand_reset_frames: int = Field(default=5, ge=1)
    # Feature: open-palm gesture
    open_app_hand: str = "left"          # "left" or "right"
    palm_hold_frames: int = Field(default=10, ge=1)
    palm_cooldown_ms: int = Field(default=3000, ge=0)
    mirror_x: bool = True               # flip x for front-facing (non-mirrored) cameras


class AppGestureConfig(BaseModel):
    gestures: dict[str, str]   # "SWIPE_LEFT" → "previous_photo"


class AppConfig(BaseModel):
    camera: CameraConfig = CameraConfig()
    detection: DetectionConfig = DetectionConfig()
    active_app: str = "photos"
    apps: dict[str, AppGestureConfig] = {}


def load_config(path: Path | str | None = None) -> AppConfig:
    if path is None:
        path = Path(__file__).parent.parent.parent / "config" / "default.yaml"
    raw = yaml.safe_load(Path(path).read_text())
    return AppConfig.model_validate(raw)
