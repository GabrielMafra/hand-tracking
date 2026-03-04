"""CLI entry point — wires all layers and runs the main loop.

macOS requirement: OpenCV imshow must run on the main thread.
SIGINT sets a threading.Event so camera.release() always executes.
"""

from __future__ import annotations

import signal
import threading
from pathlib import Path

from hand_tracking.adapters import AdapterRegistry
from hand_tracking.camera.source import OpenCVCameraSource
from hand_tracking.config import load_config
from hand_tracking.detection.detector import DetectionConfig, MediaPipeGestureDetector
from hand_tracking.detection.models import GestureType
from hand_tracking.dispatch.dispatcher import ConfigurableActionDispatcher
from hand_tracking.ui.preview import PreviewWindow


def main() -> None:
    config = load_config()

    # --- Build gesture map: GestureType enum → action string ---
    app_cfg = config.apps.get(config.active_app)
    if app_cfg is None:
        raise RuntimeError(f"No config found for app '{config.active_app}'")
    gesture_map: dict[GestureType, str] = {
        GestureType[k]: v for k, v in app_cfg.gestures.items()
    }

    # --- Wire layers ---
    adapter_cls = AdapterRegistry.get(config.active_app)
    if adapter_cls is None:
        raise RuntimeError(f"No adapter registered for app '{config.active_app}'")
    adapter = adapter_cls()

    dispatcher = ConfigurableActionDispatcher(adapter=adapter, gesture_map=gesture_map)

    det_cfg = config.detection
    detector = MediaPipeGestureDetector(
        DetectionConfig(
            model_complexity=det_cfg.model_complexity,
            min_hand_confidence=det_cfg.min_hand_confidence,
            swipe_threshold_fraction=det_cfg.swipe_threshold_fraction,
            cooldown_ms=det_cfg.cooldown_ms,
            window_frames=det_cfg.window_frames,
            ema_alpha=det_cfg.ema_alpha,
            active_zone_fraction=det_cfg.active_zone_fraction,
            lost_hand_reset_frames=det_cfg.lost_hand_reset_frames,
            open_app_hand=det_cfg.open_app_hand,
            palm_hold_frames=det_cfg.palm_hold_frames,
            palm_cooldown_ms=det_cfg.palm_cooldown_ms,
            mirror_x=det_cfg.mirror_x,
        )
    )

    preview = PreviewWindow()

    # --- SIGINT / SIGTERM handling ---
    stop_event = threading.Event()

    def _handle_signal(sig: int, frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # --- Main loop (must stay on main thread for macOS OpenCV) ---
    cam_cfg = config.camera
    with OpenCVCameraSource(
        index=cam_cfg.index,
        width=cam_cfg.width,
        height=cam_cfg.height,
        fps=cam_cfg.fps,
    ) as camera:
        try:
            for frame in camera.frames():
                if stop_event.is_set():
                    break

                event, annotated = detector.process(frame)
                if event is not None:
                    dispatcher.dispatch(event)

                preview.show(annotated)

                if preview.should_quit():
                    break
        finally:
            detector.close()
            preview.close()


if __name__ == "__main__":
    main()
