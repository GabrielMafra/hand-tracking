"""OpenCV VideoCapture wrapper — Layer 1 of the pipeline."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import Protocol

import cv2
import numpy as np


class CameraPermissionError(RuntimeError):
    """Raised when the camera returns only black frames (TCC permission denied)."""


class CameraSourceProtocol(Protocol):
    def frames(self) -> Iterator[np.ndarray]: ...
    def release(self) -> None: ...


class OpenCVCameraSource:
    """Context manager that yields BGR frames from an OpenCV capture device."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: int = 30) -> None:
        self._index = index
        self._width = width
        self._height = height
        self._fps = fps
        self._cap: cv2.VideoCapture | None = None

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "OpenCVCameraSource":
        self._cap = cv2.VideoCapture(self._index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self._cap.set(cv2.CAP_PROP_FPS, self._fps)

        # Validate first frame — black frame = no camera permission on macOS
        ok, first = self._cap.read()
        if not ok or first is None or not np.any(first):
            self._cap.release()
            raise CameraPermissionError(
                "Camera returned a black frame. "
                "Grant camera access via: System Settings → Privacy & Security → Camera."
            )
        return self

    def __exit__(self, *_: object) -> None:
        self.release()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def frames(self) -> Iterator[np.ndarray]:
        assert self._cap is not None, "Use OpenCVCameraSource as a context manager."
        # Yield the already-read first frame, then continue
        ok, first = self._cap.read()
        if ok and first is not None:
            yield first
        while True:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                print("Camera feed lost.", file=sys.stderr)
                break
            yield frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
