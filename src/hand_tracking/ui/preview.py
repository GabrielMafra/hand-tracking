"""OpenCV preview window — Layer UI (dumb; just shows annotated frames)."""

from __future__ import annotations

import cv2
import numpy as np


class PreviewWindow:
    """Shows the annotated frame in an OpenCV imshow window."""

    def __init__(self, window_name: str = "Hand Tracking") -> None:
        self._name = window_name

    def show(self, frame: np.ndarray) -> None:
        cv2.imshow(self._name, frame)

    def should_quit(self) -> bool:
        """Returns True if the user pressed 'q' or closed the window."""
        key = cv2.waitKey(1) & 0xFF
        return key == ord("q")

    def close(self) -> None:
        cv2.destroyAllWindows()
