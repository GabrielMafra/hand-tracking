"""Apple Photos adapter — sends key presses and launches the app."""

from __future__ import annotations

import subprocess

import pyautogui


class PhotosAdapter:
    app_name = "photos"

    _KEY_MAP: dict[str, tuple[str, ...]] = {
        "next_photo": ("right",),
        "previous_photo": ("left",),
    }

    def execute(self, action: str) -> None:
        if action == "open_photos":
            subprocess.Popen(["open", "-a", "Photos"])
            return

        keys = self._KEY_MAP.get(action)
        if keys is None:
            raise ValueError(f"PhotosAdapter: unknown action '{action}'")
        for key in keys:
            pyautogui.press(key)

    def supported_actions(self) -> list[str]:
        return [*self._KEY_MAP, "open_photos"]
