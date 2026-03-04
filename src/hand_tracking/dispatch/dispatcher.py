"""ActionDispatcher — Layer 3: maps GestureEvent → action name → AppAdapter."""

from __future__ import annotations

from hand_tracking.adapters.base import AppAdapterProtocol
from hand_tracking.detection.models import GestureEvent, GestureType


class ConfigurableActionDispatcher:
    """Translates GestureEvents to adapter actions using a gesture_map from YAML."""

    def __init__(
        self,
        adapter: AppAdapterProtocol,
        gesture_map: dict[GestureType, str],
    ) -> None:
        self._adapter = adapter
        self._gesture_map = gesture_map

    def dispatch(self, event: GestureEvent) -> None:
        action = self._gesture_map.get(event.gesture_type)
        if action is None:
            return   # gesture not mapped for this app — silently ignore
        self._adapter.execute(action)
