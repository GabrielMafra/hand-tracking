"""AppAdapterProtocol — Layer 4 interface."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class AppAdapterProtocol(Protocol):
    app_name: str

    def execute(self, action: str) -> None: ...
    def supported_actions(self) -> list[str]: ...
