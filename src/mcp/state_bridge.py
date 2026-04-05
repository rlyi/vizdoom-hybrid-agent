"""Thread-safe buffer shared between game loop (writer) and LLM thread (reader)."""
import threading
from typing import Any


class StateBridge:
    def __init__(self) -> None:
        self._state: dict[str, Any] = {}
        self._strategy: str = "default"
        self._lock = threading.Lock()

    def update(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._state = dict(state)
            self._state["strategy"] = self._strategy

    def get(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def set_strategy(self, strategy: str) -> None:
        with self._lock:
            self._strategy = strategy

    def get_strategy(self) -> str:
        with self._lock:
            return self._strategy
