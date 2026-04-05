"""Maps strategy names to RL policy behaviour modifiers."""
from __future__ import annotations

import threading


STRATEGY_CONFIGS = {
    "default":    {"explore_frac": 0.2, "aggression": 0.5},
    "aggressive": {"explore_frac": 0.05, "aggression": 1.0},
    "defensive":  {"explore_frac": 0.1,  "aggression": 0.1},
    "explore":    {"explore_frac": 0.5,  "aggression": 0.3},
}


class StrategyController:
    def __init__(self) -> None:
        self._strategy = "default"
        self._lock = threading.Lock()

    def set(self, strategy: str) -> None:
        if strategy in STRATEGY_CONFIGS:
            with self._lock:
                self._strategy = strategy

    def get(self) -> str:
        with self._lock:
            return self._strategy

    def get_config(self) -> dict:
        with self._lock:
            return dict(STRATEGY_CONFIGS[self._strategy])
