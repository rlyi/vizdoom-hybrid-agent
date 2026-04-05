from dataclasses import dataclass, field
import threading


@dataclass
class RewardShaper:
    """Holds reward component weights, thread-safe for LLM updates."""

    weights: dict[str, float] = field(default_factory=lambda: {
        "kill": 1.0,
        "damage_given": 0.1,
        "damage_taken": -0.5,
        "death": -1.0,
        "ammo_pickup": 0.2,
        "health_pickup": 0.3,
        "time_alive": 0.001,
    })
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def set(self, component: str, value: float) -> None:
        with self._lock:
            self.weights[component] = value

    def get(self, component: str) -> float:
        with self._lock:
            return self.weights.get(component, 0.0)

    def shape(self, raw_reward: float, info: dict) -> float:
        """Compute shaped reward from game info dict."""
        with self._lock:
            w = dict(self.weights)

        r = raw_reward
        r += w.get("kill", 0.0) * info.get("kill", 0)
        r += w.get("damage_given", 0.0) * info.get("damage_given", 0)
        r += w.get("damage_taken", 0.0) * info.get("damage_taken", 0)
        r += w.get("death", 0.0) * int(info.get("is_dead", False))
        r += w.get("ammo_pickup", 0.0) * info.get("ammo_pickup", 0)
        r += w.get("health_pickup", 0.0) * info.get("health_pickup", 0)
        r += w.get("time_alive", 0.0)
        return r
