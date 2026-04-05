from abc import abstractmethod
from typing import Any
import numpy as np
import gymnasium as gym


class BaseEnv(gym.Env):
    """Abstract interface for game environments."""

    @abstractmethod
    def reset(self) -> tuple[np.ndarray, dict]:
        """Reset environment and return initial observation."""
        ...

    @abstractmethod
    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute action, return (obs, reward, terminated, truncated, info)."""
        ...

    @abstractmethod
    def get_state(self) -> dict[str, Any]:
        """Return structured game state as dict (health, ammo, position, score, etc.)."""
        ...

    @abstractmethod
    def set_reward_weight(self, component: str, value: float) -> None:
        """Dynamically change a reward component weight."""
        ...

    @property
    @abstractmethod
    def action_space_size(self) -> int:
        ...

    @abstractmethod
    def close(self) -> None:
        ...
