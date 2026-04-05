"""JSON Lines episode logger."""
from __future__ import annotations

import json
import time
from pathlib import Path


class EpisodeLogger:
    def __init__(self, log_dir: str = "logs") -> None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        ts = int(time.time())
        self._path = Path(log_dir) / f"episodes_{ts}.jsonl"
        self._episode: dict = {}
        self._steps: list[dict] = []

    def begin_episode(self, episode: int) -> None:
        self._episode = {"episode": episode, "t_start": time.time()}
        self._steps = []

    def log_step(self, step: int, action: int, reward: float,
                 strategy: str, llm_cmd: dict | None = None) -> None:
        record = {
            "step": step,
            "action": action,
            "reward": round(reward, 4),
            "strategy": strategy,
        }
        if llm_cmd:
            record["llm_cmd"] = llm_cmd
        self._steps.append(record)

    def end_episode(
        self, total_reward: float, kills: int,
        survival_steps: int, llm_calls: int, llm_latency: float
    ) -> dict:
        stats = {
            **self._episode,
            "total_reward": round(total_reward, 3),
            "kills": kills,
            "survival_steps": survival_steps,
            "llm_calls": llm_calls,
            "avg_llm_latency_s": round(llm_latency, 3),
            "t_end": time.time(),
        }
        record = {**stats, "steps": self._steps}
        with open(self._path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return stats
