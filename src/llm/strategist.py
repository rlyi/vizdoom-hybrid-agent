"""Async LLM strategist — runs in a background thread every N game steps."""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import TYPE_CHECKING

from .llm_provider import LLMProvider
from .prompts import SYSTEM_PROMPT, USER_TEMPLATE

if TYPE_CHECKING:
    from src.mcp.state_bridge import StateBridge
    from src.env.base_env import BaseEnv

logger = logging.getLogger(__name__)

# MCP tools schema exposed to the LLM
MCP_TOOLS = [
    {
        "name": "get_game_state",
        "description": "Return current game state JSON.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "set_strategy",
        "description": "Switch agent mode: aggressive | defensive | explore | default",
        "input_schema": {
            "type": "object",
            "properties": {"mode": {"type": "string"}},
            "required": ["mode"],
        },
    },
    {
        "name": "set_reward_weight",
        "description": "Change reward component weight.",
        "input_schema": {
            "type": "object",
            "properties": {
                "component": {"type": "string"},
                "value": {"type": "number"},
            },
            "required": ["component", "value"],
        },
    },
    {
        "name": "get_episode_stats",
        "description": "Return episode statistics.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
]


class LLMStrategist:
    def __init__(
        self,
        provider: LLMProvider,
        bridge: "StateBridge",
        env: "BaseEnv",
        episode_stats: dict,
        call_interval: int = 30,
        log_path: str = "logs/llm_calls.jsonl",
    ) -> None:
        self._provider = provider
        self._bridge = bridge
        self._env = env
        self._stats = episode_stats
        self._interval = call_interval
        self._log_path = log_path

        self._step_counter = 0
        self._running = False
        self._thread: threading.Thread | None = None
        self._pending_command: dict | None = None
        self._cmd_lock = threading.Lock()
        self._latencies: list[float] = []

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def tick(self, step: int) -> None:
        """Called every game step. Triggers async LLM call every N steps."""
        if step % self._interval == 0 and step > 0:
            t = threading.Thread(target=self._llm_cycle, daemon=True)
            t.start()

    def pop_command(self) -> dict | None:
        """Return pending command from LLM (if any) and clear it."""
        with self._cmd_lock:
            cmd = self._pending_command
            self._pending_command = None
            return cmd

    def apply_command(self, cmd: dict) -> None:
        """Apply a strategic command to env/bridge."""
        tool = cmd.get("tool_name")
        inp = cmd.get("tool_input", {})

        if tool == "set_strategy":
            mode = inp.get("mode", "default")
            self._bridge.set_strategy(mode)
            logger.info("[LLM] set_strategy → %s", mode)

        elif tool == "set_reward_weight":
            comp = inp.get("component", "")
            val = float(inp.get("value", 0.0))
            self._env.set_reward_weight(comp, val)
            logger.info("[LLM] set_reward_weight %s=%.2f", comp, val)

        elif tool == "get_episode_stats":
            pass  # informational only

    def avg_latency(self) -> float:
        if not self._latencies:
            return 0.0
        return sum(self._latencies) / len(self._latencies)

    def call_count(self) -> int:
        return len(self._latencies)

    # ------------------------------------------------------------------ #
    #  Internal                                                            #
    # ------------------------------------------------------------------ #

    def _llm_cycle(self) -> None:
        state = self._bridge.get()
        user_msg = USER_TEMPLATE.format(state_json=json.dumps(state, indent=2))

        t0 = time.monotonic()
        try:
            result = self._provider.call(SYSTEM_PROMPT, user_msg, MCP_TOOLS)
        except Exception as exc:
            logger.warning("[LLM] API error: %s", exc)
            return
        latency = time.monotonic() - t0
        self._latencies.append(latency)

        self._log(state, result, latency)

        if "tool_name" in result:
            with self._cmd_lock:
                self._pending_command = result

    def _log(self, state: dict, result: dict, latency: float) -> None:
        record = {"state": state, "llm_response": result, "latency_s": round(latency, 3)}
        try:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except OSError:
            pass
