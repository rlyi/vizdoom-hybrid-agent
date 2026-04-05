"""MCP server exposing game state tools to the LLM strategist."""
from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING

from fastmcp import FastMCP

from .state_bridge import StateBridge

if TYPE_CHECKING:
    from src.env.base_env import BaseEnv

mcp = FastMCP("vizdoom-agent")

# Shared objects injected at startup
_bridge: StateBridge | None = None
_env: "BaseEnv | None" = None
_episode_stats: dict = {}


def init(bridge: StateBridge, env: "BaseEnv", stats: dict) -> None:
    """Called once at startup to inject shared objects."""
    global _bridge, _env, _episode_stats
    _bridge = bridge
    _env = env
    _episode_stats = stats


# ------------------------------------------------------------------ #
#  MCP Tools                                                           #
# ------------------------------------------------------------------ #

@mcp.tool()
def get_game_state() -> str:
    """Return current game state as JSON: health, ammo, kills, position, strategy."""
    if _bridge is None:
        return json.dumps({"error": "server not initialized"})
    return json.dumps(_bridge.get())


@mcp.tool()
def get_screenshot() -> str:
    """Return current game frame as base64-encoded PNG."""
    if _env is None:
        return json.dumps({"error": "env not available"})
    try:
        import cv2
        import numpy as np
        state = _env.get_state()
        # Return placeholder if no frame cached; real impl reads from env
        return json.dumps({"screenshot": "base64_png_placeholder", "state": state})
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def set_strategy(mode: str) -> str:
    """
    Switch RL agent behaviour mode.
    mode: 'aggressive' | 'defensive' | 'explore' | 'default'
    """
    valid = {"aggressive", "defensive", "explore", "default"}
    if mode not in valid:
        return json.dumps({"error": f"unknown mode '{mode}', valid: {sorted(valid)}"})
    if _bridge is None:
        return json.dumps({"error": "server not initialized"})
    _bridge.set_strategy(mode)
    return json.dumps({"ok": True, "strategy": mode})


@mcp.tool()
def set_reward_weight(component: str, value: float) -> str:
    """
    Dynamically change a reward component weight.
    component: e.g. 'kill', 'damage_taken', 'health_pickup'
    value: new float weight
    """
    if _env is None:
        return json.dumps({"error": "env not available"})
    _env.set_reward_weight(component, value)
    return json.dumps({"ok": True, "component": component, "value": value})


@mcp.tool()
def get_episode_stats() -> str:
    """Return current episode statistics: kills, damage, survival time, total reward."""
    return json.dumps(_episode_stats)


@mcp.tool()
def get_scenario_info() -> str:
    """Return scenario description: name, available actions, win conditions."""
    info = {
        "scenario": "VizDoom",
        "actions": ["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"],
        "win_condition": "Maximize kills / survive",
        "strategies": ["aggressive", "defensive", "explore", "default"],
    }
    return json.dumps(info)
