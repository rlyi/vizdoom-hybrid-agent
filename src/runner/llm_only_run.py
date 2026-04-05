"""Mode 4: Pure LLM mode — LLM directly controls every action (no RL)."""
from __future__ import annotations

import json
import time

import numpy as np

from src.env.game_env import VizDoomEnv
from src.llm.llm_provider import make_provider
from src.llm.prompts import SYSTEM_PROMPT, USER_TEMPLATE
from src.mcp.state_bridge import StateBridge
from src.runner.config import load_config
from src.runner.logger import EpisodeLogger

ACTION_MAP = {
    "MOVE_LEFT": 0,
    "MOVE_RIGHT": 1,
    "ATTACK": 2,
}

LLM_ACTION_TOOLS = [
    {
        "name": "take_action",
        "description": "Execute a game action. action: MOVE_LEFT | MOVE_RIGHT | ATTACK",
        "input_schema": {
            "type": "object",
            "properties": {"action": {"type": "string"}},
            "required": ["action"],
        },
    }
]

SYSTEM_LLM_ONLY = """\
You are directly controlling a VizDoom character. On each step you receive
the current game state and must choose exactly one action by calling take_action.
Actions: MOVE_LEFT, MOVE_RIGHT, ATTACK.
Keep the character alive and kill as many enemies as possible.
"""


def run_llm_only(config_path: str = "configs/default.yaml") -> None:
    cfg = load_config(config_path)
    env_cfg = cfg.get("env", {})
    eval_cfg = cfg.get("eval", {})
    llm_cfg = cfg.get("llm", {})

    env = VizDoomEnv(
        scenario=env_cfg.get("scenario", "basic"),
        render=eval_cfg.get("render", False),
    )
    bridge = StateBridge()
    logger = EpisodeLogger("logs")
    provider = make_provider(llm_cfg)

    n_episodes = eval_cfg.get("n_episodes", 10)
    all_rewards = []
    latencies = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        total_reward = 0.0
        step = 0
        done = False
        logger.begin_episode(ep)

        while not done:
            state = env.get_state()
            bridge.update(state)
            user_msg = USER_TEMPLATE.format(state_json=json.dumps(state, indent=2))

            t0 = time.monotonic()
            try:
                result = provider.call(SYSTEM_LLM_ONLY, user_msg, LLM_ACTION_TOOLS)
            except Exception as e:
                print(f"[llm_only] API error: {e}")
                result = {"tool_name": "take_action", "tool_input": {"action": "ATTACK"}}
            latency = time.monotonic() - t0
            latencies.append(latency)

            action_name = result.get("tool_input", {}).get("action", "ATTACK")
            action_idx = ACTION_MAP.get(action_name, 2)

            obs, reward, terminated, truncated, info = env.step(action_idx)
            done = terminated or truncated
            total_reward += reward
            logger.log_step(step, action_idx, reward, "llm_only", result)
            step += 1

        state = env.get_state()
        logger.end_episode(
            total_reward=total_reward,
            kills=state.get("kills", 0),
            survival_steps=step,
            llm_calls=step,
            llm_latency=float(np.mean(latencies)) if latencies else 0.0,
        )
        all_rewards.append(total_reward)
        avg_lat = float(np.mean(latencies)) if latencies else 0.0
        print(
            f"[llm_only] ep={ep:3d}  reward={total_reward:8.2f}  "
            f"kills={state.get('kills', 0)}  avg_latency={avg_lat:.2f}s"
        )

    mean_r = float(np.mean(all_rewards))
    print(f"\n[llm_only] {n_episodes} episodes — mean reward: {mean_r:.2f}")
    env.close()


if __name__ == "__main__":
    run_llm_only()
