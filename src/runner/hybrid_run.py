"""Mode 3: Hybrid run — trained RL agent + LLM strategist via MCP."""
from __future__ import annotations

import numpy as np

from src.agent.ppo_agent import PPOAgent
from src.env.game_env import VizDoomEnv
from src.llm.llm_provider import make_provider
from src.llm.strategist import LLMStrategist
from src.mcp.state_bridge import StateBridge
from src.runner.config import load_config
from src.runner.logger import EpisodeLogger


def run_hybrid(config_path: str = "configs/default.yaml") -> None:
    cfg = load_config(config_path)
    env_cfg = cfg.get("env", {})
    eval_cfg = cfg.get("eval", {})
    llm_cfg = cfg.get("llm", {})

    env = VizDoomEnv(
        scenario=env_cfg.get("scenario", "basic"),
        render=eval_cfg.get("render", False),
    )
    bridge = StateBridge()
    episode_stats: dict = {}
    logger = EpisodeLogger("logs")

    agent = PPOAgent(
        scenario=env_cfg.get("scenario", "basic"),
        n_envs=1,
        render=False,
        model_path=eval_cfg.get("model_path", "models/ppo_vizdoom.zip"),
    )

    provider = make_provider(llm_cfg)
    strategist = LLMStrategist(
        provider=provider,
        bridge=bridge,
        env=env,
        episode_stats=episode_stats,
        call_interval=llm_cfg.get("call_interval", 30),
        log_path="logs/llm_calls.jsonl",
    )

    n_episodes = eval_cfg.get("n_episodes", 10)
    all_rewards = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        total_reward = 0.0
        step = 0
        done = False
        logger.begin_episode(ep)

        while not done:
            # LLM tick — may launch async call
            strategist.tick(step)

            # Apply any pending LLM command
            cmd = strategist.pop_command()
            if cmd:
                strategist.apply_command(cmd)

            # RL action
            action, _ = agent.predict(obs[np.newaxis], deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action[0]))
            done = terminated or truncated
            total_reward += reward

            # Update shared state
            bridge.update(env.get_state())

            logger.log_step(step, int(action[0]), reward,
                            bridge.get_strategy(), cmd)
            step += 1

        state = env.get_state()
        episode_stats.update({
            "kills": state.get("kills", 0),
            "total_reward": total_reward,
            "survival_steps": step,
        })

        stats = logger.end_episode(
            total_reward=total_reward,
            kills=state.get("kills", 0),
            survival_steps=step,
            llm_calls=strategist.call_count(),
            llm_latency=strategist.avg_latency(),
        )
        all_rewards.append(total_reward)
        print(
            f"[hybrid] ep={ep:3d}  reward={total_reward:8.2f}  "
            f"kills={state.get('kills', 0)}  "
            f"llm_calls={strategist.call_count()}  "
            f"strategy={bridge.get_strategy()}"
        )

    mean_r = float(np.mean(all_rewards))
    print(f"\n[hybrid] {n_episodes} episodes — mean reward: {mean_r:.2f}")

    env.close()
    agent.close()


if __name__ == "__main__":
    run_hybrid()
