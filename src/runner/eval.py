"""Mode 2: Evaluate trained RL agent (no LLM)."""
from __future__ import annotations

import numpy as np

from src.agent.ppo_agent import PPOAgent
from src.runner.config import load_config
from src.runner.logger import EpisodeLogger


def run_eval(config_path: str = "configs/default.yaml") -> None:
    cfg = load_config(config_path)
    env_cfg = cfg.get("env", {})
    eval_cfg = cfg.get("eval", {})
    train_cfg = cfg.get("train", {})

    seed   = train_cfg.get("seed", 42)
    n_stack = train_cfg.get("n_stack", 4)
    render  = eval_cfg.get("render", False)

    agent = PPOAgent(
        scenario=env_cfg.get("scenario", "basic"),
        n_envs=1,
        render=render,
        model_path=eval_cfg.get("model_path", "models/ppo_vizdoom.zip"),
        seed=seed,
        n_stack=n_stack,
    )

    n_episodes = eval_cfg.get("n_episodes", 100)
    logger = EpisodeLogger("logs")
    all_rewards, all_kills, all_steps = [], [], []

    obs = agent.env.reset()
    ep = 0
    total_reward = 0.0
    step = 0
    logger.begin_episode(ep)

    while ep < n_episodes:
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, done, info = agent.env.step(action)
        # VecEnv returns arrays; reward/done are arrays of length n_envs=1
        total_reward += float(reward[0])
        step += 1

        if done[0]:
            # VecEnv resets immediately on done — final game vars are lost.
            # For basic scenario: kill reward is +101, so reward > 50 = kill.
            kills = 1 if total_reward > 50 else 0
            logger.end_episode(
                total_reward=total_reward,
                kills=kills,
                survival_steps=step,
                llm_calls=0,
                llm_latency=0.0,
            )
            all_rewards.append(total_reward)
            all_kills.append(kills)
            all_steps.append(step)
            print(f"[eval] ep={ep:3d}  reward={total_reward:8.2f}  "
                  f"kills={kills}  steps={step}")

            ep += 1
            total_reward = 0.0
            step = 0
            if ep < n_episodes:
                logger.begin_episode(ep)

    mean_r = float(np.mean(all_rewards))
    std_r  = float(np.std(all_rewards))
    mean_k = float(np.mean(all_kills))
    mean_s = float(np.mean(all_steps))

    print(f"\n{'='*50}")
    print(f"[eval] {n_episodes} episodes")
    print(f"  mean reward : {mean_r:.2f} ± {std_r:.2f}")
    print(f"  mean kills  : {mean_k:.2f}")
    print(f"  mean steps  : {mean_s:.1f}")
    print(f"{'='*50}")

    agent.close()


if __name__ == "__main__":
    run_eval()
