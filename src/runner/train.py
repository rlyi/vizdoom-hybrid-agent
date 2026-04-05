"""Mode 1: Train RL agent (no LLM)."""
from __future__ import annotations

from src.agent.ppo_agent import PPOAgent
from src.runner.config import load_config


def run_train(config_path: str = "configs/default.yaml") -> None:
    cfg = load_config(config_path)
    env_cfg = cfg.get("env", {})
    train_cfg = cfg.get("train", {})

    seed = train_cfg.get("seed", 42)
    n_stack = train_cfg.get("n_stack", 4)

    print(f"[train] seed={seed}, n_stack={n_stack}, "
          f"n_envs={train_cfg.get('n_envs', 4)}, "
          f"total_timesteps={train_cfg.get('total_timesteps', 200_000)}")

    agent = PPOAgent(
        scenario=env_cfg.get("scenario", "basic"),
        n_envs=train_cfg.get("n_envs", 4),
        render=False,
        device=train_cfg.get("device", "auto"),
        seed=seed,
        n_stack=n_stack,
    )

    agent.train(
        total_timesteps=train_cfg.get("total_timesteps", 200_000),
        save_path=train_cfg.get("save_path", "models/ppo_vizdoom"),
    )
    agent.close()
    print("[train] Done.")


if __name__ == "__main__":
    run_train()
