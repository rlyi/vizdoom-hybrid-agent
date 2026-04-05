"""PPO agent wrapper around Stable-Baselines3."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecFrameStack, VecTransposeImage

from src.env.game_env import VizDoomEnv
from src.agent.strategy_controller import StrategyController


class PPOAgent:
    def __init__(
        self,
        scenario: str = "basic",
        n_envs: int = 4,
        render: bool = False,
        device: str = "auto",
        model_path: str | None = None,
        seed: int = 42,
        n_stack: int = 4,
    ) -> None:
        self.scenario = scenario
        self.seed = seed
        self.strategy = StrategyController()

        # Fix random seeds for reproducibility
        torch.manual_seed(seed)
        np.random.seed(seed)

        def _make_env():
            return VizDoomEnv(scenario=scenario, render=render)

        vec_env = make_vec_env(_make_env, n_envs=n_envs, seed=seed)
        vec_env = VecTransposeImage(vec_env)   # HWC → CHW
        vec_env = VecFrameStack(vec_env, n_stack=n_stack)  # stack 4 frames
        self.env = vec_env

        if model_path and Path(model_path).exists():
            self.model = PPO.load(model_path, env=self.env, device=device)
            print(f"[PPOAgent] Loaded model from {model_path}")
        else:
            self.model = PPO(
                policy="CnnPolicy",
                env=self.env,
                learning_rate=2.5e-4,
                n_steps=512,
                batch_size=64,
                n_epochs=4,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.05,
                vf_coef=0.5,
                max_grad_norm=0.5,
                verbose=1,
                seed=seed,
                device=device,
                tensorboard_log="logs/tensorboard",
            )
            print(f"[PPOAgent] Created new model (seed={seed})")

    def train(
        self,
        total_timesteps: int = 200_000,
        save_path: str = "models/ppo_vizdoom",
    ) -> None:
        name_prefix = Path(save_path).stem  # e.g. ppo_basic, ppo_defend_the_center
        checkpoint_cb = CheckpointCallback(
            save_freq=10_000,
            save_path="models/checkpoints/",
            name_prefix=name_prefix,
        )
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=checkpoint_cb,
            progress_bar=True,
        )
        self.model.save(save_path)
        print(f"[PPOAgent] Model saved to {save_path}")

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, Any]:
        return self.model.predict(obs, deterministic=deterministic)

    def set_strategy(self, strategy: str) -> None:
        self.strategy.set(strategy)

    def get_strategy(self) -> str:
        return self.strategy.get()

    def close(self) -> None:
        self.env.close()
