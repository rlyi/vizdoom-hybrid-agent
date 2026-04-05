"""VizDoom Gymnasium wrapper implementing BaseEnv."""
from __future__ import annotations

import threading
from typing import Any

import cv2
import numpy as np
import gymnasium as gym
import vizdoom as vzd

from .base_env import BaseEnv
from .reward_shaper import RewardShaper


# Available built-in VizDoom scenarios
SCENARIOS = {
    "basic": vzd.scenarios_path + "/basic.cfg",
    "defend_the_center": vzd.scenarios_path + "/defend_the_center.cfg",
    "deadly_corridor": vzd.scenarios_path + "/deadly_corridor.cfg",
    "health_gathering": vzd.scenarios_path + "/health_gathering.cfg",
}


class VizDoomEnv(BaseEnv):
    """
    Gymnasium-compatible VizDoom wrapper.

    Observation: normalised RGB frame (H, W, 3) as float32 in [0, 1].
    Structured state: dict with health, ammo, kills from game variables.
    Reward: raw VizDoom reward (no extra shaping for basic scenario).
    RewardShaper is kept for hybrid LLM mode — call set_reward_weight() to activate.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        scenario: str = "basic",
        render: bool = False,
        frame_skip: int = 4,
        resolution: tuple[int, int] = (84, 84),
        reward_shaper: RewardShaper | None = None,
    ):
        self.scenario = scenario
        self.frame_skip = frame_skip
        self.resolution = resolution
        self.render_mode = "human" if render else None
        # RewardShaper is a no-op by default (all weights 0 except raw passthrough)
        self.reward_shaper = reward_shaper  # None = use raw reward

        self._game = self._make_game(render)
        self._state_lock = threading.Lock()
        self._last_state: dict[str, Any] = {}
        self._prev_kills = 0
        self._step_count = 0

        # Gymnasium spaces — uint8 [0, 255], SB3 CnnPolicy normalises internally
        h, w = resolution
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(h, w, 3), dtype=np.uint8
        )
        n_actions = self._game.get_available_buttons_size()
        self.action_space = gym.spaces.Discrete(n_actions)
        self._actions = np.eye(n_actions, dtype=np.uint8).tolist()

    # ------------------------------------------------------------------ #
    #  BaseEnv interface                                                   #
    # ------------------------------------------------------------------ #

    def reset(self, seed=None, options=None) -> tuple[np.ndarray, dict]:
        self._game.new_episode()
        self._prev_kills = 0
        self._step_count = 0
        obs = self._get_frame()
        self._update_state()
        return obs, {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        action_vec = self._actions[action]
        raw_reward = float(self._game.make_action(action_vec, self.frame_skip))

        terminated = self._game.is_episode_finished()
        obs = self._get_frame() if not terminated else np.zeros(
            self.observation_space.shape, dtype=np.uint8
        )

        info = self._collect_info()
        self._step_count += 1
        self._update_state(terminated)

        # Use RewardShaper only if explicitly set (hybrid LLM mode)
        if self.reward_shaper is not None:
            reward = self.reward_shaper.shape(raw_reward, info)
        else:
            reward = raw_reward

        return obs, reward, terminated, False, info

    def get_state(self) -> dict[str, Any]:
        with self._state_lock:
            return dict(self._last_state)

    def set_reward_weight(self, component: str, value: float) -> None:
        if self.reward_shaper is None:
            self.reward_shaper = RewardShaper()
        self.reward_shaper.set(component, value)

    @property
    def action_space_size(self) -> int:
        return self._game.get_available_buttons_size()

    def close(self) -> None:
        self._game.close()

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _make_game(self, render: bool) -> vzd.DoomGame:
        game = vzd.DoomGame()
        cfg = SCENARIOS.get(self.scenario)
        game.load_config(cfg if cfg else self.scenario)

        game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
        game.set_screen_format(vzd.ScreenFormat.RGB24)
        game.set_render_hud(False)
        game.set_render_crosshair(False)
        game.set_render_weapon(True)
        game.set_render_decals(False)
        game.set_render_particles(False)
        game.set_window_visible(render)
        game.set_sound_enabled(False)

        # Explicitly track health, ammo, kills via game variables
        game.add_available_game_variable(vzd.GameVariable.HEALTH)
        game.add_available_game_variable(vzd.GameVariable.AMMO2)
        game.add_available_game_variable(vzd.GameVariable.KILLCOUNT)

        game.init()
        return game

    def _get_frame(self) -> np.ndarray:
        state = self._game.get_state()
        if state is None:
            return np.zeros(self.observation_space.shape, dtype=np.uint8)
        frame = state.screen_buffer  # (H, W, 3) uint8
        h, w = self.resolution
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        return frame.astype(np.uint8)

    def _collect_info(self) -> dict:
        state = self._game.get_state()
        if state is None:
            return {"health": 0, "ammo": 0, "kills": 0, "kill_this_step": 0, "is_dead": True}

        gvars = state.game_variables if state.game_variables is not None else []
        health = float(gvars[0]) if len(gvars) > 0 else 0.0
        ammo   = int(gvars[1])   if len(gvars) > 1 else 0
        kills  = int(gvars[2])   if len(gvars) > 2 else 0

        kill_this_step = max(0, kills - self._prev_kills)
        self._prev_kills = kills

        return {
            "health": health,
            "ammo": ammo,
            "kills": kills,
            "kill_this_step": kill_this_step,
            "is_dead": self._game.is_player_dead(),
        }

    def _update_state(self, done: bool = False) -> None:
        state = self._game.get_state()
        health = ammo = kills = 0

        if state is not None and state.game_variables is not None:
            gvars = state.game_variables
            health = float(gvars[0]) if len(gvars) > 0 else 0.0
            ammo   = int(gvars[1])   if len(gvars) > 1 else 0
            kills  = int(gvars[2])   if len(gvars) > 2 else 0

        with self._state_lock:
            self._last_state = {
                "health": health,
                "ammo": ammo,
                "kills": kills,
                "step": self._step_count,
                "is_dead": done,
            }
