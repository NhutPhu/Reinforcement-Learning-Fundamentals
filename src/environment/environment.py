"""Module M01: Khởi tạo và cung cấp thông tin môi trường Gymnasium."""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np


ENV_METADATA = {
    "CartPole-v1": {
        "observation_names": ("Vị trí xe", "Vận tốc xe", "Góc thanh", "Vận tốc góc"),
        "action_meanings": {0: "Đẩy trái", 1: "Đẩy phải"},
        "reward": "+1.0 mỗi bước (kể cả bước kết thúc).",
        "termination": "|x| > 2.4 hoặc |theta| > 12° (0.2095 rad).",
    },
    "MountainCar-v0": {
        "observation_names": ("Vị trí xe", "Vận tốc xe"),
        "action_meanings": {0: "Tăng tốc trái", 1: "Không tăng tốc", 2: "Tăng tốc phải"},
        "reward": "-1.0 mỗi bước cho đến khi tới đích.",
        "termination": "x >= 0.5 và v >= 0 (tới đỉnh dốc phải).",
    },
}


@dataclass
class EnvInfo:
    """Thông tin chuẩn hóa của một môi trường."""

    env_id: str
    observation_shape: tuple[int, ...]
    observation_low: np.ndarray
    observation_high: np.ndarray
    observation_names: tuple[str, ...]
    n_actions: int
    action_meanings: dict[int, str]
    reward: str
    termination: str
    max_steps: int


class Environment:
    """Wrapper gọn cho môi trường Gymnasium (CartPole-v1, MountainCar-v0).

    Input : env_name ("CartPole-v1" | "MountainCar-v0")
    Output: giao diện tương tác (reset, step, sample_action) & thông tin EnvInfo
    """

    def __init__(self, env_name: str, render_mode: str | None = None) -> None:
        self.name = env_name
        self.env = gym.make(env_name, render_mode=render_mode)
        self.n_actions = int(self.env.action_space.n)
        self.max_steps = int(self.env.spec.max_episode_steps)

    def seed(self, seed: int) -> None:
        """Gắn seed cho không gian hành động (môi trường nhận seed khi gọi reset)."""
        self.env.action_space.seed(seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        state, _ = self.env.reset(seed=seed)
        return state

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool]:
        next_state, reward, terminated, truncated, _ = self.env.step(action)
        return next_state, float(reward), bool(terminated), bool(truncated)

    def sample_action(self) -> int:
        return int(self.env.action_space.sample())

    def is_success(self, terminated: bool, steps: int) -> bool:
        return (not terminated and steps >= self.max_steps) if self.name == "CartPole-v1" else terminated

    def info(self) -> EnvInfo:
        meta = ENV_METADATA[self.name]
        return EnvInfo(
            env_id=self.name,
            observation_shape=self.env.observation_space.shape,
            observation_low=self.env.observation_space.low.copy(),
            observation_high=self.env.observation_space.high.copy(),
            observation_names=meta["observation_names"],
            n_actions=self.n_actions,
            action_meanings=meta["action_meanings"],
            reward=meta["reward"],
            termination=meta["termination"],
            max_steps=self.max_steps,
        )

    def close(self) -> None:
        self.env.close()
