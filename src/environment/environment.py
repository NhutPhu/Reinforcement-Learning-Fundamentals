"""Module M01: create and inspect CartPole-v1 and MountainCar-v0."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym

_ENV_METADATA: dict[str, dict[str, Any]] = {
    "CartPole-v1": {
        "observation_names": (
            "Vị trí xe",
            "Vận tốc xe",
            "Góc thanh",
            "Vận tốc góc của thanh",
        ),
        "action_meanings": {
            0: "Đẩy xe sang trái",
            1: "Đẩy xe sang phải",
        },
        "reward_description": (
            "+1.0 cho mỗi bước, kể cả bước kết thúc "
            "(mặc định, sutton_barto_reward=False)."
        ),
    },
    "MountainCar-v0": {
        "observation_names": ("Vị trí xe", "Vận tốc xe"),
        "action_meanings": {
            0: "Tăng tốc sang trái",
            1: "Không tăng tốc",
            2: "Tăng tốc sang phải",
        },
        "reward_description": (
            "-1.0 cho mỗi bước cho đến khi xe tới đích trên đỉnh dốc bên phải."
        ),
    },
}

SUPPORTED_ENVS: tuple[str, ...] = tuple(_ENV_METADATA)


def _check_supported(env_id: str | None) -> None:
    """Raise ValueError if ``env_id`` is not supported."""
    if env_id not in SUPPORTED_ENVS:
        raise ValueError(
            f"Unsupported environment '{env_id}'. "
            f"Valid environment names are: {', '.join(SUPPORTED_ENVS)}."
        )


def create_env(env_name: str) -> gym.Env:
    """Create one of the ``SUPPORTED_ENVS``; raise ValueError otherwise."""
    _check_supported(env_name)
    return gym.make(env_name)


def _termination_conditions(env: gym.Env) -> list[str]:
    """Describe termination rules using the thresholds stored in the env."""
    raw = env.unwrapped
    if env.spec.id == "CartPole-v1":
        x = raw.x_threshold
        theta = raw.theta_threshold_radians
        return [
            f"Vị trí xe vượt +/-{x:.1f} (x < -{x:.1f} hoặc x > {x:.1f}).",
            f"Góc thanh vượt +/-{math.degrees(theta):.1f} độ "
            f"(|theta| > {theta:.4f} rad).",
        ]
    return [
        f"Vị trí xe >= {raw.goal_position} và vận tốc xe >= "
        f"{raw.goal_velocity:g} (xe tới đích trên đỉnh dốc bên phải)."
    ]


def get_env_info(env: gym.Env) -> dict[str, Any]:
    """Return space, reward and episode-end information for a supported env.

    Keys: env_id, observation_shape, observation_low, observation_high,
    observation_names, n_actions, action_meanings, reward_description,
    termination_conditions, truncation_conditions, max_episode_steps.

    Descriptions assume the env was built with ``create_env`` (default options).
    """
    env_id = env.spec.id if env.spec else None
    _check_supported(env_id)
    meta = _ENV_METADATA[env_id]
    max_steps = env.spec.max_episode_steps

    return {
        "env_id": env_id,
        "observation_shape": env.observation_space.shape,
        "observation_low": env.observation_space.low.copy(),
        "observation_high": env.observation_space.high.copy(),
        "observation_names": list(meta["observation_names"]),
        "n_actions": int(env.action_space.n),
        "action_meanings": dict(meta["action_meanings"]),
        "reward_description": meta["reward_description"],
        "termination_conditions": _termination_conditions(env),
        "truncation_conditions": (
            f"Episode đạt {max_steps} bước "
            "(do wrapper TimeLimit của Gymnasium)."
        ),
        "max_episode_steps": max_steps,
    }