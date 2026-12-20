"""Unit tests for M01 (src.environment.environment)."""

from __future__ import annotations

import numpy as np
import pytest

from src.environment.environment import SUPPORTED_ENVS, create_env, get_env_info


@pytest.mark.parametrize(
    ("env_name", "obs_shape", "n_actions", "max_steps"),
    [
        ("CartPole-v1", (4,), 2, 500),
        ("MountainCar-v0", (2,), 3, 200),
    ],
)
def test_create_env_and_info(
    env_name: str, obs_shape: tuple[int, ...], n_actions: int, max_steps: int
) -> None:
    assert env_name in SUPPORTED_ENVS
    env = create_env(env_name)
    try:
        info = get_env_info(env)
        assert info["env_id"] == env_name
        assert info["observation_shape"] == obs_shape
        assert info["n_actions"] == n_actions
        assert info["max_episode_steps"] == max_steps
        assert len(info["observation_names"]) == obs_shape[0]
        assert set(info["action_meanings"].keys()) == set(range(n_actions))
        assert isinstance(info["termination_conditions"], list) and info["termination_conditions"]
        assert isinstance(info["reward_description"], str) and info["reward_description"]

        obs, _ = env.reset(seed=42)
        assert obs.shape == obs_shape
        assert np.all(np.isfinite(obs))
    finally:
        env.close()


def test_create_env_rejects_unsupported() -> None:
    with pytest.raises(ValueError):
        create_env("Acrobot-v1")
