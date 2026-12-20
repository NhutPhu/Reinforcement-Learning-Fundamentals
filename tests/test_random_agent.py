"""Unit tests for M02 (src.agent.random_agent)."""

from __future__ import annotations

import numpy as np
import pytest

from src.agent.random_agent import collect_transitions, run_random_agent
from src.environment.environment import create_env

EXPECTED_KEYS = {"state", "action", "reward", "next_state", "terminated", "truncated"}


def test_run_random_agent_cartpole() -> None:
    env = create_env("CartPole-v1")
    try:
        env.reset(seed=42)
        env.action_space.seed(42)
        rewards, avg = run_random_agent(env, num_episodes=10)
        assert len(rewards) == 10
        assert np.isclose(avg, float(np.mean(rewards)))
        assert all(r >= 1.0 for r in rewards)
    finally:
        env.close()


def test_collect_transitions_schema_and_action_repeat() -> None:
    env = create_env("MountainCar-v0")
    try:
        env.reset(seed=42)
        env.action_space.seed(42)
        transitions = collect_transitions(env, num_steps=100, action_repeat=15)
        assert len(transitions) == 100
        for t in transitions:
            assert set(t.keys()) == EXPECTED_KEYS
            assert isinstance(t["state"], np.ndarray) and t["state"].shape == (2,)
            assert isinstance(t["next_state"], np.ndarray) and t["next_state"].shape == (2,)
            assert isinstance(t["action"], int) and 0 <= t["action"] < 3
            assert isinstance(t["reward"], float)
            assert isinstance(t["terminated"], bool)
            assert isinstance(t["truncated"], bool)
        # First 15 steps hold the same action (no episode ends within 15 steps)
        first_actions = {t["action"] for t in transitions[:15]}
        assert len(first_actions) == 1
    finally:
        env.close()


def test_collect_transitions_reproducibility() -> None:
    def _collect_once() -> list[dict]:
        env = create_env("CartPole-v1")
        try:
            env.reset(seed=7)
            env.action_space.seed(7)
            return collect_transitions(env, num_steps=50, action_repeat=1)
        finally:
            env.close()

    run1 = _collect_once()
    run2 = _collect_once()
    assert [t["action"] for t in run1] == [t["action"] for t in run2]
    assert all(np.array_equal(a["state"], b["state"]) for a, b in zip(run1, run2))


@pytest.mark.parametrize("bad_episodes", [0, -5, True, 2.5])
def test_run_random_agent_validation(bad_episodes: object) -> None:
    env = create_env("CartPole-v1")
    try:
        with pytest.raises((ValueError, TypeError)):
            run_random_agent(env, num_episodes=bad_episodes)  # type: ignore[arg-type]
    finally:
        env.close()


@pytest.mark.parametrize(
    ("num_steps", "action_repeat"),
    [(0, 1), (-10, 1), (True, 1), (10, 0), (10, -2), (10, True), (10, 1.5)],
)
def test_collect_transitions_validation(num_steps: object, action_repeat: object) -> None:
    env = create_env("CartPole-v1")
    try:
        with pytest.raises((ValueError, TypeError)):
            collect_transitions(env, num_steps=num_steps, action_repeat=action_repeat)  # type: ignore[arg-type]
    finally:
        env.close()
