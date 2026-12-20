"""Unit tests for M03 (src.discretization.state_discretizer)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from src.agent.random_agent import collect_transitions
from src.discretization.state_discretizer import (
    DEFAULT_CONFIGS,
    StateDiscretizer,
    create_discretizer,
    discretize_state,
    discretize_transitions,
)
from src.environment.environment import create_env


@pytest.mark.parametrize(
    ("env_name", "expected_states"),
    [("CartPole-v1", 400), ("MountainCar-v0", 252)],
)
def test_default_configs_and_roundtrip(env_name: str, expected_states: int) -> None:
    disc = StateDiscretizer.from_env_name(env_name)
    assert disc.n_states == expected_states
    assert disc.discretize(disc.low) == 0
    assert disc.discretize(disc.high) == disc.n_states - 1
    assert disc.decode(0) == (0,) * disc.n_dims
    assert disc.decode(disc.n_states - 1) == tuple(int(b) - 1 for b in disc.bins)
    assert len(disc.state_mapping()) == disc.n_states

    for state_id in np.linspace(0, disc.n_states - 1, 50, dtype=int):
        assert disc.discretize(disc.bin_center(int(state_id))) == int(state_id)


def test_inf_and_large_values_no_warning_and_nan_raises() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for env_name in DEFAULT_CONFIGS:
            disc = StateDiscretizer.from_env_name(env_name)
            top = tuple(int(b) - 1 for b in disc.bins)
            zero = (0,) * disc.n_dims
            for big in (np.inf, 1e20):
                assert disc.bin_indices(np.full(disc.n_dims, big)) == top
                assert disc.bin_indices(np.full(disc.n_dims, -big)) == zero
            bad = np.array(disc.low, dtype=float)
            bad[0] = np.nan
            with pytest.raises(ValueError):
                disc.bin_indices(bad)
            with pytest.raises(ValueError):
                disc.discretize(bad)


def test_init_and_decode_validation() -> None:
    with pytest.raises(ValueError):
        StateDiscretizer((-np.inf, 0.0), (1.0, 1.0), (2, 2))
    with pytest.raises(ValueError):
        StateDiscretizer((0.0, 0.0), (1.0, np.nan), (2, 2))
    with pytest.raises(ValueError):
        StateDiscretizer((1.0, 0.0), (0.0, 1.0), (2, 2))
    with pytest.raises((ValueError, TypeError)):
        StateDiscretizer((0.0, 0.0), (1.0, 1.0), (2, 6.5))  # type: ignore[arg-type]
    with pytest.raises((ValueError, TypeError)):
        StateDiscretizer((0.0, 0.0), (1.0, 1.0), (2, True))  # type: ignore[arg-type]

    disc = StateDiscretizer((0.0, 0.0), (1.0, 1.0), (2, 3))
    with pytest.raises(ValueError):
        disc.decode(-1)
    with pytest.raises(ValueError):
        disc.decode(disc.n_states)


def test_module_api_and_discretize_transitions() -> None:
    env = create_env("CartPole-v1")
    try:
        env.reset(seed=42)
        env.action_space.seed(42)
        raw = collect_transitions(env, num_steps=20)
        disc = create_discretizer(env, bins=(2, 3, 4, 5))
        assert disc.n_states == 120
        sid = discretize_state(raw[0]["state"], discretizer=disc)
        assert 0 <= sid < disc.n_states
        discrete = discretize_transitions(raw, discretizer=disc)
        assert len(discrete) == len(raw)
        for before, after in zip(raw, discrete):
            assert 0 <= after["state"] < disc.n_states
            assert 0 <= after["next_state"] < disc.n_states
            assert after["action"] == before["action"]
            assert after["reward"] == before["reward"]
            assert after["terminated"] == before["terminated"]
            assert after["truncated"] == before["truncated"]
    finally:
        env.close()
