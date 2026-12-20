"""Unit tests for M04 (src.mdp.mdp_model)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.mdp.mdp_model import (
    build_mdp,
    estimate_reward_function,
    estimate_transition_probability,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample(j: int, r: float, term: bool, trunc: bool, s: int = 0, a: int = 1) -> dict:
    return {
        "state": s,
        "action": a,
        "next_state": j,
        "reward": r,
        "terminated": term,
        "truncated": trunc,
    }


def test_build_mdp_mixed_and_terminal_bins() -> None:
    transitions = [
        _sample(1, 1.0, True, False),
        _sample(1, 2.0, False, True),
        _sample(2, 3.0, True, False),
        _sample(2, 4.0, True, True),
    ]
    mdp = build_mdp(transitions, n_states=3, n_actions=2)
    assert np.allclose(mdp["P"][0, 1], [0.0, 0.5, 0.5])
    assert np.isclose(mdp["R"][0, 1], 2.5)
    assert np.allclose(mdp["P_continue"][0, 1], [0.0, 0.25, 0.0])
    assert mdp["terminal_mask"].tolist() == [False, False, True]
    assert mdp["visits"][0, 1] == 4
    assert mdp["visits"][0, 0] == 0
    assert np.all(mdp["P"][0, 0] == 0.0)


def test_standalone_estimators_and_empty_transitions() -> None:
    visits = np.array([[2, 0], [0, 4]], dtype=np.int64)
    P = estimate_transition_probability({(0, 0, 1): 2, (1, 1, 0): 1, (1, 1, 1): 3}, visits)
    R = estimate_reward_function({(0, 0): -2.0, (1, 1): 4.0}, visits)
    assert np.allclose(P[0, 0], [0.0, 1.0])
    assert np.allclose(P[1, 1], [0.25, 0.75])
    assert np.allclose(R, [[-1.0, 0.0], [0.0, 1.0]])

    empty = build_mdp([], n_states=2, n_actions=2)
    assert empty["visits"].sum() == 0
    assert np.all(empty["P"] == 0.0)
    assert np.all(~empty["terminal_mask"])


def test_build_mdp_validation_errors() -> None:
    with pytest.raises(ValueError):
        build_mdp([], n_states=0, n_actions=2)
    with pytest.raises(ValueError):
        build_mdp([_sample(5, 1.0, False, False)], n_states=3, n_actions=2)
    with pytest.raises(ValueError):
        build_mdp([_sample(1, float("nan"), False, False)], n_states=3, n_actions=2)
    with pytest.raises(ValueError):
        build_mdp([{"state": 0, "action": 0, "next_state": 1, "reward": 1.0, "terminated": 1, "truncated": False}], 3, 2)


@pytest.mark.parametrize(
    ("env_name", "expected_shape", "expected_samples"),
    [
        ("CartPole-v1", (400, 2), 200_000),
        ("MountainCar-v0", (252, 3), 100_000),
    ],
)
def test_saved_mdp_npz_integrity(
    env_name: str, expected_shape: tuple[int, int], expected_samples: int
) -> None:
    npz_path = REPO_ROOT / "data" / "processed" / f"{env_name}_mdp.npz"
    if not npz_path.is_file():
        pytest.skip(f"Missing saved MDP: {npz_path}")

    with np.load(npz_path) as d:
        assert set(d.files) == {"P", "R", "terminal_mask", "P_continue", "visits"}
        P, R, Pc, tm, visits = d["P"], d["R"], d["P_continue"], d["terminal_mask"], d["visits"]
        n_states, n_actions = expected_shape
        assert P.shape == (n_states, n_actions, n_states)
        assert R.shape == expected_shape
        assert Pc.shape == P.shape
        assert tm.shape == (n_states,) and tm.dtype == np.bool_
        assert int(visits.sum()) == expected_samples
        seen = visits > 0
        assert np.allclose(P.sum(axis=2), seen)
        assert np.all((Pc >= 0.0) & (Pc <= P + 1e-12))
