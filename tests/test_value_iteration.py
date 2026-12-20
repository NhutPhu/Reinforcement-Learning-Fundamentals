"""Unit tests for M05.1 (src.dynamic_programming.value_iteration)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.dynamic_programming.value_iteration import (
    compute_q_values,
    extract_policy,
    value_iteration,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_toy_mdp() -> dict[str, np.ndarray]:
    P = np.zeros((3, 2, 3), dtype=np.float64)
    R = np.zeros((3, 2), dtype=np.float64)
    P[0, 0, 0] = 1.0
    R[0, 0] = 1.0
    P[0, 1, 1] = 1.0
    R[0, 1] = 5.0
    P[1, 0, 2] = 1.0
    R[1, 0] = 10.0
    P[1, 1, 1] = 1.0
    R[1, 1] = 2.0
    tm = np.array([False, False, True], dtype=bool)
    Pc = P.copy()
    Pc[1, 0, 2] = 0.0
    vis = np.array([[10, 10], [10, 10], [0, 0]], dtype=np.int64)
    return {"P": P, "R": R, "P_continue": Pc, "terminal_mask": tm, "visits": vis}


def test_value_iteration_analytical_and_bellman_residual() -> None:
    mdp = _make_toy_mdp()
    res = value_iteration(mdp, gamma=0.9, theta=1e-10)
    assert res["converged"] is True
    assert np.allclose(res["V"], [23.0, 20.0, 0.0], atol=1e-7)
    assert res["policy"].tolist() == [1, 1, 0]
    assert np.array_equal(res["policy"], extract_policy(mdp, res["V"], gamma=0.9))

    q = compute_q_values(res["V"], mdp["R"], mdp["P_continue"], gamma=0.9)
    residual = float(np.max(np.abs(res["V"][:2] - np.max(q[:2], axis=1))))
    assert residual < 1e-10


def test_value_iteration_negative_rewards_and_mixed_bin() -> None:
    P = np.zeros((2, 3, 2))
    R = np.zeros((2, 3))
    vis = np.zeros((2, 3), dtype=np.int64)
    P[0, 0, 0] = 1.0
    R[0, 0] = -1.0
    vis[0, 0] = 8
    P[0, 2, 1] = 1.0
    R[0, 2] = -1.0
    vis[0, 2] = 4
    Pc = np.zeros_like(P)
    Pc[0, 0, 0] = 1.0
    tm = np.array([False, True])

    res = value_iteration({"P": P, "R": R, "P_continue": Pc, "terminal_mask": tm, "visits": vis}, gamma=0.99, theta=1e-9)
    assert np.allclose(res["V"], [-1.0, 0.0], atol=1e-8)
    assert res["policy"].tolist() == [2, 0]

    mixed = value_iteration(
        {
            "P": np.array([[[1.0]]]),
            "P_continue": np.array([[[0.5]]]),
            "R": np.array([[1.0]]),
            "terminal_mask": np.array([False]),
            "visits": np.array([[20]]),
        },
        gamma=0.9,
        theta=1e-11,
    )
    assert np.isclose(mixed["V"][0], 1.0 / (1.0 - 0.9 * 0.5), atol=1e-9)


def test_value_iteration_fallback_early_stop_and_validation() -> None:
    mdp = _make_toy_mdp()
    res_min = value_iteration({"P": mdp["P"], "R": mdp["R"], "terminal_mask": mdp["terminal_mask"]}, gamma=0.9, theta=1e-10)
    assert np.allclose(res_min["V"], [23.0, 20.0, 0.0], atol=1e-7)

    res_early = value_iteration(mdp, gamma=0.9, theta=1e-12, max_iterations=1)
    assert res_early["converged"] is False
    assert res_early["num_iterations"] == 1

    for bad in ({"gamma": 1.0}, {"gamma": -0.1}, {"gamma": True}, {"theta": 0.0}, {"max_iterations": 0}, {"default_action": 5}):
        with pytest.raises(ValueError):
            value_iteration(mdp, **bad)

    with pytest.raises(TypeError):
        value_iteration([1, 2, 3])  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        compute_q_values(np.array([np.nan, 0.0, 0.0]), mdp["R"], mdp["P_continue"], gamma=0.9)


@pytest.mark.parametrize("env_name", ["CartPole-v1", "MountainCar-v0"])
def test_value_iteration_on_saved_mdps(env_name: str) -> None:
    npz_path = REPO_ROOT / "data" / "processed" / f"{env_name}_mdp.npz"
    if not npz_path.is_file():
        pytest.skip(f"Missing saved MDP: {npz_path}")

    with np.load(npz_path) as mdp:
        res = value_iteration(mdp, gamma=0.99, theta=1e-6)
        seen = res["seen_states_mask"]
        assert res["converged"] is True
        assert res["final_delta"] < 1e-6
        assert np.all(res["V"][~seen] == 0.0)
