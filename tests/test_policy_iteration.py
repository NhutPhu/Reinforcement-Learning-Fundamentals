"""Independent unit tests for M05.2 (src.dynamic_programming.policy_iteration)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.dynamic_programming.policy_iteration import (
    compute_q_values,
    policy_evaluation,
    policy_improvement,
    policy_iteration,
)
from src.dynamic_programming.value_iteration import extract_policy, value_iteration
from src.mdp.mdp_model import build_mdp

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


def test_policy_evaluation_analytical_and_warm_start() -> None:
    mdp = _make_toy_mdp()
    gamma = 0.9

    eval_0 = policy_evaluation(mdp, policy=[0, 0, 0], gamma=gamma, theta=1e-10)
    assert eval_0["converged"] is True
    assert np.allclose(eval_0["V"], [10.0, 10.0, 0.0], atol=1e-8)
    assert eval_0["seen_states_mask"].tolist() == [True, True, False]

    eval_opt = policy_evaluation(mdp, policy=[1, 1, 0], gamma=gamma, theta=1e-10)
    assert eval_opt["converged"] is True
    assert np.allclose(eval_opt["V"], [23.0, 20.0, 0.0], atol=1e-8)

    eval_warm = policy_evaluation(
        mdp,
        policy=[1, 1, 0],
        gamma=gamma,
        theta=1e-10,
        V_init=eval_0["V"],
    )
    assert eval_warm["converged"] is True
    assert np.allclose(eval_warm["V"], [23.0, 20.0, 0.0], atol=1e-8)
    assert eval_warm["num_iterations"] < eval_opt["num_iterations"]


def test_policy_improvement_and_tie_breaking_stability() -> None:
    mdp = _make_toy_mdp()
    gamma = 0.9

    # Greedy improvement from V=[10, 10, 0]: Q(0)=[10, 14]->1, Q(1)=[10, 11]->1
    new_pol, stable = policy_improvement(
        mdp, V=np.array([10.0, 10.0, 0.0]), current_policy=[0, 0, 0], gamma=gamma
    )
    assert stable is False
    assert new_pol.tolist() == [1, 1, 0]

    # At optimal value function, optimal policy must be reported stable
    opt_pol, stable_opt = policy_improvement(
        mdp, V=np.array([23.0, 20.0, 0.0]), current_policy=[1, 1, 0], gamma=gamma
    )
    assert stable_opt is True
    assert opt_pol.tolist() == [1, 1, 0]

    # Exact / near-ULP symmetric tie should preserve incumbent action 1 (no cycling)
    P_tie = np.zeros((2, 2, 2), dtype=np.float64)
    P_tie[0, 0, 1] = 1.0
    P_tie[0, 1, 1] = 1.0
    R_tie = np.array([[1.0, 1.0 - 1e-14], [0.0, 0.0]], dtype=np.float64)
    Pc_tie = np.zeros_like(P_tie)
    tm_tie = np.array([False, True], dtype=bool)
    vis_tie = np.array([[5, 5], [0, 0]], dtype=np.int64)
    mdp_tie = {"P": P_tie, "R": R_tie, "P_continue": Pc_tie, "terminal_mask": tm_tie, "visits": vis_tie}

    pol_tie, stable_tie = policy_improvement(
        mdp_tie, V=np.zeros(2), current_policy=[1, 0], gamma=0.9
    )
    assert stable_tie is True
    assert pol_tie.tolist() == [1, 0]


def test_policy_iteration_toy_mdp_and_custom_initial_policy() -> None:
    mdp = _make_toy_mdp()
    res = policy_iteration(mdp, gamma=0.9, theta=1e-10)
    assert res["converged"] is True
    assert np.allclose(res["V"], [23.0, 20.0, 0.0], atol=1e-8)
    assert res["policy"].tolist() == [1, 1, 0]
    assert res["policy_changes"][-1] == 0
    assert res["bellman_residual"] < 1e-10
    assert res["total_eval_iterations"] == sum(res["eval_iterations"])

    # Starting from optimal active actions with non-default action at terminal state
    res_opt = policy_iteration(mdp, gamma=0.9, theta=1e-10, initial_policy=[1, 1, 1])
    assert res_opt["converged"] is True
    assert res_opt["num_iterations"] == 1
    assert res_opt["policy"].tolist() == [1, 1, 0]
    assert res_opt["policy_changes"] == [0]


def test_policy_iteration_negative_rewards_and_unseen_action_trap() -> None:
    P = np.zeros((2, 3, 2), dtype=np.float64)
    R = np.zeros((2, 3), dtype=np.float64)
    vis = np.zeros((2, 3), dtype=np.int64)
    P[0, 0, 0] = 1.0
    R[0, 0] = -1.0
    vis[0, 0] = 8
    P[0, 2, 1] = 1.0
    R[0, 2] = -1.0
    vis[0, 2] = 4
    Pc = np.zeros_like(P)
    Pc[0, 0, 0] = 1.0
    tm = np.array([False, True], dtype=bool)

    mdp = {"P": P, "R": R, "P_continue": Pc, "terminal_mask": tm, "visits": vis}
    # Force default_action=1 (the unseen action) and explicitly start on unseen action
    res = policy_iteration(
        mdp, gamma=0.99, theta=1e-9, default_action=1, initial_policy=[1, 0]
    )
    assert res["converged"] is True
    assert np.allclose(res["V"], [-1.0, 0.0], atol=1e-8)
    assert res["policy"].tolist() == [2, 1]

    # Starting on self-loop action 0 must immediately improve to terminating action 2
    res_from_0 = policy_iteration(mdp, gamma=0.99, theta=1e-9, initial_policy=[0, 0])
    assert res_from_0["converged"] is True
    assert np.allclose(res_from_0["V"], [-1.0, 0.0], atol=1e-8)
    assert res_from_0["policy"].tolist() == [2, 0]


def test_policy_iteration_mixed_bin_p_continue_less_than_p() -> None:
    mdp = {
        "P": np.array([[[1.0]]]),
        "P_continue": np.array([[[0.5]]]),
        "R": np.array([[1.0]]),
        "terminal_mask": np.array([False]),
        "visits": np.array([[20]]),
    }
    res = policy_iteration(mdp, gamma=0.9, theta=1e-11)
    assert res["converged"] is True
    assert np.isclose(res["V"][0], 1.0 / (1.0 - 0.9 * 0.5), atol=1e-9)


def test_policy_iteration_fallback_and_build_mdp_integration() -> None:
    mdp = _make_toy_mdp()
    minimal_mdp = {"P": mdp["P"], "R": mdp["R"], "terminal_mask": mdp["terminal_mask"]}
    res = policy_iteration(minimal_mdp, gamma=0.9, theta=1e-10)
    assert res["converged"] is True
    assert np.allclose(res["V"], [23.0, 20.0, 0.0], atol=1e-8)
    assert res["policy"].tolist() == [1, 1, 0]

    # Build a synthetic MDP directly using M04 build_mdp()
    transitions = [
        {"state": 0, "action": 0, "reward": -1.0, "next_state": 0, "terminated": False, "truncated": False},
        {"state": 0, "action": 1, "reward": 5.0, "next_state": 1, "terminated": True, "truncated": False},
    ]
    built = build_mdp(transitions, n_states=3, n_actions=2)
    res_built = policy_iteration(built, gamma=0.95, theta=1e-9)
    res_vi = value_iteration(built, gamma=0.95, theta=1e-9)
    assert res_built["converged"] is True
    assert np.allclose(res_built["V"], [5.0, 0.0, 0.0], atol=1e-9)
    assert res_built["policy"].tolist() == [1, 0, 0]
    assert np.allclose(res_built["V"], res_vi["V"], atol=1e-8)
    assert np.array_equal(res_built["policy"], res_vi["policy"])


def test_policy_iteration_early_stop_and_empty_active_states() -> None:
    mdp = _make_toy_mdp()

    # Cap outer iterations to 1 when optimal policy needs at least 2 outer cycles
    res_cap = policy_iteration(
        mdp, gamma=0.9, theta=1e-10, max_iterations=1, initial_policy=[0, 0, 0]
    )
    assert res_cap["converged"] is False
    assert res_cap["num_iterations"] == 1
    assert np.array_equal(res_cap["policy"], extract_policy(mdp, res_cap["V"], gamma=0.9))

    # Even if policy doesn't change, incomplete inner evaluation must NOT report converged=True
    res_eval_cap = policy_iteration(
        mdp, gamma=0.9, theta=1e-10, max_iterations=2, max_eval_iterations=1, initial_policy=[1, 1, 0]
    )
    assert res_eval_cap["converged"] is False

    # All-terminal MDP converges cleanly in 1 iteration with zero values
    all_term = {
        "P": np.zeros((2, 2, 2)),
        "R": np.zeros((2, 2)),
        "terminal_mask": np.array([True, True]),
        "visits": np.zeros((2, 2), dtype=np.int64),
    }
    res_empty = policy_iteration(all_term, default_action=1)
    # Verify positional call matching DESIGN.md signature policy_iteration(mdp, gamma, theta)
    res_pos = policy_iteration(mdp, 0.9, 1e-10)
    assert res_pos["converged"] is True
    assert res_pos["final_delta"] == res_pos["deltas"][-1] == res_pos["bellman_residual"]
    assert res_pos["final_delta"] < 1e-10
    assert len(res_pos["outer_value_deltas"]) == res_pos["num_iterations"]

    # Myopic gamma=0.0 picks immediate rewards only
    res_zero = policy_iteration(mdp, gamma=0.0, theta=1e-10)
    assert res_zero["converged"] is True
    assert np.allclose(res_zero["V"], [5.0, 10.0, 0.0], atol=1e-10)
    assert res_zero["policy"].tolist() == [1, 0, 0]

    # Tight theta with high gamma still guarantees bellman_residual < theta
    res_tight = policy_iteration(mdp, gamma=0.99, theta=1e-10)
    assert res_tight["converged"] is True
    assert res_tight["final_delta"] < 1e-10
    assert res_tight["bellman_residual"] < 1e-10

    assert res_empty["converged"] is True
    assert res_empty["num_iterations"] == 1
    assert np.all(res_empty["V"] == 0.0)
    assert res_empty["policy"].tolist() == [1, 1]
    assert res_empty["final_delta"] == 0.0


def test_policy_iteration_validation_errors() -> None:
    mdp = _make_toy_mdp()

    for bad_kwargs in (
        {"gamma": 1.0},
        {"gamma": -0.1},
        {"gamma": True},
        {"theta": 0.0},
        {"theta": -1e-6},
        {"max_iterations": 0},
        {"max_eval_iterations": 0},
        {"max_eval_iterations": False},
        {"default_action": 2},
        {"default_action": -1},
        {"initial_policy": [0, 1]},
        {"initial_policy": [True, False, True]},
        {"initial_policy": [0.0, 1.0, 0.0]},
        {"initial_policy": [0, 2, 0]},
    ):
        with pytest.raises(ValueError):
            policy_iteration(mdp, **bad_kwargs)

    for bad_mdp in ([1, 2], np.zeros((2, 2)), "invalid"):
        with pytest.raises(TypeError):
            policy_iteration(bad_mdp)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        policy_evaluation(mdp, policy=[True, False, True])

    with pytest.raises(ValueError):
        policy_evaluation(mdp, policy=[0, 1, 0], V_init=np.array([np.nan, 0.0, 0.0]))

    with pytest.raises(ValueError):
        policy_improvement(mdp, V=np.zeros(3), tie_tol=-1e-3)


@pytest.mark.parametrize("env_name", ["CartPole-v1", "MountainCar-v0"])
def test_policy_iteration_matches_value_iteration_on_saved_mdps(env_name: str) -> None:
    npz_path = REPO_ROOT / "data" / "processed" / f"{env_name}_mdp.npz"
    if not npz_path.is_file():
        pytest.skip(f"Missing saved MDP: {npz_path}")

    with np.load(npz_path) as mdp:
        pi_res = policy_iteration(mdp, gamma=0.99, theta=1e-6, default_action=0)
        vi_res = value_iteration(mdp, gamma=0.99, theta=1e-6, default_action=0)

        seen = pi_res["seen_states_mask"]
        assert pi_res["converged"] is True
        assert pi_res["V"].shape == vi_res["V"].shape
        assert pi_res["V"].dtype == np.float64
        assert pi_res["policy"].shape == vi_res["policy"].shape
        assert pi_res["policy"].dtype == np.int64
        assert np.array_equal(seen, vi_res["seen_states_mask"])
        assert np.all(pi_res["V"][~seen] == 0.0)
        assert pi_res["bellman_residual"] < 1e-6
        assert pi_res["final_delta"] == pi_res["deltas"][-1] == pi_res["bellman_residual"]
        assert pi_res["final_delta"] < pi_res["theta"]
        assert len(pi_res["outer_value_deltas"]) == pi_res["num_iterations"]
        assert np.array_equal(pi_res["policy"][seen], vi_res["policy"][seen])
        assert np.allclose(pi_res["V"], vi_res["V"], atol=1e-4)

        # Verify consistency with compute_q_values
        q_pi = compute_q_values(pi_res["V"], mdp["R"], mdp["P_continue"], gamma=0.99)
        valid_sa = mdp["visits"] > 0
        residual = float(
            np.max(np.abs(pi_res["V"][seen] - np.max(np.where(valid_sa, q_pi, -np.inf)[seen], axis=1)))
        )
        assert residual < 1e-6
