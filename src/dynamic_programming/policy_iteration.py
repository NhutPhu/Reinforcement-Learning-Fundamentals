"""Module M05.2: Policy Iteration (Policy Evaluation & Improvement) on an Estimated MDP."""

from __future__ import annotations

from collections.abc import Mapping
import time
from typing import Any

import numpy as np

from .value_iteration import (
    _extract_mdp_arrays,
    _is_int_scalar,
    _is_real_scalar,
    _validate_hyperparameters,
    compute_q_values,
)


def _validate_policy_array(policy: Any, n_states: int, n_actions: int) -> np.ndarray:
    """Validate deterministic policy array of shape (n_states,) with integer actions."""
    arr = np.asarray(policy)
    if arr.ndim != 1 or arr.shape != (n_states,):
        raise ValueError(
            f"policy must be a 1-D integer array of shape {(n_states,)}, got {arr.shape}."
        )
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"policy must have an integer (non-boolean) dtype, got {arr.dtype}."
        )
    if np.any((arr < 0) | (arr >= n_actions)):
        raise ValueError(
            f"All actions in policy must be in [0, {n_actions})."
        )
    return arr.astype(np.int64, copy=True)


def _validate_v_init(V_init: Any, n_states: int) -> np.ndarray:
    """Validate optional initial value vector V_init."""
    if V_init is None:
        return np.zeros(n_states, dtype=np.float64)
    arr = np.asarray(V_init)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(
            f"V_init must have a finite numeric (non-boolean) dtype, got {arr.dtype}."
        )
    arr_f = arr.astype(np.float64, copy=True)
    if arr_f.shape != (n_states,) or not np.all(np.isfinite(arr_f)):
        raise ValueError(
            f"V_init must be a finite 1-D array of shape {(n_states,)}, got {arr_f.shape}."
        )
    return arr_f


def _validate_max_eval_iterations(max_eval_iterations: Any) -> int:
    """Validate positive integer cap for inner policy evaluation sweeps."""
    if not _is_int_scalar(max_eval_iterations) or int(max_eval_iterations) <= 0:
        raise ValueError(
            f"max_eval_iterations must be a positive integer, got {max_eval_iterations!r}."
        )
    return int(max_eval_iterations)


def _default_initial_policy(
    valid_actions: np.ndarray,
    active_states: np.ndarray,
    fallback_action: int,
) -> np.ndarray:
    """Build an initial policy picking valid observed actions for active states."""
    n_states = valid_actions.shape[0]
    policy = np.full(n_states, fallback_action, dtype=np.int64)
    act_idx = np.flatnonzero(active_states)
    if act_idx.size > 0:
        fallback_valid = valid_actions[act_idx, fallback_action]
        first_valid = np.argmax(valid_actions[act_idx], axis=1)
        policy[act_idx] = np.where(fallback_valid, fallback_action, first_valid)
    return policy


def _evaluate_policy_arrays(
    R: np.ndarray,
    P_continue: np.ndarray,
    active_states: np.ndarray,
    policy: np.ndarray,
    gamma_f: float,
    theta_f: float,
    max_iter: int,
    V_start: np.ndarray,
) -> tuple[np.ndarray, int, bool, list[float]]:
    """Run synchronous iterative policy evaluation on pre-extracted MDP arrays."""
    n_states = R.shape[0]
    state_idx = np.arange(n_states)

    R_pi = np.where(active_states, R[state_idx, policy], 0.0)
    Pc_pi = np.where(
        active_states[:, np.newaxis],
        P_continue[state_idx, policy, :],
        0.0,
    )

    V = V_start.copy()
    deltas: list[float] = []
    converged = False

    for _ in range(max_iter):
        V_new = R_pi + gamma_f * (Pc_pi @ V)
        delta = float(np.max(np.abs(V_new - V)))
        deltas.append(delta)
        V = V_new
        if delta < theta_f:
            converged = True
            break

    return V, len(deltas), converged, deltas


def _improve_policy_arrays(
    R: np.ndarray,
    P_continue: np.ndarray,
    valid_actions: np.ndarray,
    active_states: np.ndarray,
    V: np.ndarray,
    current_policy: np.ndarray | None,
    gamma_f: float,
    fallback_action: int,
    tie_cap: float | None = None,
) -> tuple[np.ndarray, bool, int, float]:
    """Perform greedy policy improvement with stable tie-breaking over valid actions."""
    n_states = R.shape[0]
    Q = R + gamma_f * (P_continue @ V)
    Q_masked = np.where(valid_actions, Q, -np.inf)

    new_policy = np.full(n_states, fallback_action, dtype=np.int64)
    act_idx = np.flatnonzero(active_states)

    if act_idx.size > 0:
        Q_active = Q_masked[act_idx]
        best_a = np.argmax(Q_active, axis=1)
        best_q = Q_active[np.arange(act_idx.size), best_a]
        bellman_residual = float(np.max(np.abs(V[act_idx] - best_q)))
        if current_policy is not None:
            old_a = current_policy[act_idx]
            old_valid = valid_actions[act_idx, old_a]
            old_q = Q_active[np.arange(act_idx.size), old_a]
            # Preserve the incumbent action on exact ties or ULP-level float jitter
            # so Policy Improvement never cycles on symmetric/equivalent actions.
            tie_tol = 1e-12 * np.maximum(1.0, np.abs(best_q))
            if tie_cap is not None:
                tie_tol = np.minimum(tie_tol, tie_cap)
            keep_old = old_valid & (best_q <= old_q + tie_tol)
            new_policy[act_idx] = np.where(keep_old, old_a, best_a)
        else:
            new_policy[act_idx] = best_a
    else:
        bellman_residual = 0.0

    if current_policy is not None:
        num_changes = int(np.sum(new_policy != current_policy))
        policy_stable = num_changes == 0
    else:
        num_changes = int(act_idx.size)
        policy_stable = False

    return new_policy, policy_stable, num_changes, bellman_residual


def policy_evaluation(
    mdp: Mapping[str, Any],
    policy: np.ndarray | list[int],
    gamma: float = 0.99,
    theta: float = 1e-6,
    max_iterations: int = 10_000,
    V_init: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate a deterministic policy on an Estimated MDP via Bellman expectation.

    Args:
        mdp: Estimated MDP mapping ('P', 'R', optional 'P_continue', 'terminal_mask', 'visits').
        policy: Deterministic action array of shape (n_states,).
        gamma: Discount factor in [0.0, 1.0).
        theta: Positive convergence threshold on max-norm delta.
        max_iterations: Maximum number of Bellman expectation sweeps.
        V_init: Optional initial value vector of shape (n_states,).

    Returns:
        Dict with 'V', 'num_iterations', 'converged', 'final_delta', 'deltas',
        'execution_time', 'gamma', 'theta', 'max_iterations', and 'seen_states_mask'.
    """
    _, R, P_continue, terminal_mask, valid_actions = _extract_mdp_arrays(mdp)
    n_states, n_actions = R.shape
    _validate_hyperparameters(
        gamma=gamma,
        theta=theta,
        max_iterations=max_iterations,
        default_action=0,
        n_actions=n_actions,
    )
    policy_arr = _validate_policy_array(policy, n_states=n_states, n_actions=n_actions)
    V_start = _validate_v_init(V_init, n_states=n_states)

    gamma_f = float(gamma)
    theta_f = float(theta)
    max_iter = int(max_iterations)
    active_states = valid_actions.any(axis=1) & ~terminal_mask

    start_time = time.perf_counter()
    V, num_iterations, converged, deltas = _evaluate_policy_arrays(
        R=R,
        P_continue=P_continue,
        active_states=active_states,
        policy=policy_arr,
        gamma_f=gamma_f,
        theta_f=theta_f,
        max_iter=max_iter,
        V_start=V_start,
    )
    execution_time = time.perf_counter() - start_time

    return {
        "V": V,
        "num_iterations": num_iterations,
        "converged": converged,
        "final_delta": deltas[-1] if deltas else 0.0,
        "deltas": deltas,
        "execution_time": execution_time,
        "gamma": gamma_f,
        "theta": theta_f,
        "max_iterations": max_iter,
        "seen_states_mask": active_states,
    }


def policy_improvement(
    mdp: Mapping[str, Any],
    V: np.ndarray,
    current_policy: np.ndarray | list[int] | None = None,
    gamma: float = 0.99,
    default_action: int = 0,
    tie_tol: float | None = None,
) -> tuple[np.ndarray, bool]:
    """Improve a deterministic policy greedily with respect to value function V.

    Args:
        mdp: Estimated MDP mapping ('P', 'R', optional 'P_continue', 'terminal_mask', 'visits').
        V: State value array of shape (n_states,).
        current_policy: Optional incumbent policy of shape (n_states,) used to check
            stability and break exact/numerical ties conservatively.
        gamma: Discount factor in [0.0, 1.0).
        default_action: Fallback action for terminal or unseen states.
        tie_tol: Optional non-negative tie-breaking ceiling.

    Returns:
        Tuple ``(new_policy, policy_stable)`` where ``new_policy`` has shape
        ``(n_states,)`` and dtype ``int64``.
    """
    _, R, P_continue, terminal_mask, valid_actions = _extract_mdp_arrays(mdp)
    n_states, n_actions = R.shape
    _validate_hyperparameters(
        gamma=gamma,
        theta=1e-6,
        max_iterations=1,
        default_action=default_action,
        n_actions=n_actions,
    )
    V_arr = _validate_v_init(V, n_states=n_states)

    cur_pol_arr: np.ndarray | None = None
    if current_policy is not None:
        cur_pol_arr = _validate_policy_array(
            current_policy, n_states=n_states, n_actions=n_actions
        )

    if tie_tol is not None:
        if (
            not _is_real_scalar(tie_tol)
            or not np.isfinite(tie_tol)
            or float(tie_tol) < 0.0
        ):
            raise ValueError(
                f"tie_tol must be a non-negative finite number, got {tie_tol!r}."
            )
        tie_cap: float | None = float(tie_tol)
    else:
        tie_cap = None

    active_states = valid_actions.any(axis=1) & ~terminal_mask
    new_policy, policy_stable, _, _ = _improve_policy_arrays(
        R=R,
        P_continue=P_continue,
        valid_actions=valid_actions,
        active_states=active_states,
        V=V_arr,
        current_policy=cur_pol_arr,
        gamma_f=float(gamma),
        fallback_action=int(default_action),
        tie_cap=tie_cap,
    )
    return new_policy, policy_stable


def policy_iteration(
    mdp: Mapping[str, Any],
    gamma: float = 0.99,
    theta: float = 1e-6,
    max_iterations: int = 1_000,
    max_eval_iterations: int = 10_000,
    default_action: int = 0,
    initial_policy: np.ndarray | list[int] | None = None,
) -> dict[str, Any]:
    """Run Howard-style Policy Iteration on an Estimated MDP.

    Alternates synchronous iterative Policy Evaluation (warm-started from the
    previous value table) and greedy Policy Improvement over observed actions
    until the policy stabilizes under a converged evaluation.

    Args:
        mdp: Estimated MDP mapping ('P', 'R', optional 'P_continue', 'terminal_mask', 'visits').
        gamma: Discount factor in [0.0, 1.0).
        theta: Positive convergence threshold for Policy Evaluation sweeps.
        max_iterations: Maximum number of outer policy iteration steps.
        max_eval_iterations: Maximum sweeps per inner Policy Evaluation call.
        default_action: Fallback action for terminal or unseen states.
        initial_policy: Optional initial policy array of shape (n_states,).

    Returns:
        Dict compatible with M05.1/M06 ('V', 'policy', 'num_iterations',
        'converged', 'final_delta', 'deltas', 'execution_time', 'gamma',
        'theta', 'max_iterations', 'default_action', 'seen_states_mask') plus
        Policy Iteration diagnostics ('bellman_residual', 'outer_value_deltas',
        'max_eval_iterations', 'eval_iterations', 'total_eval_iterations',
        'eval_final_deltas', 'policy_changes').

        Here ``deltas`` records the Bellman optimality residual
        ``||V_k - T* V_k||_inf`` over active states at the end of each outer
        iteration (so ``final_delta == deltas[-1] == bellman_residual < theta``
        on convergence), while ``outer_value_deltas`` records
        ``||V_k - V_{k-1}||_inf``.
    """
    _, R, P_continue, terminal_mask, valid_actions = _extract_mdp_arrays(mdp)
    n_states, n_actions = R.shape
    _validate_hyperparameters(
        gamma=gamma,
        theta=theta,
        max_iterations=max_iterations,
        default_action=default_action,
        n_actions=n_actions,
    )
    max_eval_iter = _validate_max_eval_iterations(max_eval_iterations)

    gamma_f = float(gamma)
    theta_f = float(theta)
    max_iter = int(max_iterations)
    fallback_action = int(default_action)
    active_states = valid_actions.any(axis=1) & ~terminal_mask

    if initial_policy is not None:
        policy = _validate_policy_array(
            initial_policy, n_states=n_states, n_actions=n_actions
        )
        policy[~active_states] = fallback_action
    else:
        policy = _default_initial_policy(valid_actions, active_states, fallback_action)

    start_time = time.perf_counter()

    V = np.zeros(n_states, dtype=np.float64)
    deltas: list[float] = []
    outer_value_deltas: list[float] = []
    eval_iterations: list[int] = []
    eval_final_deltas: list[float] = []
    policy_changes: list[int] = []
    converged = False
    bellman_residual = 0.0
    # Bound tie tolerance strictly inside the remaining contraction slack
    # (1 - gamma) * theta so convergence guarantees bellman_residual < theta.
    tie_cap = 0.25 * (1.0 - gamma_f) * theta_f

    for _ in range(max_iter):
        V_new, n_eval, eval_conv, eval_deltas = _evaluate_policy_arrays(
            R=R,
            P_continue=P_continue,
            active_states=active_states,
            policy=policy,
            gamma_f=gamma_f,
            theta_f=theta_f,
            max_iter=max_eval_iter,
            V_start=V,
        )
        outer_delta = float(np.max(np.abs(V_new - V)))
        V = V_new

        new_policy, policy_stable, n_changed, bellman_residual = _improve_policy_arrays(
            R=R,
            P_continue=P_continue,
            valid_actions=valid_actions,
            active_states=active_states,
            V=V,
            current_policy=policy,
            gamma_f=gamma_f,
            fallback_action=fallback_action,
            tie_cap=tie_cap,
        )

        deltas.append(bellman_residual)
        outer_value_deltas.append(outer_delta)
        eval_iterations.append(n_eval)
        eval_final_deltas.append(eval_deltas[-1] if eval_deltas else 0.0)
        policy_changes.append(n_changed)
        policy = new_policy

        if policy_stable and eval_conv:
            converged = True
            break

    execution_time = time.perf_counter() - start_time

    return {
        "V": V,
        "policy": policy,
        "num_iterations": len(deltas),
        "converged": converged,
        "final_delta": deltas[-1] if deltas else 0.0,
        "bellman_residual": bellman_residual,
        "deltas": deltas,
        "outer_value_deltas": outer_value_deltas,
        "execution_time": execution_time,
        "gamma": gamma_f,
        "theta": theta_f,
        "max_iterations": max_iter,
        "max_eval_iterations": max_eval_iter,
        "default_action": fallback_action,
        "seen_states_mask": active_states,
        "eval_iterations": eval_iterations,
        "total_eval_iterations": int(sum(eval_iterations)),
        "eval_final_deltas": eval_final_deltas,
        "policy_changes": policy_changes,
    }


__all__ = [
    "compute_q_values",
    "policy_evaluation",
    "policy_improvement",
    "policy_iteration",
]
