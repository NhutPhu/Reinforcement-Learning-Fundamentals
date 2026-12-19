"""Module M05.1: Value Iteration on an Estimated MDP."""

from __future__ import annotations

from collections.abc import Mapping
import time
from typing import Any

import numpy as np

_PROB_SUM_TOL: float = 1e-6


def _is_real_scalar(value: Any) -> bool:
    """Check if value is a real scalar (excluding bool)."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _is_int_scalar(value: Any) -> bool:
    """Check if value is an integer scalar (excluding bool)."""
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _validate_hyperparameters(
    gamma: float,
    theta: float,
    max_iterations: int,
    default_action: int,
    n_actions: int,
) -> None:
    """Validate Value Iteration hyperparameters."""
    if not _is_real_scalar(gamma) or not np.isfinite(gamma) or not (0.0 <= float(gamma) < 1.0):
        raise ValueError(f"gamma must be a finite number in [0.0, 1.0), got {gamma!r}.")

    if not _is_real_scalar(theta) or not np.isfinite(theta) or float(theta) <= 0.0:
        raise ValueError(f"theta must be a positive finite number, got {theta!r}.")

    if not _is_int_scalar(max_iterations) or int(max_iterations) <= 0:
        raise ValueError(
            f"max_iterations must be a positive integer, got {max_iterations!r}."
        )

    if not _is_int_scalar(default_action) or not (0 <= int(default_action) < n_actions):
        raise ValueError(
            f"default_action must be an integer in [0, {n_actions}), got {default_action!r}."
        )


def _extract_mdp_arrays(
    mdp: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate and extract (P, R, P_continue, terminal_mask, valid_actions) from mdp."""
    if not isinstance(mdp, Mapping):
        raise TypeError("mdp must be a mapping (dict or NpzFile) containing 'P' and 'R'.")

    for required_key in ("P", "R"):
        if required_key not in mdp:
            raise KeyError(f"mdp is missing required key {required_key!r}.")

    P = np.asarray(mdp["P"], dtype=np.float64)
    R = np.asarray(mdp["R"], dtype=np.float64)

    if P.ndim != 3 or P.shape[0] == 0 or P.shape[1] == 0 or P.shape[0] != P.shape[2]:
        raise ValueError(
            f"P must have shape (n_states, n_actions, n_states) with non-zero dimensions, "
            f"got {P.shape}."
        )
    n_states, n_actions, _ = P.shape

    if R.shape != (n_states, n_actions):
        raise ValueError(
            f"R must have shape {(n_states, n_actions)} matching P, got {R.shape}."
        )

    if not (np.all(np.isfinite(P)) and np.all(np.isfinite(R))):
        raise ValueError("P and R must contain only finite values.")

    if np.any(P < 0.0) or np.any(P.sum(axis=2) > 1.0 + _PROB_SUM_TOL):
        raise ValueError(
            "P must contain non-negative probabilities with row sums <= 1."
        )

    if "terminal_mask" in mdp:
        raw_tm = np.asarray(mdp["terminal_mask"])
        if raw_tm.dtype != np.bool_:
            raise ValueError("terminal_mask must have boolean dtype.")
        if raw_tm.shape != (n_states,):
            raise ValueError(
                f"terminal_mask must have shape {(n_states,)}, got {raw_tm.shape}."
            )
        terminal_mask = raw_tm.copy()
    else:
        terminal_mask = np.zeros(n_states, dtype=bool)

    if "P_continue" in mdp:
        P_continue = np.asarray(mdp["P_continue"], dtype=np.float64)
        if P_continue.shape != P.shape:
            raise ValueError(
                f"P_continue must have shape {P.shape}, got {P_continue.shape}."
            )
        if not np.all(np.isfinite(P_continue)):
            raise ValueError("P_continue must contain only finite values.")
        if np.any(P_continue < 0.0) or np.any(
            P_continue.sum(axis=2) > 1.0 + _PROB_SUM_TOL
        ):
            raise ValueError(
                "P_continue must contain non-negative probabilities with row sums <= 1."
            )
        if np.any(P_continue > P + _PROB_SUM_TOL):
            raise ValueError("P_continue cannot exceed P.")
    else:
        P_continue = P * (~terminal_mask)[np.newaxis, np.newaxis, :]

    if "visits" in mdp:
        visits = np.asarray(mdp["visits"])
        if visits.shape != (n_states, n_actions):
            raise ValueError(
                f"visits must have shape {(n_states, n_actions)}, got {visits.shape}."
            )
        if visits.dtype == np.bool_ or not np.issubdtype(visits.dtype, np.number):
            raise ValueError("visits must be a numeric (non-boolean) array.")
        if not np.all(np.isfinite(visits)) or np.any(visits < 0):
            raise ValueError("visits must contain finite non-negative counts.")
        valid_actions = visits > 0
    else:
        valid_actions = (P.sum(axis=2) > 0.0) | (R != 0.0)

    return P, R, P_continue, terminal_mask, valid_actions


def compute_q_values(
    V: np.ndarray,
    R: np.ndarray,
    P_continue: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Compute action values Q(s, a) from V, R, P_continue, and gamma."""
    V_arr = np.asarray(V, dtype=np.float64)
    R_arr = np.asarray(R, dtype=np.float64)
    Pc_arr = np.asarray(P_continue, dtype=np.float64)

    if not _is_real_scalar(gamma) or not np.isfinite(gamma) or not (0.0 <= float(gamma) < 1.0):
        raise ValueError(f"gamma must be a finite number in [0.0, 1.0), got {gamma!r}.")
    if Pc_arr.ndim != 3 or Pc_arr.shape[0] != Pc_arr.shape[2]:
        raise ValueError(f"P_continue must have shape (S, A, S), got {Pc_arr.shape}.")
    if R_arr.shape != Pc_arr.shape[:2]:
        raise ValueError(
            f"R shape {R_arr.shape} does not match P_continue shape {Pc_arr.shape}."
        )
    if V_arr.shape != (Pc_arr.shape[0],):
        raise ValueError(
            f"V must have shape {(Pc_arr.shape[0],)}, got {V_arr.shape}."
        )
    if not (np.all(np.isfinite(V_arr)) and np.all(np.isfinite(R_arr)) and np.all(np.isfinite(Pc_arr))):
        raise ValueError("V, R, and P_continue must contain only finite values.")

    return R_arr + float(gamma) * (Pc_arr @ V_arr)


def extract_policy(
    mdp: Mapping[str, Any],
    V: np.ndarray,
    gamma: float = 0.99,
    default_action: int = 0,
) -> np.ndarray:
    """Extract a deterministic greedy policy from value function V.

    Args:
        mdp: Estimated MDP mapping ('P', 'R', optional 'P_continue', 'terminal_mask', 'visits').
        V: State value array of shape (n_states,).
        gamma: Discount factor in [0.0, 1.0).
        default_action: Fallback action for terminal or unseen states.

    Returns:
        Deterministic policy array of shape (n_states,) with dtype int64.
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

    V_arr = np.asarray(V, dtype=np.float64)
    if V_arr.shape != (n_states,) or not np.all(np.isfinite(V_arr)):
        raise ValueError(
            f"V must be a finite 1-D array of shape {(n_states,)}, got {V_arr.shape}."
        )

    active_states = valid_actions.any(axis=1) & ~terminal_mask
    Q = R + float(gamma) * (P_continue @ V_arr)
    Q_masked = np.where(valid_actions, Q, -np.inf)

    policy = np.full(n_states, int(default_action), dtype=np.int64)
    if np.any(active_states):
        policy[active_states] = np.argmax(Q_masked[active_states], axis=1)

    return policy


def value_iteration(
    mdp: Mapping[str, Any],
    gamma: float = 0.99,
    theta: float = 1e-6,
    max_iterations: int = 10_000,
    default_action: int = 0,
) -> dict[str, Any]:
    """Run synchronous Value Iteration on an Estimated MDP.

    Args:
        mdp: Estimated MDP mapping ('P', 'R', optional 'P_continue', 'terminal_mask', 'visits').
        gamma: Discount factor in [0.0, 1.0).
        theta: Positive convergence threshold on max-norm delta.
        max_iterations: Maximum number of Bellman sweeps.
        default_action: Fallback action for terminal or unseen states.

    Returns:
        Dict with 'V', 'policy', 'num_iterations', 'converged', 'final_delta',
        'deltas', 'execution_time', 'gamma', 'theta', 'max_iterations',
        'default_action', and 'seen_states_mask'.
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

    gamma_f = float(gamma)
    theta_f = float(theta)
    max_iter = int(max_iterations)
    fallback_action = int(default_action)

    start_time = time.perf_counter()

    active_states = valid_actions.any(axis=1) & ~terminal_mask

    V = np.zeros(n_states, dtype=np.float64)
    deltas: list[float] = []
    converged = False
    has_active = bool(np.any(active_states))

    for _ in range(max_iter):
        Q = R + gamma_f * (P_continue @ V)
        Q_masked = np.where(valid_actions, Q, -np.inf)

        V_new = np.zeros(n_states, dtype=np.float64)
        if has_active:
            V_new[active_states] = np.max(Q_masked[active_states], axis=1)

        delta = float(np.max(np.abs(V_new - V)))
        deltas.append(delta)
        V = V_new

        if delta < theta_f:
            converged = True
            break

    Q_final = R + gamma_f * (P_continue @ V)
    Q_final_masked = np.where(valid_actions, Q_final, -np.inf)
    policy = np.full(n_states, fallback_action, dtype=np.int64)
    if has_active:
        policy[active_states] = np.argmax(Q_final_masked[active_states], axis=1)

    execution_time = time.perf_counter() - start_time

    return {
        "V": V,
        "policy": policy,
        "num_iterations": len(deltas),
        "converged": converged,
        "final_delta": deltas[-1] if deltas else 0.0,
        "deltas": deltas,
        "execution_time": execution_time,
        "gamma": gamma_f,
        "theta": theta_f,
        "max_iterations": max_iter,
        "default_action": fallback_action,
        "seen_states_mask": active_states,
    }
