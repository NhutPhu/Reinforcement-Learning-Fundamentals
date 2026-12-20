"""Module M06: evaluate and compare policies on the real Gymnasium envs."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

import gymnasium as gym
import numpy as np

PolicyFn = Callable[[np.ndarray], int]


def _check_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def _check_seed(seed: Any) -> int | None:
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError(f"seed must be a non-negative integer or None, got {seed!r}.")
    return int(seed)


def make_discrete_policy(policy: Any, discretizer: Any) -> PolicyFn:
    """Wrap a discrete policy array so it can act on continuous states.

    ``policy[state_id]`` gives the action for a discretized state;
    ``discretizer`` must provide ``discretize(state) -> int`` (M03).
    """
    policy_arr = np.asarray(policy)
    if policy_arr.ndim != 1 or policy_arr.size == 0:
        raise ValueError("policy must be a non-empty 1-D array indexed by discrete state id.")
    if not callable(getattr(discretizer, "discretize", None)):
        raise TypeError("discretizer must provide a callable discretize(state) method (see M03).")

    def policy_fn(state: np.ndarray) -> int:
        return int(policy_arr[discretizer.discretize(state)])

    return policy_fn


def _is_success(env_id: str | None, *, terminated: bool, length: int, max_steps: int | None) -> bool:
    """Success rule per env: MountainCar reaches the goal (terminated);
    CartPole survives until the time limit instead of falling."""
    if env_id == "CartPole-v1":
        limit = max_steps if max_steps else 500
        return length >= limit
    return bool(terminated)


def evaluate_policy(
    env: gym.Env,
    policy: Any,
    *,
    discretizer: Any = None,
    n_episodes: int = 100,
    seed: int | None = None,
) -> dict[str, Any]:
    """Evaluate a policy on a Gymnasium env over ``n_episodes`` episodes.

    ``policy`` is either a callable ``state -> action`` or a 1-D discrete
    policy array (then ``discretizer`` from M03 is required). With ``seed``,
    episode ``i`` starts from ``env.reset(seed=seed + i)`` so different
    policies see the same initial states; a stochastic policy keeps its own
    RNG (seed ``env.action_space`` separately if needed).

    Returns a dict with per-episode rewards/lengths/successes and summary
    statistics (mean/std/min/max reward and length, success rate,
    execution time in seconds).
    """
    n_episodes = _check_positive_int(n_episodes, "n_episodes")
    seed = _check_seed(seed)

    if callable(policy):
        policy_fn: PolicyFn = policy
    else:
        if discretizer is None:
            raise ValueError("evaluating a policy array requires a discretizer (M03).")
        policy_fn = make_discrete_policy(policy, discretizer)

    spec = getattr(env, "spec", None)
    env_id = spec.id if spec is not None else None
    max_steps = spec.max_episode_steps if spec is not None else None

    episode_rewards: list[float] = []
    episode_lengths: list[int] = []
    successes: list[bool] = []

    start = time.perf_counter()
    for episode in range(n_episodes):
        if seed is not None:
            state, _ = env.reset(seed=seed + episode)
        else:
            state, _ = env.reset()

        total_reward = 0.0
        steps = 0
        terminated = False
        truncated = False
        while not (terminated or truncated):
            state, reward, terminated, truncated, _ = env.step(int(policy_fn(state)))
            total_reward += float(reward)
            steps += 1

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        successes.append(
            _is_success(env_id, terminated=bool(terminated), length=steps, max_steps=max_steps)
        )
    execution_time = time.perf_counter() - start

    rewards_arr = np.asarray(episode_rewards, dtype=np.float64)
    lengths_arr = np.asarray(episode_lengths, dtype=np.float64)
    return {
        "episode_rewards": episode_rewards,
        "episode_lengths": episode_lengths,
        "successes": successes,
        "mean_reward": float(rewards_arr.mean()),
        "std_reward": float(rewards_arr.std()),
        "min_reward": float(rewards_arr.min()),
        "max_reward": float(rewards_arr.max()),
        "mean_length": float(lengths_arr.mean()),
        "std_length": float(lengths_arr.std()),
        "success_rate": float(np.mean(successes)),
        "n_episodes": n_episodes,
        "execution_time": execution_time,
    }


def compare_agents(results: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Summarize evaluation results (from :func:`evaluate_policy`) as table rows."""
    rows: list[dict[str, Any]] = []
    for name, result in results.items():
        rows.append(
            {
                "agent": name,
                "mean_reward": result.get("mean_reward"),
                "std_reward": result.get("std_reward"),
                "min_reward": result.get("min_reward"),
                "max_reward": result.get("max_reward"),
                "mean_length": result.get("mean_length"),
                "success_rate": result.get("success_rate"),
                "execution_time": result.get("execution_time"),
            }
        )
    return rows


def compare_algorithms(
    dp_results: Mapping[str, Mapping[str, Any]],
    eval_results: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Summarize DP solver results (Value/Policy Iteration) as table rows.

    Each DP result is expected to carry ``converged``, ``num_iterations``,
    ``final_delta`` and ``execution_time`` (as returned by M05.1); missing
    keys become ``None``. When ``eval_results`` is given, the row whose key
    matches an algorithm name also gets its ``mean_reward``/``success_rate``.
    """
    rows: list[dict[str, Any]] = []
    for name, result in dp_results.items():
        row: dict[str, Any] = {
            "algorithm": name,
            "converged": result.get("converged"),
            "num_iterations": result.get("num_iterations"),
            "final_delta": result.get("final_delta"),
            "execution_time": result.get("execution_time"),
            "mean_reward": None,
            "success_rate": None,
        }
        if eval_results is not None and name in eval_results:
            row["mean_reward"] = eval_results[name].get("mean_reward")
            row["success_rate"] = eval_results[name].get("success_rate")
        rows.append(row)
    return rows
