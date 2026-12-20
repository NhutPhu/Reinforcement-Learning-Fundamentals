"""Self-checks for M06 (run from repo root: python tests/test_evaluation.py)."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.discretization.state_discretizer import StateDiscretizer
from src.environment.environment import create_env
from src.evaluation.metrics import (
    compare_agents,
    compare_algorithms,
    evaluate_policy,
    make_discrete_policy,
)
from src.evaluation.visualization import (
    _sem,
    format_comparison_table,
    moving_average,
    plot_comparison,
    plot_convergence,
    plot_learning_curves,
    plot_results,
)


def test_make_discrete_policy() -> None:
    disc = StateDiscretizer.from_env_name("CartPole-v1")
    zeros = make_discrete_policy(np.zeros(disc.n_states, dtype=np.int64), disc)
    ones = make_discrete_policy(np.ones(disc.n_states, dtype=np.int64), disc)
    state = np.array([0.0, 0.0, 0.0, 0.0])
    assert zeros(state) == 0
    assert ones(state) == 1


def test_policy_array_requires_discretizer() -> None:
    env = create_env("CartPole-v1")
    try:
        evaluate_policy(env, np.zeros(400, dtype=np.int64), n_episodes=1)
    except ValueError:
        pass
    else:
        raise AssertionError("array policy without discretizer must raise ValueError")
    finally:
        env.close()


def test_evaluate_callable_policy() -> None:
    env = create_env("CartPole-v1")
    try:
        result = evaluate_policy(env, lambda s: 0, n_episodes=5, seed=42)
    finally:
        env.close()
    assert result["n_episodes"] == 5
    assert len(result["episode_rewards"]) == len(result["episode_lengths"]) == 5
    assert result["mean_reward"] == float(np.mean(result["episode_rewards"]))
    # CartPole reward is +1 per step, so reward must equal length.
    assert result["episode_rewards"] == [float(x) for x in result["episode_lengths"]]
    assert 0.0 <= result["success_rate"] <= 1.0


def test_evaluate_discrete_policy_mountaincar() -> None:
    env = create_env("MountainCar-v0")
    disc = StateDiscretizer.from_env_name("MountainCar-v0")
    policy = np.full(disc.n_states, 2, dtype=np.int64)  # always accelerate right
    try:
        result = evaluate_policy(env, policy, discretizer=disc, n_episodes=3, seed=0)
    finally:
        env.close()
    assert len(result["episode_rewards"]) == 3
    assert all(length <= 200 for length in result["episode_lengths"])


def test_evaluate_env_without_spec() -> None:
    class _NoSpecEnv:
        def reset(self, seed=None):
            return np.zeros(2), {}

        def step(self, action):
            return np.zeros(2), 1.0, True, False, {}

    result = evaluate_policy(_NoSpecEnv(), lambda s: 0, n_episodes=2)
    assert result["mean_reward"] == 1.0
    assert result["success_rate"] == 1.0


def test_sem_summary_fallback() -> None:
    # Rewards [0, 2]: population std = 1, so SEM from raw values (ddof=1) is 1,
    # and the summary-only fallback must convert population std the same way.
    assert _sem({"episode_rewards": [0.0, 2.0]}, "episode_rewards", "std_reward") == 1.0
    assert _sem(
        {"mean_reward": 1.0, "std_reward": 1.0, "n_episodes": 2},
        "episode_rewards",
        "std_reward",
    ) == 1.0
    # Missing per-episode values and episode count must not silently drop error bars.
    try:
        plot_comparison({"A": {"mean_reward": 1.0, "std_reward": 1.0}}, metric="mean_reward")
    except ValueError:
        pass
    else:
        raise AssertionError("plot_comparison without SEM data must raise ValueError")


def test_compare_and_visualization_helpers() -> None:
    env = create_env("CartPole-v1")
    try:
        result = evaluate_policy(env, lambda s: 1, n_episodes=3, seed=1)
    finally:
        env.close()

    rows = compare_agents({"ConstantRight": result})
    assert rows[0]["agent"] == "ConstantRight"
    assert rows[0]["mean_reward"] == result["mean_reward"]

    dp_row = compare_algorithms(
        {"Value Iteration": {"converged": True, "num_iterations": 10,
                             "final_delta": 1e-7, "execution_time": 0.5}},
        {"Value Iteration": result},
    )[0]
    assert dp_row["num_iterations"] == 10
    assert dp_row["mean_reward"] == result["mean_reward"]

    assert np.allclose(moving_average([1.0, 2.0, 3.0], window=2), [1.5, 1.5, 2.5])
    assert np.allclose(moving_average([1.0, 2.0, 3.0], window=1), [1.0, 2.0, 3.0])

    table = format_comparison_table(rows)
    assert "Value Iteration" in format_comparison_table([dp_row])
    assert "ConstantRight" in table and "Mean reward" in table

    assert plot_learning_curves({"A": [1.0, 2.0, 3.0]}) is not None
    assert plot_comparison({"A": result}, metric="mean_reward") is not None
    assert plot_comparison({"A": result}, metric="success_rate") is not None
    assert plot_convergence({"VI": [1.0, 0.1, 0.01]}, theta=1e-3) is not None
    assert plot_results("comparison", {"A": result}, metric="mean_reward") is not None
    try:
        plot_results("khong_co", {})
    except ValueError:
        pass
    else:
        raise AssertionError("plot_results with unknown kind must raise ValueError")


def main() -> None:
    test_make_discrete_policy()
    test_policy_array_requires_discretizer()
    test_evaluate_callable_policy()
    test_evaluate_discrete_policy_mountaincar()
    test_evaluate_env_without_spec()
    test_sem_summary_fallback()
    test_compare_and_visualization_helpers()
    print("All M06 evaluation self-checks PASSED!")


if __name__ == "__main__":
    main()
