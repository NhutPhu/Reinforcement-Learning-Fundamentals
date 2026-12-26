"""Kiểm thử toàn bộ luồng class M01 → M06."""

from __future__ import annotations

import numpy as np
import pytest

from src.agent.random_agent import RandomAgent, Transition
from src.discretization.state_discretizer import StateDiscretizer
from src.dynamic_programming.policy_iteration import PolicyIteration
from src.dynamic_programming.value_iteration import ValueIteration
from src.environment.environment import Environment
from src.evaluation.metrics import PolicyEvaluator
from src.mdp.mdp_model import MDPModel


@pytest.mark.parametrize(
    ("env_name", "obs_shape", "n_actions", "max_steps", "n_states"),
    [
        ("CartPole-v1", (4,), 2, 500, 400),
        ("MountainCar-v0", (2,), 3, 200, 252),
    ],
)
def test_m01_m02_m03_flow(
    env_name: str,
    obs_shape: tuple[int, ...],
    n_actions: int,
    max_steps: int,
    n_states: int,
) -> None:
    env = Environment(env_name)
    try:
        info = env.info()
        assert info.observation_shape == obs_shape
        assert info.n_actions == n_actions
        assert info.max_steps == max_steps

        agent = RandomAgent(env)
        stats = agent.evaluate(num_episodes=5, seed=42)
        assert len(stats.episode_rewards) == 5

        cont = agent.collect_transitions(num_steps=50, action_repeat=3, seed=42)
        assert len(cont) == 50

        disc = StateDiscretizer.from_env(env_name)
        assert disc.n_states == n_states
        assert disc.discretize(disc.low) == 0
        assert disc.discretize(disc.high) == n_states - 1

        discrete = disc.discretize_transitions(cont)
        assert len(discrete) == 50
        assert all(0 <= t.state < n_states and 0 <= t.next_state < n_states for t in discrete)
    finally:
        env.close()


def test_m04_m05_p_continue_and_vi_pi_agreement() -> None:
    # Toy MDP: state 0 -> action 0 (stay, r=1) vs action 1 (go to state 1, r=5)
    # state 1 -> action 0 (terminate at state 2, r=10) vs action 1 (stay, r=2)
    transitions = [
        Transition(state=0, action=0, reward=1.0, next_state=0, terminated=False, truncated=False),
        Transition(state=0, action=1, reward=5.0, next_state=1, terminated=False, truncated=False),
        Transition(state=1, action=0, reward=10.0, next_state=2, terminated=True, truncated=False),
        Transition(state=1, action=1, reward=2.0, next_state=1, terminated=False, truncated=False),
    ]
    mdp = MDPModel(n_states=3, n_actions=2).fit(transitions)

    assert np.isclose(mdp.P[1, 0, 2], 1.0)
    assert np.isclose(mdp.P_continue[1, 0, 2], 0.0)
    assert bool(mdp.terminal_mask[2]) is True
    assert bool(mdp.active_states[2]) is False

    vi = ValueIteration(mdp, gamma=0.9, theta=1e-9).solve()
    pi = PolicyIteration(mdp, gamma=0.9, theta=1e-9).solve()

    assert vi.converged and pi.converged
    assert np.allclose(vi.V, pi.V, atol=1e-6)
    assert np.array_equal(vi.policy[mdp.active_states], pi.policy[mdp.active_states])


def test_m06_policy_evaluator() -> None:
    env = Environment("CartPole-v1")
    try:
        agent = RandomAgent(env)
        disc = StateDiscretizer.from_env("CartPole-v1")
        transitions = disc.discretize_transitions(agent.collect_transitions(num_steps=500, seed=42))
        mdp = MDPModel(disc.n_states, env.n_actions).fit(transitions)
        vi = ValueIteration(mdp, gamma=0.99, theta=1e-6).solve()
        pi = PolicyIteration(mdp, gamma=0.99, theta=1e-6).solve()

        evaluator = PolicyEvaluator(env, disc, num_episodes=5, seed=42)
        results = evaluator.compare({
            "Value Iteration": vi,
            "Policy Iteration": pi,
        })
        assert set(results.keys()) == {"Random Agent", "Value Iteration", "Policy Iteration"}
        for res in results.values():
            assert len(res.episode_rewards) == 5
            assert res.mean_reward >= 1.0

        fs = evaluator.analyze_failures(vi.policy, mdp)
        assert sum(fs.reasons.values()) == 5
        assert 0.0 <= fs.unseen_rate <= 1.0
    finally:
        env.close()
