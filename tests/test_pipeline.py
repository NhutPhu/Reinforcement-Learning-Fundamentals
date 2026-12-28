"""Kiểm thử tự động luồng M01 -> M06, hội tụ VI/PI và lưu/nạp cache .npz."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.agent.random_agent import RandomAgent, Transition
from src.config import OPTIMAL_CONFIGS
from src.discretization.state_discretizer import StateDiscretizer
from src.dynamic_programming.policy_iteration import PolicyIteration
from src.dynamic_programming.value_iteration import ValueIteration
from src.environment.environment import Environment
from src.evaluation.metrics import PolicyEvaluator
from src.mdp.mdp_model import EstimatedMDP, MDPModel


@pytest.mark.parametrize(
    ("env_name", "obs_shape", "n_actions", "max_steps", "n_states"),
    [
        ("CartPole-v1", (4,), 2, 500, 400),
        ("MountainCar-v0", (2,), 3, 200, 1008),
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
        assert len(info.reward) > 0

        if env_name == "CartPole-v1":
            assert env.is_success(terminated=False, steps=500) is True
            assert env.is_success(terminated=True, steps=500) is False
        else:
            assert env.is_success(terminated=True, steps=120) is True
            assert env.is_success(terminated=False, steps=200) is False

        agent = RandomAgent(env)
        stats = agent.evaluate(num_episodes=5, seed=42)
        assert len(stats.episode_rewards) == 5

        cont = agent.collect_transitions(num_steps=50, action_repeat=3, seed=42)
        assert len(cont) == 50

        disc = StateDiscretizer.from_env(env_name)
        assert disc.n_states == n_states
        assert disc.discretize(disc.low) == 0
        assert disc.discretize(disc.high) == n_states - 1
        assert disc.decode(0) == (0,) * obs_shape[0]
        for sample_id in (0, n_states // 2, n_states - 1):
            assert disc.discretize(disc.bin_center(sample_id)) == sample_id

        assert disc.discretize_transitions([]) == []
        discrete = disc.discretize_transitions(cont)
        assert len(discrete) == 50
        for raw, d in zip(cont, discrete):
            assert d.state == disc.discretize(raw.state)
            assert d.next_state == disc.discretize(raw.next_state)

        centers = np.vstack([disc.bin_center(i) for i in (0, 1, n_states - 1)])
        assert np.allclose(disc.quantization_error_per_dim(centers), 0.0, atol=1e-12)
        raw_states = np.asarray([t.state for t in cont], dtype=np.float64)
        qerr = disc.quantization_error_per_dim(raw_states)
        assert qerr.shape == obs_shape
        assert np.all(qerr >= 0.0)
    finally:
        env.close()


def test_m04_m05_vi_pi_equivalence_and_dp_cache(tmp_path: Path) -> None:
    """VI và PI phải hội tụ về cùng V*, và DPResult.save/load phải khớp hoàn toàn."""
    env = Environment("MountainCar-v0")
    try:
        agent = RandomAgent(env)
        disc = StateDiscretizer((-1.2, -0.07), (0.6, 0.07), (9, 7))
        cont = agent.collect_transitions(num_steps=2000, action_repeat=20, seed=42)
        disc_trans = disc.discretize_transitions(cont)
    finally:
        env.close()

    mdp = MDPModel(disc.n_states, 3).fit(disc_trans)
    assert mdp.P.shape == (disc.n_states, 3, disc.n_states)
    assert mdp.p_mem_mb > 0.0

    vi = ValueIteration(mdp, gamma=0.99, theta=1e-8).solve()
    pi = PolicyIteration(mdp, gamma=0.99, theta=1e-8).solve()
    assert vi.converged and pi.converged
    assert np.allclose(vi.V, pi.V, atol=1e-6)

    vi_file = vi.save(tmp_path / "vi_model.npz")
    loaded_vi = type(vi).load(vi_file)
    assert np.array_equal(loaded_vi.V, vi.V)
    assert np.array_equal(loaded_vi.policy, vi.policy)
    assert loaded_vi.num_iterations == vi.num_iterations
    assert loaded_vi.converged == vi.converged
    assert loaded_vi.total_eval_sweeps == vi.total_eval_sweeps


def test_m04_p_continue_truncated_and_dense_cache(tmp_path: Path) -> None:
    """truncated=True phải giữ P_continue=1.0; terminated=True phải cắt P_continue=0.0."""
    transitions = [
        Transition(state=0, action=0, reward=1.0, next_state=0, terminated=False, truncated=True),
        Transition(state=0, action=1, reward=5.0, next_state=1, terminated=False, truncated=False),
        Transition(state=1, action=0, reward=10.0, next_state=2, terminated=True, truncated=False),
        Transition(state=1, action=1, reward=2.0, next_state=1, terminated=False, truncated=False),
    ]
    mdp = MDPModel(n_states=3, n_actions=2).fit(transitions)

    assert np.isclose(mdp.P[0, 0, 0], 1.0)
    assert np.isclose(mdp.P_continue[0, 0, 0], 1.0)
    assert np.isclose(mdp.P[1, 0, 2], 1.0)
    assert np.isclose(mdp.P_continue[1, 0, 2], 0.0)
    assert bool(mdp.terminal_mask[0]) is False
    assert bool(mdp.terminal_mask[2]) is True
    assert bool(mdp.active_states[2]) is False

    dense_file = mdp.save(tmp_path / "dense_mdp.npz")
    loaded = EstimatedMDP.load(dense_file)
    assert np.array_equal(loaded.P, mdp.P)
    assert np.array_equal(loaded.P_continue, mdp.P_continue)
    assert np.array_equal(loaded.visits, mdp.visits)


@pytest.mark.parametrize("env_name", list(OPTIMAL_CONFIGS.keys()))
def test_m06_policy_evaluator_and_diagnostics(env_name: str) -> None:
    env = Environment(env_name)
    try:
        agent = RandomAgent(env)
        disc = StateDiscretizer.from_env(env_name)
        transitions = disc.discretize_transitions(agent.collect_transitions(num_steps=500, seed=42))
        mdp = MDPModel(disc.n_states, env.n_actions).fit(transitions)
        vi = ValueIteration(mdp, gamma=0.99, theta=1e-6).solve()
        pi = PolicyIteration(mdp, gamma=0.99, theta=1e-6).solve()

        evaluator = PolicyEvaluator(env, disc, num_episodes=5, seed=42)
        res, fs = evaluator.evaluate_policy_with_diagnostics(vi.policy, mdp, name="Value Iteration")
        assert len(res.episode_rewards) == 5
        assert sum(fs.reasons.values()) == 5
        assert fs.total_steps > 0
        assert 0.0 <= fs.unseen_rate <= 1.0
        assert 0.0 <= fs.ge30_rate <= 1.0

        pi_res = evaluator.evaluate_policy(pi.policy, name="Policy Iteration")
        assert len(pi_res.episode_rewards) == 5
    finally:
        env.close()
