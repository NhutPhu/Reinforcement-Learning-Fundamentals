"""Module M05.2: Policy Iteration (Policy Evaluation & Policy Improvement)."""

from __future__ import annotations

import time

import numpy as np

from src.mdp.mdp_model import EstimatedMDP
from .value_iteration import DPResult


class PolicyIteration:
    """Thuật toán Policy Iteration (đánh giá chính sách & cải thiện tham lam luân phiên).

    Input : mdp (EstimatedMDP từ M04), gamma, theta
    Output: DPResult (V*, policy*, lịch sử hội tụ cho M06)
    """

    def __init__(
        self,
        mdp: EstimatedMDP,
        gamma: float = 0.99,
        theta: float = 1e-6,
        max_iterations: int = 1_000,
        max_eval_iterations: int = 10_000,
        default_action: int = 0,
    ) -> None:
        self.mdp = mdp
        self.gamma = gamma
        self.theta = theta
        self.max_iterations = max_iterations
        self.max_eval_iterations = max_eval_iterations
        self.default_action = default_action

    def _initial_policy(self) -> np.ndarray:
        valid, active = self.mdp.valid_actions, self.mdp.active_states
        policy = np.full(self.mdp.n_states, self.default_action, dtype=np.int64)
        act_idx = np.flatnonzero(active)
        if act_idx.size > 0:
            fallback_ok = valid[act_idx, self.default_action]
            first_valid = np.argmax(valid[act_idx], axis=1)
            policy[act_idx] = np.where(fallback_ok, self.default_action, first_valid)
        return policy

    def evaluate_policy(self, policy: np.ndarray, V_init: np.ndarray) -> tuple[np.ndarray, int, bool]:
        idx = np.arange(self.mdp.n_states)
        active = self.mdp.active_states
        R_pi = np.where(active, self.mdp.R[idx, policy], 0.0)
        Pc_pi = np.where(active[:, None], self.mdp.P_continue[idx, policy, :], 0.0)

        V = V_init.copy()
        for step in range(1, self.max_eval_iterations + 1):
            V_new = R_pi + self.gamma * (Pc_pi @ V)
            delta = float(np.max(np.abs(V_new - V)))
            V = V_new
            if delta < self.theta:
                return V, step, True
        return V, self.max_eval_iterations, False

    def improve_policy(self, V: np.ndarray, policy: np.ndarray) -> tuple[np.ndarray, bool, float]:
        valid, active = self.mdp.valid_actions, self.mdp.active_states
        Q = np.where(valid, self.mdp.R + self.gamma * (self.mdp.P_continue @ V), -np.inf)

        new_policy = np.full(self.mdp.n_states, self.default_action, dtype=np.int64)
        act_idx = np.flatnonzero(active)
        residual = 0.0

        if act_idx.size > 0:
            Q_act = Q[act_idx]
            rows = np.arange(act_idx.size)
            best_a = np.argmax(Q_act, axis=1)
            best_q = Q_act[rows, best_a]
            residual = float(np.max(np.abs(V[act_idx] - best_q)))

            old_a = policy[act_idx]
            old_q = Q_act[rows, old_a]
            # Giữ nguyên hành động cũ khi hòa để tránh dao động vô hạn.
            tie_cap = 0.25 * (1.0 - self.gamma) * self.theta
            tie_tol = np.minimum(1e-12 * np.maximum(1.0, np.abs(best_q)), tie_cap)
            keep_old = valid[act_idx, old_a] & (best_q <= old_q + tie_tol)
            new_policy[act_idx] = np.where(keep_old, old_a, best_a)

        return new_policy, bool(np.array_equal(new_policy, policy)), residual

    def solve(self) -> DPResult:
        t0 = time.perf_counter()
        V = np.zeros(self.mdp.n_states, dtype=np.float64)
        policy = self._initial_policy()
        deltas: list[float] = []
        total_eval = 0
        converged = False

        for _ in range(self.max_iterations):
            V, n_eval, eval_conv = self.evaluate_policy(policy, V)
            total_eval += n_eval
            policy, stable, residual = self.improve_policy(V, policy)
            deltas.append(residual)
            if stable and eval_conv:
                converged = True
                break

        return DPResult(
            V=V,
            policy=policy,
            num_iterations=len(deltas),
            converged=converged,
            deltas=deltas,
            execution_time=time.perf_counter() - t0,
            total_eval_sweeps=total_eval,
        )
