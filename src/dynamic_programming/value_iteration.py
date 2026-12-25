"""Module M05.1: Value Iteration trên mô hình MDP ước lượng."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from src.mdp.mdp_model import EstimatedMDP


@dataclass
class DPResult:
    """Kết quả chung của các thuật toán Dynamic Programming (đầu ra chuẩn cho M06)."""

    V: np.ndarray
    policy: np.ndarray
    num_iterations: int
    converged: bool
    deltas: list[float]
    execution_time: float
    total_eval_sweeps: int = 0


class ValueIteration:
    """Thuật toán Value Iteration (cập nhật Bellman Optimality đồng bộ).

    Input : mdp (EstimatedMDP từ M04), gamma, theta
    Output: DPResult (V*, policy*, lịch sử hội tụ cho M06)
    """

    def __init__(
        self,
        mdp: EstimatedMDP,
        gamma: float = 0.99,
        theta: float = 1e-6,
        max_iterations: int = 10_000,
        default_action: int = 0,
    ) -> None:
        self.mdp = mdp
        self.gamma = gamma
        self.theta = theta
        self.max_iterations = max_iterations
        self.default_action = default_action

    def solve(self) -> DPResult:
        t0 = time.perf_counter()
        R, Pc = self.mdp.R, self.mdp.P_continue
        valid, active = self.mdp.valid_actions, self.mdp.active_states
        has_active = bool(active.any())

        V = np.zeros(self.mdp.n_states, dtype=np.float64)
        deltas: list[float] = []
        converged = False

        for _ in range(self.max_iterations):
            Q = R + self.gamma * (Pc @ V)
            Q_masked = np.where(valid, Q, -np.inf)

            V_new = np.zeros_like(V)
            if has_active:
                V_new[active] = np.max(Q_masked[active], axis=1)

            delta = float(np.max(np.abs(V_new - V)))
            deltas.append(delta)
            V = V_new
            if delta < self.theta:
                converged = True
                break

        Q_final = np.where(valid, R + self.gamma * (Pc @ V), -np.inf)
        policy = np.full(self.mdp.n_states, self.default_action, dtype=np.int64)
        if has_active:
            policy[active] = np.argmax(Q_final[active], axis=1)

        return DPResult(
            V=V,
            policy=policy,
            num_iterations=len(deltas),
            converged=converged,
            deltas=deltas,
            execution_time=time.perf_counter() - t0,
            total_eval_sweeps=len(deltas),
        )
