"""Module M05.1: Value Iteration trên mô hình MDP ước lượng."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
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

    def save(self, path: str | Path) -> Path:
        """Lưu V*, policy* và thống kê hội tụ ra file .npz."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            V=self.V,
            policy=self.policy,
            num_iterations=np.array(self.num_iterations, dtype=np.int64),
            converged=np.array(self.converged, dtype=bool),
            deltas=np.asarray(self.deltas, dtype=np.float64),
            execution_time=np.array(self.execution_time, dtype=np.float64),
            total_eval_sweeps=np.array(self.total_eval_sweeps, dtype=np.int64),
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> DPResult:
        """Nạp lại DPResult đã lưu từ file .npz."""
        with np.load(path) as data:
            return cls(
                V=data["V"].copy(),
                policy=data["policy"].copy(),
                num_iterations=int(data["num_iterations"]),
                converged=bool(data["converged"]),
                deltas=data["deltas"].tolist(),
                execution_time=float(data["execution_time"]),
                total_eval_sweeps=int(data["total_eval_sweeps"]),
            )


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
        R, P_continue = self.mdp.R, self.mdp.P_continue
        valid, active = self.mdp.valid_actions, self.mdp.active_states
        has_active = bool(active.any())

        V = np.zeros(self.mdp.n_states, dtype=np.float64)
        deltas: list[float] = []
        converged = False

        for _ in range(self.max_iterations):
            Q = R + self.gamma * (P_continue @ V)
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

        Q_final = np.where(valid, R + self.gamma * (P_continue @ V), -np.inf)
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
