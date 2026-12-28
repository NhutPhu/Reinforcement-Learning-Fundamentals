"""Module M04: Ước lượng mô hình MDP bảng (dạng đặc) từ dữ liệu Transition rời rạc."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.agent.random_agent import Transition


@dataclass
class EstimatedMDP:
    """Mô hình MDP ước lượng dạng đặc (đầu ra chuẩn cho M05)."""

    P: np.ndarray              # (S, A, S) xác suất chuyển trạng thái
    R: np.ndarray              # (S, A)    phần thưởng trung bình
    P_continue: np.ndarray     # (S, A, S) xác suất chuyển có tiếp tục (terminated=False)
    terminal_mask: np.ndarray  # (S,)      bin chỉ gặp khi terminated
    visits: np.ndarray         # (S, A)    số lần quan sát cặp (s, a)

    @property
    def n_states(self) -> int:
        return self.R.shape[0]

    @property
    def n_actions(self) -> int:
        return self.R.shape[1]

    @property
    def valid_actions(self) -> np.ndarray:
        return self.visits > 0

    @property
    def active_states(self) -> np.ndarray:
        return self.valid_actions.any(axis=1) & ~self.terminal_mask

    @property
    def p_mem_mb(self) -> float:
        """Dung lượng RAM của mảng P dạng float64 (MB)."""
        return self.P.nbytes / 1e6

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            P=self.P,
            R=self.R,
            P_continue=self.P_continue,
            terminal_mask=self.terminal_mask,
            visits=self.visits,
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> EstimatedMDP:
        with np.load(path) as data:
            return cls(
                P=data["P"].copy(),
                R=data["R"].copy(),
                P_continue=data["P_continue"].copy(),
                terminal_mask=data["terminal_mask"].copy(),
                visits=data["visits"].copy(),
            )


class MDPModel:
    """Ước lượng P, R, P_continue bằng Maximum Likelihood Estimation (MLE).

    Công thức MLE với mỗi cặp (s, a) có N(s, a) > 0:
      - P(s' | s, a)          = N(s, a, s') / N(s, a)
      - P_continue(s' | s, a) = N_cont(s, a, s') / N(s, a)   (chỉ đếm bước terminated=False)
      - R(s, a)               = (1 / N(s, a)) * sum(r | s, a)

    Input : n_states (từ M03), n_actions (từ M01); transitions (list[Transition] rời rạc từ M03)
    Output: EstimatedMDP (dạng đặc, đưa thẳng sang M05)
    """

    def __init__(self, n_states: int, n_actions: int) -> None:
        self.n_states = n_states
        self.n_actions = n_actions

    def fit(self, transitions: list[Transition]) -> EstimatedMDP:
        S, A = self.n_states, self.n_actions
        if not transitions:
            return EstimatedMDP(
                P=np.zeros((S, A, S), dtype=np.float64),
                R=np.zeros((S, A), dtype=np.float64),
                P_continue=np.zeros((S, A, S), dtype=np.float64),
                terminal_mask=np.zeros(S, dtype=bool),
                visits=np.zeros((S, A), dtype=np.int64),
            )

        n = len(transitions)
        s_arr = np.fromiter((t.state for t in transitions), dtype=np.int64, count=n)
        a_arr = np.fromiter((t.action for t in transitions), dtype=np.int64, count=n)
        ns_arr = np.fromiter((t.next_state for t in transitions), dtype=np.int64, count=n)
        r_arr = np.fromiter((t.reward for t in transitions), dtype=np.float64, count=n)
        term_arr = np.fromiter((t.terminated for t in transitions), dtype=bool, count=n)

        sa_flat = s_arr * A + a_arr
        visits = np.bincount(sa_flat, minlength=S * A).reshape(S, A).astype(np.int64)
        reward_sums = np.bincount(sa_flat, weights=r_arr, minlength=S * A).reshape(S, A)
        R = np.divide(reward_sums, visits, out=np.zeros((S, A), dtype=np.float64), where=visits > 0)

        saw_live = np.zeros(S, dtype=bool)
        saw_terminal = np.zeros(S, dtype=bool)
        saw_live[s_arr] = True
        saw_live[ns_arr[~term_arr]] = True
        saw_terminal[ns_arr[term_arr]] = True
        terminal_mask = saw_terminal & ~saw_live

        keys = sa_flat * S + ns_arr
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        edge_counts = np.bincount(inv).astype(np.float64)
        cont_counts = np.bincount(inv, weights=(~term_arr).astype(np.float64))

        edge_ns = uniq_keys % S
        rem = uniq_keys // S
        edge_a = rem % A
        edge_s = rem // A

        denom = visits[edge_s, edge_a].astype(np.float64)
        P = np.zeros((S, A, S), dtype=np.float64)
        P_continue = np.zeros((S, A, S), dtype=np.float64)
        P[edge_s, edge_a, edge_ns] = edge_counts / denom
        P_continue[edge_s, edge_a, edge_ns] = cont_counts / denom

        return EstimatedMDP(
            P=P,
            R=R,
            P_continue=P_continue,
            terminal_mask=terminal_mask,
            visits=visits,
        )
