"""Module M04: Ước lượng mô hình MDP bảng từ dữ liệu Transition rời rạc."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.agent.random_agent import Transition


@dataclass
class EstimatedMDP:
    """Mô hình MDP ước lượng (đầu ra chuẩn cho M05)."""

    P: np.ndarray              # (S, A, S) xác suất chuyển trạng thái
    R: np.ndarray              # (S, A)    phần thưởng trung bình
    P_continue: np.ndarray     # (S, A, S) xác suất chuyển không terminated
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


class MDPModel:
    """Ước lượng P, R, P_continue bằng Maximum Likelihood Estimation (MLE).

    Công thức MLE với mỗi cặp (s, a) có N(s, a) > 0:
      - P(s' | s, a)          = N(s, a, s') / N(s, a)
      - P_continue(s' | s, a) = N_cont(s, a, s') / N(s, a)   (chỉ đếm bước terminated=False)
      - R(s, a)               = (1 / N(s, a)) * sum(r | s, a)

    Input : n_states (từ M03), n_actions (từ M01); transitions (list[Transition] rời rạc từ M03)
    Output: EstimatedMDP (đưa thẳng sang M05)
    """

    def __init__(self, n_states: int, n_actions: int) -> None:
        self.n_states = n_states
        self.n_actions = n_actions

    def fit(self, transitions: list[Transition]) -> EstimatedMDP:
        S, A = self.n_states, self.n_actions
        visits = np.zeros((S, A), dtype=np.int64)
        edges = np.zeros((S, A, S), dtype=np.float64)
        continued = np.zeros((S, A, S), dtype=np.float64)
        reward_sums = np.zeros((S, A), dtype=np.float64)
        saw_terminal = np.zeros(S, dtype=bool)
        saw_live = np.zeros(S, dtype=bool)

        for t in transitions:
            s, a, ns = t.state, t.action, t.next_state
            visits[s, a] += 1
            edges[s, a, ns] += 1.0
            reward_sums[s, a] += t.reward
            saw_live[s] = True
            if t.terminated:
                saw_terminal[ns] = True
            else:
                continued[s, a, ns] += 1.0
                saw_live[ns] = True

        mask = visits > 0
        P = np.divide(edges, visits[:, :, None], out=np.zeros_like(edges), where=mask[:, :, None])
        P_continue = np.divide(
            continued, visits[:, :, None], out=np.zeros_like(continued), where=mask[:, :, None]
        )
        R = np.divide(reward_sums, visits, out=np.zeros_like(reward_sums), where=mask)

        return EstimatedMDP(
            P=P,
            R=R,
            P_continue=P_continue,
            terminal_mask=saw_terminal & ~saw_live,
            visits=visits,
        )
