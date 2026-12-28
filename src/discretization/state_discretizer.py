"""Module M03: Rời rạc hóa trạng thái liên tục thành chỉ số State ID."""

from __future__ import annotations

import numpy as np

from src.agent.random_agent import Transition
from src.config import OPTIMAL_CONFIGS, GridConfig


class StateDiscretizer:
    """Chuyển vector trạng thái liên tục thành một State ID nguyên trong [0, n_states).

    Input : (low, high, bins) hoặc GridConfig; state / list[Transition] từ M02
    Output: state_id (int), list[Transition] rời rạc cho M04, và qErr từng chiều
    """

    def __init__(
        self,
        low: tuple[float, ...],
        high: tuple[float, ...],
        bins: tuple[int, ...],
    ) -> None:
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        self.bins = np.asarray(bins, dtype=np.int64)
        self._dims = tuple(int(b) for b in bins)
        self.n_states = int(np.prod(self.bins))
        self._span = self.high - self.low
        self._bin_width = self._span / self.bins
        self._strides = np.cumprod([1, *self._dims[:0:-1]], dtype=np.int64)[::-1]

    @classmethod
    def from_config(cls, grid: GridConfig) -> StateDiscretizer:
        return cls(grid.low, grid.high, grid.bins)

    @classmethod
    def from_env(cls, env_name: str) -> StateDiscretizer:
        return cls.from_config(OPTIMAL_CONFIGS[env_name].grid)

    def bin_indices(self, state: np.ndarray) -> tuple[int, ...]:
        idx = np.floor((np.asarray(state, dtype=np.float64) - self.low) / self._bin_width)
        idx = np.clip(idx, 0, self.bins - 1).astype(np.int64)
        return tuple(int(i) for i in idx)

    def discretize(self, state: np.ndarray) -> int:
        return int(np.ravel_multi_index(self.bin_indices(state), self._dims))

    def decode(self, index: int) -> tuple[int, ...]:
        return tuple(int(i) for i in np.unravel_index(index, self._dims))

    def bin_center(self, index: int) -> np.ndarray:
        return self.low + (np.asarray(self.decode(index), dtype=np.float64) + 0.5) * self._bin_width

    def discretize_batch(self, states: np.ndarray) -> np.ndarray:
        arr = np.asarray(states, dtype=np.float64)
        idx = np.clip(np.floor((arr - self.low) / self._bin_width), 0, self.bins - 1).astype(np.int64)
        return idx @ self._strides

    def quantization_error_per_dim(self, states: np.ndarray) -> np.ndarray:
        """Sai số lượng tử hóa trung bình theo từng chiều (% độ rộng [low, high])."""
        arr = np.asarray(states, dtype=np.float64)
        idx = np.clip(np.floor((arr - self.low) / self._bin_width), 0, self.bins - 1)
        centers = self.low + (idx + 0.5) * self._bin_width
        return np.mean(np.abs(arr - centers) / self._span, axis=0) * 100.0

    def discretize_transitions(self, transitions: list[Transition]) -> list[Transition]:
        if not transitions:
            return []
        states = np.asarray([t.state for t in transitions], dtype=np.float64)
        next_states = np.asarray([t.next_state for t in transitions], dtype=np.float64)
        s_ids = self.discretize_batch(states).tolist()
        ns_ids = self.discretize_batch(next_states).tolist()
        return [
            Transition(
                state=sid,
                action=t.action,
                reward=t.reward,
                next_state=nsid,
                terminated=t.terminated,
                truncated=t.truncated,
            )
            for t, sid, nsid in zip(transitions, s_ids, ns_ids)
        ]
