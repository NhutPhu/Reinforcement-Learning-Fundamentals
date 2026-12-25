"""Module M03: Rời rạc hóa trạng thái liên tục thành chỉ số State ID."""

from __future__ import annotations

import numpy as np

from src.agent.random_agent import Transition


DEFAULT_CONFIGS = {
    "CartPole-v1": {
        "low": (-1.0, -2.0, -0.2095, -2.5),
        "high": (1.0, 2.0, 0.2095, 2.5),
        "bins": (1, 4, 10, 10),  # 400 states
        "action_repeat": 1,
    },
    "MountainCar-v0": {
        "low": (-1.2, -0.07),
        "high": (0.6, 0.07),
        "bins": (18, 14),  # 252 states
        "action_repeat": 15,
    },
}


class StateDiscretizer:
    """Chuyển vector trạng thái liên tục thành một State ID nguyên trong [0, n_states).

    Input : (low, high, bins) hoặc env_name; state (np.ndarray) / list[Transition] từ M02
    Output: state_id (int) / list[Transition] rời rạc cho M04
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
        self._bin_width = (self.high - self.low) / self.bins

    @classmethod
    def from_env(cls, env_name: str, bins: tuple[int, ...] | None = None) -> StateDiscretizer:
        cfg = DEFAULT_CONFIGS[env_name]
        return cls(cfg["low"], cfg["high"], bins or cfg["bins"])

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

    def discretize_transitions(self, transitions: list[Transition]) -> list[Transition]:
        return [
            Transition(
                state=self.discretize(t.state),
                action=t.action,
                reward=t.reward,
                next_state=self.discretize(t.next_state),
                terminated=t.terminated,
                truncated=t.truncated,
            )
            for t in transitions
        ]
