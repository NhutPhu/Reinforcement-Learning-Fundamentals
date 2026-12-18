"""Module M03: discretize continuous states into integer state indices."""

from __future__ import annotations

from typing import Any

import numpy as np

# Cấu hình mặc định cho từng môi trường.
# low/high: khoảng giá trị dùng để chia bins (giá trị ngoài khoảng bị clip).
# bins: số bins cho từng chiều của state.
DEFAULT_CONFIGS: dict[str, dict[str, Any]] = {
    "CartPole-v1": {
        # (vị trí xe, vận tốc xe, góc thanh, vận tốc góc)
        "low": (-2.4, -3.0, -0.2095, -3.5),
        "high": (2.4, 3.0, 0.2095, 3.5),
        "bins": (6, 6, 12, 12),  # 5184 states
    },
    "MountainCar-v0": {
        # (vị trí xe, vận tốc xe)
        "low": (-1.2, -0.07),
        "high": (0.6, 0.07),
        "bins": (18, 14),  # 252 states
    },
}


class StateDiscretizer:
    """Map a continuous state vector to a single integer index.

    Mỗi chiều được chia thành các bins có độ rộng bằng nhau trong
    [low, high]; giá trị ngoài khoảng được clip vào bin đầu hoặc bin cuối.
    Các chỉ số bin của từng chiều được gộp thành một index duy nhất trong
    [0, n_states) bằng ``np.ravel_multi_index`` (thứ tự C).
    """

    def __init__(
        self,
        low: tuple[float, ...],
        high: tuple[float, ...],
        bins: tuple[int, ...],
    ) -> None:
        low_arr = np.asarray(low, dtype=np.float64)
        high_arr = np.asarray(high, dtype=np.float64)
        bins_arr = np.asarray(bins, dtype=np.int64)

        if not (low_arr.shape == high_arr.shape == bins_arr.shape):
            raise ValueError("low, high and bins must have the same length.")
        if low_arr.ndim != 1 or low_arr.size == 0:
            raise ValueError("low, high and bins must be non-empty 1-D sequences.")
        if np.any(high_arr <= low_arr):
            raise ValueError("Each high value must be greater than its low value.")
        if np.any(bins_arr < 1):
            raise ValueError("Each dimension needs at least 1 bin.")

        self.low = low_arr
        self.high = high_arr
        self.bins = bins_arr
        self.n_dims = int(low_arr.size)
        self.n_states = int(np.prod(bins_arr))
        self._bin_width = (high_arr - low_arr) / bins_arr

    @classmethod
    def from_env_name(
        cls,
        env_name: str,
        bins: tuple[int, ...] | None = None,
    ) -> "StateDiscretizer":
        """Create a discretizer from DEFAULT_CONFIGS (bins có thể ghi đè)."""
        if env_name not in DEFAULT_CONFIGS:
            raise ValueError(
                f"Unsupported environment '{env_name}'. "
                f"Valid names are: {', '.join(DEFAULT_CONFIGS)}."
            )
        cfg = DEFAULT_CONFIGS[env_name]
        return cls(cfg["low"], cfg["high"], bins if bins is not None else cfg["bins"])

    def bin_indices(self, state: np.ndarray) -> tuple[int, ...]:
        """Return the bin index of each dimension for one continuous state."""
        state_arr = np.asarray(state, dtype=np.float64)
        if state_arr.shape != (self.n_dims,):
            raise ValueError(
                f"Expected state of shape ({self.n_dims},), got {state_arr.shape}."
            )
        idx = np.floor((state_arr - self.low) / self._bin_width).astype(np.int64)
        idx = np.clip(idx, 0, self.bins - 1)
        return tuple(int(i) for i in idx)

    def discretize(self, state: np.ndarray) -> int:
        """Map a continuous state to a single integer index in [0, n_states)."""
        return int(np.ravel_multi_index(self.bin_indices(state), tuple(self.bins)))

    def decode(self, index: int) -> tuple[int, ...]:
        """Map an integer state index back to its per-dimension bin indices."""
        if not 0 <= index < self.n_states:
            raise ValueError(f"index must be in [0, {self.n_states}), got {index}.")
        return tuple(int(i) for i in np.unravel_index(index, tuple(self.bins)))

    def bin_center(self, index: int) -> np.ndarray:
        """Return the continuous centre of the bin that ``index`` represents."""
        bin_idx = np.asarray(self.decode(index), dtype=np.float64)
        return self.low + (bin_idx + 0.5) * self._bin_width

    def discretize_transitions(
        self,
        transitions: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Convert continuous transitions (từ M02) into discrete transitions.

        ``state`` và ``next_state`` được thay bằng index kiểu int; các khóa
        action, reward, terminated, truncated giữ nguyên.
        """
        discrete: list[dict[str, Any]] = []
        for t in transitions:
            discrete.append(
                {
                    "state": self.discretize(t["state"]),
                    "action": t["action"],
                    "reward": t["reward"],
                    "next_state": self.discretize(t["next_state"]),
                    "terminated": t["terminated"],
                    "truncated": t["truncated"],
                }
            )
        return discrete

    def state_mapping(self) -> dict[int, tuple[int, ...]]:
        """Return the State Mapping: integer state ID -> per-dimension bin indices."""
        return {i: self.decode(i) for i in range(self.n_states)}


# ---------------------------------------------------------------------------
# Giao diện cấp module theo DESIGN.md (mục 5.2, M03):
#   create_discretizer(env, bins), discretize_state(state),
#   discretize_transitions(transitions)
# ---------------------------------------------------------------------------

_current_discretizer: StateDiscretizer | None = None


def create_discretizer(
    env: Any,
    bins: tuple[int, ...] | None = None,
) -> StateDiscretizer:
    """Create the discretizer for ``env`` and set it as the module default.

    ``bins`` mặc định lấy từ DEFAULT_CONFIGS. Khoảng low/high lấy từ
    DEFAULT_CONFIGS vì observation_space của CartPole không giới hạn
    vận tốc (xấp xỉ vô cực).
    """
    global _current_discretizer
    env_id = env.spec.id if getattr(env, "spec", None) else None
    _current_discretizer = StateDiscretizer.from_env_name(env_id, bins)
    return _current_discretizer


def _resolve(discretizer: StateDiscretizer | None) -> StateDiscretizer:
    chosen = discretizer if discretizer is not None else _current_discretizer
    if chosen is None:
        raise RuntimeError("Call create_discretizer(env, bins) first.")
    return chosen


def discretize_state(
    state: np.ndarray,
    discretizer: StateDiscretizer | None = None,
) -> int:
    """Convert a continuous state to an integer state ID."""
    return _resolve(discretizer).discretize(state)


def discretize_transitions(
    transitions: list[dict[str, Any]],
    discretizer: StateDiscretizer | None = None,
) -> list[dict[str, Any]]:
    """Convert states in continuous transitions to integer state IDs."""
    return _resolve(discretizer).discretize_transitions(transitions)
