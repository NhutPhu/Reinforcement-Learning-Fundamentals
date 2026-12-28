"""Cấu hình tối ưu đã chốt từ kết quả benchmark ngoài báo cáo."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GridConfig:
    """Cấu hình lưới rời rạc hóa cho một môi trường."""

    name: str
    low: tuple[float, ...]
    high: tuple[float, ...]
    bins: tuple[int, ...]


@dataclass(frozen=True)
class OptimalConfig:
    """Cặp cấu hình (lưới bin, action_repeat) tối ưu cho một môi trường."""

    grid: GridConfig
    action_repeat: int


SAMPLE_STEPS: int = 200_000
SAMPLE_SEED: int = 42
EVAL_EPISODES: int = 100
EVAL_SEED: int = 42
GIF_DEMO_SEED: int = 45

GAMMA: float = 0.99
THETA: float = 1e-6
MIN_VISITS_RELIABLE: int = 30

OPTIMAL_CONFIGS: dict[str, OptimalConfig] = {
    "CartPole-v1": OptimalConfig(
        grid=GridConfig("E", (-1.0, -2.0, -0.2095, -2.5), (1.0, 2.0, 0.2095, 2.5), (1, 4, 10, 10)),
        action_repeat=1,
    ),
    "MountainCar-v0": OptimalConfig(
        grid=GridConfig("Mịn", (-1.2, -0.07), (0.6, 0.07), (36, 28)),
        action_repeat=20,
    ),
}
