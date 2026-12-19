"""Module M06: plot and tabulate evaluation results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def moving_average(values: Sequence[float], window: int = 10) -> np.ndarray:
    """Centered trailing moving average; ``window`` is clipped to the data length."""
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or int(window) <= 0:
        raise ValueError(f"window must be a positive integer, got {window!r}.")
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("values must be non-empty.")
    window = min(int(window), arr.size)
    kernel = np.ones(window) / window
    # 'valid' keeps the window fully inside the data; pad the head with the
    # first full-window mean so the curve still starts at episode 1.
    smoothed = np.convolve(arr, kernel, mode="valid")
    head = np.full(window - 1, smoothed[0]) if window > 1 else np.empty(0)
    return np.concatenate([head, smoothed])


def plot_learning_curves(
    rewards_by_agent: Mapping[str, Sequence[float]],
    *,
    window: int = 10,
    ax: Any = None,
    title: str = "Episode reward theo episode",
) -> Any:
    """Plot raw episode rewards (faint) with moving-average curves per agent."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))
    for name, rewards in rewards_by_agent.items():
        arr = np.asarray(rewards, dtype=np.float64)
        ax.plot(arr, alpha=0.25, linewidth=0.8)
        ax.plot(moving_average(arr, window), linewidth=2.0, label=f"{name} (TB{window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Tổng reward của episode")
    ax.set_title(title)
    ax.legend()
    return ax


_METRIC_LABELS = {
    "mean_reward": ("Mean episode reward", "std_reward"),
    "mean_length": ("Mean episode length", "std_length"),
    "success_rate": ("Success rate", None),
}


def plot_comparison(
    eval_results: Mapping[str, Mapping[str, Any]],
    *,
    metric: str = "mean_reward",
    ax: Any = None,
    title: str | None = None,
) -> Any:
    """Bar chart of ``metric`` per agent, with ±1 std error bars when available."""
    if metric not in _METRIC_LABELS:
        raise ValueError(f"metric must be one of {sorted(_METRIC_LABELS)}, got {metric!r}.")
    label, error_key = _METRIC_LABELS[metric]

    names = list(eval_results)
    means = np.asarray([float(eval_results[n][metric]) for n in names], dtype=np.float64)
    if metric == "success_rate":
        errors = np.asarray(
            [
                float(np.std(eval_results[n]["successes"])) if "successes" in eval_results[n] else 0.0
                for n in names
            ],
            dtype=np.float64,
        )
    else:
        errors = np.asarray(
            [float(eval_results[n].get(error_key, 0.0) or 0.0) for n in names], dtype=np.float64
        )

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(names, means, yerr=errors, capsize=4, error_kw={"elinewidth": 1.2})
    ax.set_ylabel(label)
    ax.set_title(title or label)
    return ax


def plot_convergence(
    deltas_by_algorithm: Mapping[str, Sequence[float]],
    *,
    ax: Any = None,
    theta: float | None = None,
    title: str = "Sai số cập nhật cực đại theo vòng lặp",
) -> Any:
    """Semilogy plot of per-iteration max-norm deltas (DP convergence)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))
    for name, deltas in deltas_by_algorithm.items():
        arr = np.asarray(deltas, dtype=np.float64)
        ax.semilogy(np.arange(1, arr.size + 1), arr, linewidth=1.8, label=name)
    if theta is not None:
        ax.axhline(theta, color="black", linestyle=":", linewidth=1.2, label=f"theta = {theta:g}")
    ax.set_xlabel("Vòng lặp")
    ax.set_ylabel(r"$\Delta_k = \|V_k - V_{k-1}\|_\infty$")
    ax.set_title(title)
    ax.legend()
    return ax


_TABLE_COLUMNS = [
    ("agent", "Agent"),
    ("algorithm", "Algorithm"),
    ("mean_reward", "Mean reward"),
    ("std_reward", "Std reward"),
    ("mean_length", "Mean length"),
    ("success_rate", "Success rate"),
    ("converged", "Converged"),
    ("num_iterations", "Iterations"),
    ("execution_time", "Time (s)"),
]


def _format_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4g}"
    return str(value)


def format_comparison_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Format summary rows (from metrics.compare_*) as a Markdown table."""
    if not rows:
        raise ValueError("rows must be non-empty.")
    columns = [(k, h) for k, h in _TABLE_COLUMNS if any(k in row for row in rows)]
    lines = [
        "| " + " | ".join(header for _, header in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_format_value(row.get(k)) for k, _ in columns) + " |")
    return "\n".join(lines)
