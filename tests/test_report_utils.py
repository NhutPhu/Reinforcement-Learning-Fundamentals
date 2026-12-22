"""Unit tests for display/report helpers (src.evaluation.report_utils)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.report_utils import (
    fmt_mean_std,
    format_console_table,
    format_markdown_table,
    load_benchmark_summary,
    plot_e04_sample_convergence,
    record_policy_comparison_gif,
    show_kv,
    show_section,
    show_table,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_markdown_and_console_table_formatting(capsys: pytest.CaptureFixture[str]) -> None:
    md = format_markdown_table(["Agent", "Reward"], [["Random", 25.22], ["VI", 307.3]], align=("l", "r"), float_digits=2)
    assert "| Agent | Reward |" in md
    assert "| :--- | ---: |" in md
    assert "| Random | 25.22 |" in md

    box = format_console_table(["Agent", "Reward"], [["Random", 25.22]], title="Demo", align=("l", "r"), float_digits=2)
    assert "Demo" in box and "+-" in box and "25.22" in box

    show_table("Summary", ["A", "B"], [[1, 2]], console=True)
    show_kv("Meta", {"seed": 42, "gamma": 0.99}, console=True)
    show_section("Section 1", "Subtitle", console=True)
    captured = capsys.readouterr().out
    assert "Summary" in captured and "seed" in captured and "Section 1" in captured


def test_fmt_mean_std_and_benchmark_loader() -> None:
    assert fmt_mean_std((52.58, 0.99), digits=1, pct=True) == "52.6 ± 1.0%"
    assert fmt_mean_std((45.9, 6.8), digits=1) == "45.9 ± 6.8"

    log_path = REPO_ROOT / "results" / "experiment_logs" / "m03_benchmark_cartpole.json"
    if log_path.is_file():
        agg = load_benchmark_summary(log_path)
        assert ("E (tập trung góc và ω)", 1, 200_000) in agg


def test_plot_e04_helper() -> None:
    survey = {
        "CartPole-v1": np.array([[10_000, 33.9, 460, 0.0011], [200_000, 51.1, 8964, 0.0]]),
    }
    fig = plot_e04_sample_convergence(survey)
    assert fig is not None
    plt.close(fig)


def test_record_policy_comparison_gif(tmp_path: Path) -> None:
    out_gif = tmp_path / "cartpole_test.gif"
    summary = record_policy_comparison_gif(
        "CartPole-v1",
        {"Random": None, "AlwaysRight": lambda s: 1},
        out_gif,
        seed=42,
        max_steps=15,
        stride=3,
        fps=10,
        panel_width=160,
    )
    assert out_gif.is_file() and out_gif.stat().st_size > 500
    assert set(summary.keys()) == {"Random", "AlwaysRight"}
    assert summary["Random"]["steps"] >= 1
    assert summary["AlwaysRight"]["steps"] >= 1
