"""Display and reporting helpers for clean console output and concise notebooks.

Provides lightweight table, key-value, section banner, benchmark-summary, and
summary-plot helpers so Jupyter notebooks stay concise and readable while also
rendering neatly in plain terminal consoles.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from PIL import Image as PILImage, ImageDraw, ImageFont


def _in_ipython() -> bool:
    """Return True when running inside an interactive IPython / Jupyter kernel."""
    try:
        from IPython import get_ipython  # type: ignore[import-not-found]

        ip = get_ipython()
        return ip is not None and "IPKernelApp" in ip.config
    except Exception:
        return False


def _stringify(value: Any, float_digits: int | None = None) -> str:
    if value is None:
        return "-"
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if float_digits is not None:
            return f"{float(value):.{float_digits}f}"
        return f"{float(value):.4g}"
    return str(value)


def format_markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    align: Sequence[str] | None = None,
    float_digits: int | None = None,
) -> str:
    """Format ``headers`` and ``rows`` as a GitHub-flavored Markdown table."""
    if not headers:
        raise ValueError("headers must be non-empty.")

    def _escape(cell: Any) -> str:
        return _stringify(cell, float_digits=float_digits).replace("|", "\\|")

    n_cols = len(headers)
    if align is not None:
        if len(align) != n_cols:
            raise ValueError(f"align must have length {n_cols}, got {len(align)}.")
        sep_map = {"l": ":---", "c": ":---:", "r": "---:"}
        seps = [sep_map.get(a.lower()[:1], "---") for a in align]
    else:
        seps = ["---"] * n_cols

    lines = [
        "| " + " | ".join(_escape(h) for h in headers) + " |",
        "| " + " | ".join(seps) + " |",
    ]
    for row in rows:
        if len(row) != n_cols:
            raise ValueError(f"Each row must have {n_cols} cells, got {len(row)}.")
        lines.append("| " + " | ".join(_escape(c) for c in row) + " |")
    return "\n".join(lines)


def format_console_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    title: str | None = None,
    align: Sequence[str] | None = None,
    float_digits: int | None = None,
) -> str:
    """Format ``headers`` and ``rows`` as a neatly aligned ASCII box table."""
    if not headers:
        raise ValueError("headers must be non-empty.")

    str_headers = [_stringify(h) for h in headers]
    str_rows = [
        [_stringify(c, float_digits=float_digits) for c in row]
        for row in rows
    ]
    n_cols = len(str_headers)
    for row in str_rows:
        if len(row) != n_cols:
            raise ValueError(f"Each row must have {n_cols} cells, got {len(row)}.")

    widths = [
        max([len(str_headers[i]), *(len(r[i]) for r in str_rows)])
        for i in range(n_cols)
    ]
    aligns = (
        [a.lower()[:1] for a in align]
        if align is not None
        else ["l"] * n_cols
    )
    if len(aligns) != n_cols:
        raise ValueError(f"align must have length {n_cols}, got {len(aligns)}.")

    def _pad(text: str, width: int, mode: str) -> str:
        if mode == "r":
            return text.rjust(width)
        if mode == "c":
            return text.center(width)
        return text.ljust(width)

    border = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = (
        "| "
        + " | ".join(_pad(str_headers[i], widths[i], aligns[i]) for i in range(n_cols))
        + " |"
    )
    body = [
        "| "
        + " | ".join(_pad(row[i], widths[i], aligns[i]) for i in range(n_cols))
        + " |"
        for row in str_rows
    ]

    lines: list[str] = []
    if title:
        lines.append(title)
    lines.extend([border, header_line, border, *body, border])
    return "\n".join(lines)


def show_table(
    title: str | None,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    align: Sequence[str] | None = None,
    float_digits: int | None = None,
    console: bool = False,
) -> None:
    """Display a formatted table in Jupyter (Markdown) or terminal (ASCII box)."""
    if not console and _in_ipython():
        from IPython.display import Markdown, display  # type: ignore[import-not-found]

        md = format_markdown_table(headers, rows, align=align, float_digits=float_digits)
        if title:
            md = f"**{title}**\n\n{md}"
        display(Markdown(md))
    else:
        print(
            format_console_table(
                headers,
                rows,
                title=title,
                align=align,
                float_digits=float_digits,
            )
        )


def show_kv(
    title: str,
    items: Mapping[str, Any] | Sequence[tuple[str, Any]],
    *,
    headers: tuple[str, str] = ("Thông số", "Giá trị"),
    console: bool = False,
) -> None:
    """Display key-value pairs as a clean two-column table."""
    pairs = list(items.items()) if isinstance(items, Mapping) else list(items)
    rows = [[k, v] for k, v in pairs]
    show_table(title, headers, rows, align=("l", "l"), console=console)


def show_section(title: str, subtitle: str | None = None, *, console: bool = False) -> None:
    """Display a clean section banner in Jupyter or terminal."""
    if not console and _in_ipython():
        from IPython.display import Markdown, display  # type: ignore[import-not-found]

        md = f"---\n### {title}"
        if subtitle:
            md += f"\n*{subtitle}*"
        display(Markdown(md))
    else:
        bar = "=" * max(len(title), 40)
        print(f"\n{bar}\n{title}")
        if subtitle:
            print(subtitle)
        print(bar)


def show_figure(
    path: str | Path,
    *,
    caption: str | None = None,
    width: int | None = None,
) -> None:
    """Display a saved image file in Jupyter, or print its path in terminal."""
    img_path = Path(path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Figure not found: {img_path}")
    if _in_ipython():
        from IPython.display import Image, Markdown, display  # type: ignore[import-not-found]

        display(Image(filename=str(img_path), width=width))
        if caption:
            display(Markdown(f"*{caption}*"))
    else:
        note = f": {caption}" if caption else ""
        print(f"[Figure] {img_path}{note}")


def fmt_mean_std(mean_std: tuple[float, float], *, digits: int = 1, pct: bool = False) -> str:
    """Format a ``(mean, std)`` pair as ``mean ± std`` (with optional ``%``)."""
    mean, std = mean_std
    text = f"{mean:.{digits}f} ± {std:.{digits}f}"
    return f"{text}%" if pct else text


def load_benchmark_summary(
    json_path: str | Path,
    *,
    keys: tuple[str, ...] = ("config", "k", "steps"),
) -> dict[tuple[Any, ...], dict[str, tuple[float, float]]]:
    """Load an M03 benchmark JSON log and aggregate metrics as ``(mean, std)``."""
    rows = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not rows:
        raise ValueError(f"Empty benchmark log: {json_path}")
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    meta = {"env", "config", "steps", "k", "seed"}
    metrics = [m for m in rows[0] if m not in meta]
    return {
        group: {
            m: (
                float(np.mean([r[m] for r in grp_rows])),
                float(np.std([r[m] for r in grp_rows], ddof=1)) if len(grp_rows) > 1 else 0.0,
            )
            for m in metrics
        }
        for group, grp_rows in groups.items()
    }


def plot_env_observation_spaces(
    env_infos: Mapping[str, Mapping[str, Any]],
    *,
    figsize: tuple[float, float] = (12.2, 5.4),
) -> Any:
    """Plot a clean schematic comparing Observation Space [low, high] and termination bounds."""
    from matplotlib.patches import FancyBboxPatch, Patch

    fig, axes = plt.subplots(
        2, 1, figsize=figsize, gridspec_kw={"height_ratios": [4.2, 2.3], "hspace": 0.42}
    )

    color_obs = "#b8d8f0"
    color_obs_edge = "#5b9bd5"
    color_safe = "#2a9d8f"
    color_term = "#e63946"
    color_goal = "#2b9348"
    color_inf = "#e9ecef"
    color_inf_edge = "#8d99ae"

    def _draw_rounded_bar(ax: Any, x0: float, x1: float, y: float, h: float, fc: str, ec: str, lw: float = 1.2, alpha: float = 1.0, ls: str = "-") -> None:
        patch = FancyBboxPatch(
            (x0, y - h / 2),
            x1 - x0,
            h,
            boxstyle="round,pad=0.0,rounding_size=0.015",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            alpha=alpha,
            zorder=2,
        )
        ax.add_patch(patch)

    # --- Top panel: CartPole-v1 (4 dimensions on normalized [-1, 1] canvas) ---
    ax0 = axes[0]
    cp_info = env_infos["CartPole-v1"]
    cp_rows = [
        ("Vị trí xe ($x$)", float(cp_info["observation_low"][0]), float(cp_info["observation_high"][0]), 2.4, "m"),
        (r"Vận tốc xe ($\dot{x}$)", float(cp_info["observation_low"][1]), float(cp_info["observation_high"][1]), None, ""),
        (r"Góc thanh ($\theta$)", float(cp_info["observation_low"][2]), float(cp_info["observation_high"][2]), 0.2095, "rad"),
        (r"Vận tốc góc ($\dot{\theta}$)", float(cp_info["observation_low"][3]), float(cp_info["observation_high"][3]), None, ""),
    ]

    ax0.set_xlim(-1.26, 1.26)
    ax0.set_ylim(-0.65, 3.65)
    ax0.set_yticks([3, 2, 1, 0])
    ax0.set_yticklabels([r[0] for r in cp_rows], fontsize=10.0)
    ax0.set_xticks([])
    for spine in ("top", "right", "bottom"):
        ax0.spines[spine].set_visible(False)
    ax0.spines["left"].set_color("#ced4da")
    ax0.tick_params(axis="y", length=0, pad=8)
    ax0.axvline(0.0, color="#adb5bd", ls=":", lw=1.0, zorder=1)

    for idx, (_label, lo, hi, term, unit) in enumerate(cp_rows):
        y = 3 - idx
        if np.isfinite(lo) and np.isfinite(hi):
            _draw_rounded_bar(ax0, -0.95, 0.95, y, 0.44, color_obs, color_obs_edge, lw=1.2)
            ax0.text(-0.98, y, f"{lo:.4g}", ha="right", va="center", fontsize=8.8, color="#334e68")
            ax0.text(0.98, y, f"+{hi:.4g}", ha="left", va="center", fontsize=8.8, color="#334e68")
            if term is not None:
                ratio = 0.95 * (term / hi)
                _draw_rounded_bar(ax0, -ratio, ratio, y, 0.44, color_safe, "#1f7a6f", lw=1.3, alpha=0.88)
                for sign in (-1, 1):
                    ax0.plot([sign * ratio, sign * ratio], [y - 0.30, y + 0.30], color=color_term, lw=2.0, zorder=4)
                extra = " (±12°)" if unit == "rad" else ""
                ax0.text(
                    0.0,
                    y,
                    f"Vùng an toàn: [{-term:g}, +{term:g}]{extra}",
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    color="white",
                    fontweight="bold",
                    zorder=5,
                )
        else:
            _draw_rounded_bar(ax0, -0.88, 0.88, y, 0.40, color_inf, color_inf_edge, lw=1.1, ls="--")
            ax0.annotate("", xy=(-1.04, y), xytext=(-0.86, y), arrowprops=dict(arrowstyle="-|>", color=color_inf_edge, lw=1.6))
            ax0.annotate("", xy=(1.04, y), xytext=(0.86, y), arrowprops=dict(arrowstyle="-|>", color=color_inf_edge, lw=1.6))
            ax0.text(-1.07, y, r"$-\infty$", ha="right", va="center", fontsize=10.5, color="#495057", fontweight="bold")
            ax0.text(1.07, y, r"$+\infty$", ha="left", va="center", fontsize=10.5, color="#495057", fontweight="bold")
            ax0.text(0.0, y, "Không bị chặn trong Gymnasium", ha="center", va="center", fontsize=8.6, color="#495057", style="italic", zorder=5)

    ax0.set_title("CartPole-v1: 2 chiều bị chặn (ngưỡng kết thúc hẹp bằng 1/2 biên), 2 chiều vận tốc vô hạn", fontsize=10.3, fontweight="bold", loc="left", pad=8, color="#1d3557")

    # --- Bottom panel: MountainCar-v0 (2 dimensions) ---
    ax1 = axes[1]
    mc_info = env_infos["MountainCar-v0"]
    mc_rows = [
        ("Vị trí xe ($x$)", float(mc_info["observation_low"][0]), float(mc_info["observation_high"][0]), 0.5),
        ("Vận tốc xe ($v$)", float(mc_info["observation_low"][1]), float(mc_info["observation_high"][1]), None),
    ]

    ax1.set_xlim(-1.26, 1.26)
    ax1.set_ylim(-0.65, 1.65)
    ax1.set_yticks([1, 0])
    ax1.set_yticklabels([r[0] for r in mc_rows], fontsize=10.0)
    ax1.set_xticks([])
    for spine in ("top", "right", "bottom"):
        ax1.spines[spine].set_visible(False)
    ax1.spines["left"].set_color("#ced4da")
    ax1.tick_params(axis="y", length=0, pad=8)

    for idx, (_label, lo, hi, goal) in enumerate(mc_rows):
        y = 1 - idx
        _draw_rounded_bar(ax1, -0.95, 0.95, y, 0.46, color_obs, color_obs_edge, lw=1.2)
        ax1.text(-0.98, y, f"{lo:g}", ha="right", va="center", fontsize=8.8, color="#334e68")
        ax1.text(0.98, y, f"+{hi:g}", ha="left", va="center", fontsize=8.8, color="#334e68")
        if goal is not None:
            # Map [lo, hi] -> [-0.95, 0.95]
            gx = -0.95 + 1.90 * (goal - lo) / (hi - lo)
            _draw_rounded_bar(ax1, gx, 0.95, y, 0.46, color_goal, "#1b6b33", lw=1.3, alpha=0.9)
            ax1.plot([gx, gx], [y - 0.30, y + 0.30], color="#1b6b33", lw=2.0, zorder=4)
            ax1.text(gx - 0.03, y + 0.31, f"Đích x ≥ {goal:g}", ha="right", va="bottom", fontsize=8.4, color="#1b6b33", fontweight="bold")
            ax1.text((-0.95 + gx) / 2, y, f"Vùng di chuyển [{lo:g}, {goal:g})", ha="center", va="center", fontsize=8.5, color="#1d3557", zorder=5)
        else:
            ax1.axvline(0.0, color="#adb5bd", ls=":", lw=1.0, zorder=1)
            ax1.text(0.0, y, f"Biên vận tốc hữu hạn [{lo:g}, +{hi:g}]", ha="center", va="center", fontsize=8.5, color="#1d3557", zorder=5)

    ax1.set_title("MountainCar-v0: Cả 2 chiều đều có biên vật lý hữu hạn chặt", fontsize=10.3, fontweight="bold", loc="left", pad=8, color="#1d3557")

    legend_handles = [
        Patch(facecolor=color_obs, edgecolor=color_obs_edge, label="Observation Space [low, high]"),
        Patch(facecolor=color_safe, edgecolor="#1f7a6f", label="Vùng an toàn (trước ngưỡng kết thúc)"),
        Patch(facecolor=color_goal, edgecolor="#1b6b33", label="Vùng đích (MountainCar)"),
        Patch(facecolor=color_inf, edgecolor=color_inf_edge, linestyle="--", label="Không giới hạn (±∞)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8.8,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        "Giới hạn Observation Space (low, high) và ngưỡng kết thúc vật lý",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
        color="#0b132b",
    )
    fig.subplots_adjust(left=0.17, right=0.93, top=0.88, bottom=0.11, hspace=0.45)
    return fig


def plot_observation_bounds(
    samples_by_env: Mapping[str, np.ndarray],
    env_infos: Mapping[str, Mapping[str, Any]],
    specs: Mapping[str, Mapping[str, Any]],
    *,
    figsize: tuple[float, float] = (13.5, 6.6),
) -> Any:
    """Plot empirical state distributions with Gymnasium limits and chosen [low, high] bounds."""
    fig, axes = plt.subplots(2, 4, figsize=figsize)

    # Row 0: CartPole-v1 (4 dimensions)
    cp_name = "CartPole-v1"
    cp_samples = np.asarray(samples_by_env[cp_name], dtype=np.float64)
    cp_info = env_infos[cp_name]
    cp_spec = specs[cp_name]
    cp_labels = [
        r"Vị trí xe $x$",
        r"Vận tốc xe $\dot{x}$",
        r"Góc thanh $\theta$ (rad)",
        r"Vận tốc góc $\dot{\theta}$ (rad/s)",
    ]
    cp_term = {0: 2.4, 2: 0.2095}

    for dim in range(4):
        ax = axes[0, dim]
        vals = cp_samples[:, dim]
        lo_sel, hi_sel = float(cp_spec["low"][dim]), float(cp_spec["high"][dim])
        n_bins = int(cp_spec["bins"][dim])
        lo_gym, hi_gym = float(cp_info["observation_low"][dim]), float(cp_info["observation_high"][dim])

        p_lo, p_hi = np.percentile(vals, [0.2, 99.8])
        span_lo = min(p_lo, lo_sel)
        span_hi = max(p_hi, hi_sel)
        pad = 0.08 * max(span_hi - span_lo, 1e-6)
        ax.hist(vals, bins=40, range=(span_lo - pad, span_hi + pad), color="#4c78a8", alpha=0.65, edgecolor="none")

        ax.axvspan(lo_sel, hi_sel, color="#f58518", alpha=0.14, label="Khoảng [low, high]")
        edges = np.linspace(lo_sel, hi_sel, n_bins + 1)
        for edge in edges[1:-1]:
            ax.axvline(edge, color="#f58518", ls=":", lw=0.8, alpha=0.75)
        ax.axvline(lo_sel, color="#f58518", ls="--", lw=1.4)
        ax.axvline(hi_sel, color="#f58518", ls="--", lw=1.4)

        if dim in cp_term:
            t_val = cp_term[dim]
            ax.axvline(-t_val, color="#d62728", ls="-", lw=1.1, label="Ngưỡng kết thúc")
            ax.axvline(t_val, color="#d62728", ls="-", lw=1.1)

        gym_tag = (
            r"Gym: $[-\infty, +\infty]$"
            if not (np.isfinite(lo_gym) and np.isfinite(hi_gym))
            else f"Gym: [{lo_gym:.2g}, {hi_gym:.2g}]"
        )
        ax.set_title(f"CartPole · {cp_labels[dim]}\n{gym_tag} | Chọn: [{lo_sel:g}, {hi_sel:g}]", fontsize=9.2)
        ax.set_ylabel("Số mẫu" if dim == 0 else "")
        ax.grid(alpha=0.2)
        if dim == 0:
            ax.legend(loc="upper right", fontsize=7.5)

    # Row 1: MountainCar-v0 (2 dimensions)
    mc_name = "MountainCar-v0"
    mc_samples = np.asarray(samples_by_env[mc_name], dtype=np.float64)
    mc_info = env_infos[mc_name]
    mc_spec = specs[mc_name]
    mc_labels = [r"Vị trí xe $x$", r"Vận tốc xe $v$"]

    for col in range(4):
        axes[1, col].set_visible(False)

    gs = axes[0, 0].get_gridspec()
    mc_axes = [fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4])]
    for dim, ax in enumerate(mc_axes):
        vals = mc_samples[:, dim]
        lo_sel, hi_sel = float(mc_spec["low"][dim]), float(mc_spec["high"][dim])
        n_bins = int(mc_spec["bins"][dim])
        lo_gym, hi_gym = float(mc_info["observation_low"][dim]), float(mc_info["observation_high"][dim])

        ax.hist(vals, bins=45, range=(lo_gym, hi_gym), color="#54a24b", alpha=0.65, edgecolor="none")
        ax.axvspan(lo_sel, hi_sel, color="#f58518", alpha=0.12, label="Khoảng [low, high]")
        edges = np.linspace(lo_sel, hi_sel, n_bins + 1)
        for edge in edges[1:-1]:
            ax.axvline(edge, color="#f58518", ls=":", lw=0.8, alpha=0.75)
        ax.axvline(lo_sel, color="#f58518", ls="--", lw=1.4)
        ax.axvline(hi_sel, color="#f58518", ls="--", lw=1.4)
        if dim == 0:
            ax.axvline(0.5, color="#d62728", ls="-", lw=1.4, label="Đích (x = 0.5)")
        ax.set_title(
            f"MountainCar · {mc_labels[dim]} | Gym & Chọn: [{lo_sel:g}, {hi_sel:g}]",
            fontsize=9.5,
        )
        ax.set_ylabel("Số mẫu" if dim == 0 else "")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        "Phân bố trạng thái thực tế và khoảng giới hạn [low, high]",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return fig


def plot_e04_sample_convergence(
    survey: Mapping[str, np.ndarray],
    *,
    figsize: tuple[float, float] = (11.5, 4.0),
) -> Any:
    """Plot E04 sample-size survey: (s, a) coverage and MAE(P) vs sample count."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for env_name, rows in survey.items():
        n, coverage, _ended, p_err = rows.T
        axes[0].plot(n / 1000.0, coverage, marker="o", linewidth=2.0, label=env_name)
        axes[1].plot(n / 1000.0, p_err, marker="o", linewidth=2.0, label=env_name)
    axes[0].set(ylabel="Cặp (s, a) đã gặp (%)", title="Độ phủ không gian (s, a) theo số mẫu")
    axes[1].set(ylabel="MAE(P) so với mốc đầy đủ", title="Độ ổn định ước lượng P theo số mẫu")
    for ax in axes:
        ax.set_xlabel("Số mẫu (nghìn bước)")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    return fig


def plot_dp_value_and_policy(
    env_name: str,
    dp_result: Mapping[str, Any],
    spec: Mapping[str, Any],
    *,
    algo_label: str = "DP",
    figsize: tuple[float, float] = (12.5, 4.5),
) -> Any:
    """Plot 2-panel heatmap of converged V* and optimal policy π* for CartPole or MountainCar."""
    seen = dp_result["seen_states_mask"]
    V = dp_result["V"]
    policy = dp_result["policy"]

    if env_name == "MountainCar-v0":
        bins = tuple(spec["bins"])
        V_grid = np.where(seen, V, np.nan).reshape(bins)
        pol_grid = np.where(seen, policy, -1).reshape(bins)
        extent = [spec["low"][0], spec["high"][0], spec["low"][1], spec["high"][1]]

        fig, axes = plt.subplots(1, 2, figsize=figsize)
        cmap_v = plt.cm.viridis.copy()
        cmap_v.set_bad(color="#dcdcdc")
        im0 = axes[0].imshow(V_grid.T, origin="lower", aspect="auto", extent=extent, cmap=cmap_v)
        axes[0].axvline(0.5, color="#d62728", ls="--", lw=1.2, label="Đích (x = 0.5)")
        axes[0].set(title=f"{env_name} ({algo_label}) · $V^*(x, v)$", xlabel="Vị trí xe $x$", ylabel="Vận tốc $v$")
        axes[0].legend(loc="upper left")
        fig.colorbar(im0, ax=axes[0], label="$V^*(s)$")

        cmap_p = ListedColormap(["#dcdcdc", "#1f77b4", "#ffbf00", "#2ca02c"])
        im1 = axes[1].imshow(pol_grid.T, origin="lower", aspect="auto", extent=extent, cmap=cmap_p, vmin=-1.5, vmax=2.5)
        axes[1].axvline(0.5, color="#d62728", ls="--", lw=1.2)
        axes[1].axhline(0.0, color="black", ls=":", lw=1.0)
        axes[1].set(title=f"{env_name} ({algo_label}) · Policy $\\pi^*(x, v)$", xlabel="Vị trí xe $x$", ylabel="Vận tốc $v$")
        cbar = fig.colorbar(im1, ax=axes[1], ticks=[-1, 0, 1, 2])
        cbar.ax.set_yticklabels(["Chưa có mẫu", "0: Trái", "1: Thả trôi", "2: Phải"])
    elif env_name == "CartPole-v1":
        n_x, n_xdot, n_theta, n_thetadot = tuple(spec["bins"])
        assert n_x == 1, f"Expected bins[0] == 1 for CartPole 2D slice, got {n_x}."
        seen_3d = seen.reshape(n_x, n_xdot, n_theta, n_thetadot)[0]
        V_3d = np.where(seen_3d, V.reshape(n_x, n_xdot, n_theta, n_thetadot)[0], np.nan)
        pol_3d = np.where(seen_3d, policy.reshape(n_x, n_xdot, n_theta, n_thetadot)[0], -1)

        counts = seen_3d.sum(axis=0)
        v_sums = np.where(seen_3d, V_3d, 0.0).sum(axis=0)
        V_mean = np.divide(v_sums, counts, out=np.full(counts.shape, np.nan), where=counts > 0)

        best_xdot = int(np.argmax(seen_3d.sum(axis=(1, 2))))
        edges = np.linspace(spec["low"][1], spec["high"][1], n_xdot + 1)
        xdot_str = f"[{edges[best_xdot]:.1f}, {edges[best_xdot + 1]:.1f}]"
        extent = [spec["low"][2], spec["high"][2], spec["low"][3], spec["high"][3]]

        fig, axes = plt.subplots(1, 2, figsize=figsize)
        cmap_v = plt.cm.plasma.copy()
        cmap_v.set_bad(color="#dcdcdc")
        im0 = axes[0].imshow(V_mean.T, origin="lower", aspect="auto", extent=extent, cmap=cmap_v)
        axes[0].axvline(0.0, color="white", ls=":", lw=1.0)
        axes[0].axhline(0.0, color="white", ls=":", lw=1.0)
        axes[0].set(
            title=f"{env_name} ({algo_label}) · Trung bình $V^*(\\theta, \\dot{{\\theta}})$",
            xlabel=r"Góc thanh $\theta$ (rad)",
            ylabel=r"Vận tốc góc $\dot{\theta}$ (rad/s)",
        )
        fig.colorbar(im0, ax=axes[0], label="Mean $V^*(s)$")

        cmap_p = ListedColormap(["#dcdcdc", "#1f77b4", "#ff7f0e"])
        im1 = axes[1].imshow(pol_3d[best_xdot].T, origin="lower", aspect="auto", extent=extent, cmap=cmap_p, vmin=-1.5, vmax=1.5)
        axes[1].axvline(0.0, color="black", ls=":", lw=1.0)
        axes[1].axhline(0.0, color="black", ls=":", lw=1.0)
        axes[1].set(
            title=rf"{env_name} ({algo_label}) · $\pi^*(\theta, \dot{{\theta}})$ tại $\dot{{x}} \in {xdot_str}$",
            xlabel=r"Góc thanh $\theta$ (rad)",
            ylabel=r"Vận tốc góc $\dot{\theta}$ (rad/s)",
        )
        cbar = fig.colorbar(im1, ax=axes[1], ticks=[-1, 0, 1])
        cbar.ax.set_yticklabels(["Chưa có mẫu", "0: Đẩy trái", "1: Đẩy phải"])
    else:
        raise ValueError(f"Unsupported environment for plotting: {env_name!r}")

    for ax in axes:
        ax.grid(False)
    fig.tight_layout()
    return fig


def _load_font(size: int = 13) -> Any:
    """Load a crisp TrueType font if available, falling back to Pillow default."""
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def record_policy_comparison_gif(
    env_name: str,
    policies: Mapping[str, Callable[[np.ndarray], int] | None],
    output_path: str | Path,
    *,
    seed: int = 45,
    max_steps: int | None = None,
    stride: int = 2,
    fps: int = 25,
    panel_width: int = 320,
) -> dict[str, dict[str, Any]]:
    """Record a side-by-side animated GIF comparing multiple policies on one seed.

    Pass ``None`` as a policy callable to use a seeded random action sampler
    (``env.action_space.sample``). Returns per-policy episode summary stats.
    """
    if not policies:
        raise ValueError("policies must be non-empty.")
    if stride <= 0 or fps <= 0 or panel_width <= 0:
        raise ValueError("stride, fps, and panel_width must be positive integers.")

    names = list(policies.keys())
    envs = [gym.make(env_name, render_mode="rgb_array") for _ in names]
    try:
        states: list[np.ndarray] = []
        raw_frames: list[np.ndarray] = []
        done: list[bool] = [False] * len(names)
        statuses: list[str] = ["RUNNING"] * len(names)
        steps_list: list[int] = [0] * len(names)
        rewards_list: list[float] = [0.0] * len(names)
        limit = max_steps or (envs[0].spec.max_episode_steps if envs[0].spec else 500)

        for i, env in enumerate(envs):
            env.action_space.seed(seed)
            obs, _ = env.reset(seed=seed)
            states.append(obs)
            frame = env.render()
            if frame is None:
                raise RuntimeError(f"Environment {env_name!r} returned no RGB frame.")
            raw_frames.append(np.asarray(frame, dtype=np.uint8))

        orig_h, orig_w = raw_frames[0].shape[:2]
        panel_h = max(1, int(round(orig_h * (panel_width / orig_w))))
        header_h = 46
        gap = 4
        canvas_w = len(names) * panel_width + (len(names) - 1) * gap
        canvas_h = header_h + panel_h
        font_title = _load_font(13)
        font_meta = _load_font(12)

        def _compose_frame() -> PILImage.Image:
            canvas = PILImage.new("RGB", (canvas_w, canvas_h), color=(24, 28, 36))
            draw = ImageDraw.Draw(canvas)
            for idx, name in enumerate(names):
                x0 = idx * (panel_width + gap)
                status = statuses[idx]
                if status == "SUCCESS":
                    badge_color = (44, 160, 44)
                elif status in ("FALL", "TIMEOUT"):
                    badge_color = (214, 39, 40)
                else:
                    badge_color = (56, 132, 214)

                # Header bar
                draw.rectangle([x0, 0, x0 + panel_width - 1, header_h - 1], fill=(32, 37, 48))
                draw.text((x0 + 8, 5), name, fill=(245, 247, 250), font=font_title)
                meta = f"Step {steps_list[idx]:>3d} | R={rewards_list[idx]:.0f}"
                draw.text((x0 + 8, 25), meta, fill=(195, 204, 218), font=font_meta)

                # Status badge on right
                badge_w = 74
                bx0 = x0 + panel_width - badge_w - 6
                draw.rectangle([bx0, 10, x0 + panel_width - 6, 34], fill=badge_color)
                draw.text((bx0 + 7, 15), status, fill=(255, 255, 255), font=font_meta)

                # Resized env frame
                panel_img = PILImage.fromarray(raw_frames[idx]).resize(
                    (panel_width, panel_h), PILImage.Resampling.BILINEAR
                )
                canvas.paste(panel_img, (x0, header_h))
            return canvas

        gif_frames: list[PILImage.Image] = [_compose_frame()]

        for step_idx in range(1, limit + 1):
            if all(done):
                break
            for i, (name, env) in enumerate(zip(names, envs)):
                if done[i]:
                    continue
                pol = policies[name]
                action = int(env.action_space.sample()) if pol is None else int(pol(states[i]))
                obs, reward, terminated, truncated, _ = env.step(action)
                states[i] = obs
                steps_list[i] += 1
                rewards_list[i] += float(reward)
                frame = env.render()
                if frame is not None:
                    raw_frames[i] = np.asarray(frame, dtype=np.uint8)
                if terminated or truncated:
                    done[i] = True
                    if env_name == "CartPole-v1":
                        statuses[i] = "SUCCESS" if truncated else "FALL"
                    else:
                        statuses[i] = "SUCCESS" if terminated else "TIMEOUT"

            if step_idx % stride == 0 or all(done):
                gif_frames.append(_compose_frame())

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        frame_ms = max(20, int(round(1000 / fps)))
        durations = [frame_ms] * len(gif_frames)
        durations[-1] = 1500  # pause briefly on final frame before looping

        pal_frames = [
            f.quantize(colors=128, method=PILImage.Quantize.MEDIANCUT)
            for f in gif_frames
        ]
        pal_frames[0].save(
            out,
            save_all=True,
            append_images=pal_frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
    finally:
        for env in envs:
            env.close()

    return {
        name: {
            "steps": steps_list[i],
            "reward": rewards_list[i],
            "status": statuses[i],
            "seed": seed,
            "frames": len(gif_frames),
        }
        for i, name in enumerate(names)
    }


__all__ = [
    "fmt_mean_std",
    "format_console_table",
    "format_markdown_table",
    "load_benchmark_summary",
    "plot_dp_value_and_policy",
    "plot_e04_sample_convergence",
    "plot_env_observation_spaces",
    "plot_observation_bounds",
    "record_policy_comparison_gif",
    "show_figure",
    "show_kv",
    "show_section",
    "show_table",
]
