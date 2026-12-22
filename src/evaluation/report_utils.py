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
    "record_policy_comparison_gif",
    "show_figure",
    "show_kv",
    "show_section",
    "show_table",
]
