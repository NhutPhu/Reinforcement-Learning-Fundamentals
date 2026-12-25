"""Xuất báo cáo tổng hợp dạng 1 file HTML độc lập (results/report.html)."""

from __future__ import annotations

import base64
from datetime import datetime
import html
import io
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _fig_to_uri(fig: Any) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _moving_avg(values: list[float], window: int = 10) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    w = min(window, arr.size)
    if w <= 1:
        return arr
    smooth = np.convolve(arr, np.ones(w) / w, mode="valid")
    return np.concatenate([np.full(w - 1, smooth[0]), smooth])


def _policy_match_pct(run: Any) -> float:
    active = run.mdp.active_states
    if not active.any():
        return 100.0
    return float(np.mean(run.vi_result.policy[active] == run.pi_result.policy[active]) * 100.0)


# ---------------------------------------------------------------------------
# Source code minh họa viết liền mạch cho từng module (tách riêng khỏi code vẽ)
# ---------------------------------------------------------------------------

_SNIPPET_M01 = """import gymnasium as gym

# Khởi tạo môi trường và đọc thông số không gian trạng thái, hành động
env = gym.make("CartPole-v1")
obs_low = env.observation_space.low
obs_high = env.observation_space.high
n_actions = env.action_space.n
max_steps = env.spec.max_episode_steps

# Chạy thử một bước tương tác để kiểm tra dữ liệu trả về
state, _ = env.reset(seed=42)
action = env.action_space.sample()
next_state, reward, terminated, truncated, _ = env.step(action)
env.close()"""

_SNIPPET_M02 = """# 1. Đánh giá Random Agent qua 100 episodes để lấy mốc baseline
episode_rewards = []
for ep in range(100):
    state, _ = env.reset(seed=42 + ep)
    total_reward, terminated, truncated = 0.0, False, False
    while not (terminated or truncated):
        action = env.action_space.sample()
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
    episode_rewards.append(total_reward)

# 2. Thu thập mẫu tương tác (giữ action k bước trên MountainCar, vẫn lưu từng bước đơn)
transitions = []
state, _ = env.reset(seed=42)
hold, action = 0, 0
for _ in range(num_steps):
    if hold == 0:
        action = env.action_space.sample()
        hold = action_repeat
    next_state, reward, terminated, truncated, _ = env.step(action)
    transitions.append((state.copy(), action, reward, next_state.copy(), terminated, truncated))
    hold -= 1
    if terminated or truncated:
        state, _ = env.reset()
        hold = 0
    else:
        state = next_state"""

_SNIPPET_M03 = """import numpy as np

# Cắt biên [low, high] và chia lưới đều cho từng chiều (ví dụ CartPole-v1)
low = np.array([-1.0, -2.0, -0.2095, -2.5])
high = np.array([1.0, 2.0, 0.2095, 2.5])
bins = np.array([1, 4, 10, 10])
bin_width = (high - low) / bins

def discretize(state):
    idx = np.floor((state - low) / bin_width)
    idx = np.clip(idx, 0, bins - 1).astype(int)
    return int(np.ravel_multi_index(idx, bins))

# Chuyển toàn bộ transition liên tục sang dạng State ID nguyên
discrete_transitions = [
    (discretize(s), a, r, discretize(ns), term, trunc)
    for s, a, r, ns, term, trunc in transitions
]"""

_SNIPPET_M04 = """import numpy as np

visits = np.zeros((n_states, n_actions), dtype=np.int64)
edges = np.zeros((n_states, n_actions, n_states))
continued = np.zeros((n_states, n_actions, n_states))
reward_sums = np.zeros((n_states, n_actions))

# Đếm tần suất chuyển trạng thái và tổng phần thưởng từ mẫu rời rạc
for s, a, r, ns, terminated, truncated in discrete_transitions:
    visits[s, a] += 1
    edges[s, a, ns] += 1.0
    reward_sums[s, a] += r
    if not terminated:
        continued[s, a, ns] += 1.0  # Cắt bootstrap khi terminated, giữ lại khi truncated

# Ước lượng MLE: chia cho số lần gặp cặp (s, a)
mask = visits > 0
P = np.divide(edges, visits[:, :, None], out=np.zeros_like(edges), where=mask[:, :, None])
P_continue = np.divide(continued, visits[:, :, None], out=np.zeros_like(continued), where=mask[:, :, None])
R = np.divide(reward_sums, visits, out=np.zeros_like(reward_sums), where=mask)"""

_SNIPPET_M05 = """import numpy as np

valid = visits > 0
active = valid.any(axis=1)

# 1. Value Iteration: lặp trực tiếp phương trình Bellman Optimality
V = np.zeros(n_states)
for _ in range(10_000):
    Q = np.where(valid, R + gamma * (P_continue @ V), -np.inf)
    V_new = np.zeros_like(V)
    V_new[active] = np.max(Q[active], axis=1)
    if np.max(np.abs(V_new - V)) < theta:
        V = V_new
        break
    V = V_new

Q_final = np.where(valid, R + gamma * (P_continue @ V), -np.inf)
vi_policy = np.zeros(n_states, dtype=int)
vi_policy[active] = np.argmax(Q_final[active], axis=1)

# 2. Policy Iteration: luân phiên đánh giá chính sách và cải thiện tham lam
V_pi = np.zeros(n_states)
pi_policy = np.argmax(valid, axis=1)
idx = np.arange(n_states)

for _ in range(1_000):
    # Pha 1: Policy Evaluation (Bellman Expectation)
    R_pi = np.where(active, R[idx, pi_policy], 0.0)
    Pc_pi = np.where(active[:, None], P_continue[idx, pi_policy, :], 0.0)
    for _ in range(10_000):
        V_next = R_pi + gamma * (Pc_pi @ V_pi)
        if np.max(np.abs(V_next - V_pi)) < theta:
            V_pi = V_next
            break
        V_pi = V_next

    # Pha 2: Policy Improvement (Greedy)
    Q = np.where(valid, R + gamma * (P_continue @ V_pi), -np.inf)
    new_policy = np.zeros(n_states, dtype=int)
    new_policy[active] = np.argmax(Q[active], axis=1)
    if np.array_equal(new_policy, pi_policy):
        break
    pi_policy = new_policy"""

_SNIPPET_M06 = """# Chạy chính sách rời rạc trên môi trường thật qua 100 paired seeds
rewards, successes = [], []
for ep in range(100):
    state, _ = env.reset(seed=42 + ep)
    total_reward, steps = 0.0, 0
    terminated = truncated = False

    while not (terminated or truncated):
        state_id = discretize(state)
        action = int(policy[state_id])
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        steps += 1

    rewards.append(total_reward)
    is_win = (steps >= 500) if env_name == "CartPole-v1" else terminated
    successes.append(is_win)

mean_reward = float(np.mean(rewards))
success_rate = float(np.mean(successes))"""


# ---------------------------------------------------------------------------
# Biểu đồ trực quan cho từng module
# ---------------------------------------------------------------------------


def _plot_m01(runs: dict[str, Any]) -> str:
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.8), gridspec_kw={"height_ratios": [4, 2.2], "hspace": 0.45})

    def bar(ax, x0, x1, y, h, fc, ec, ls="-"):
        ax.add_patch(
            FancyBboxPatch(
                (x0, y - h / 2), x1 - x0, h,
                boxstyle="round,pad=0.0,rounding_size=0.02",
                facecolor=fc, edgecolor=ec, linewidth=1.2, linestyle=ls, zorder=2,
            )
        )

    cp = runs["CartPole-v1"].info
    cp_rows = [
        ("Vị trí xe (x)", float(cp.observation_low[0]), float(cp.observation_high[0]), 2.4),
        ("Vận tốc xe (x')", float(cp.observation_low[1]), float(cp.observation_high[1]), None),
        ("Góc thanh (θ)", float(cp.observation_low[2]), float(cp.observation_high[2]), 0.2095),
        ("Vận tốc góc (θ')", float(cp.observation_low[3]), float(cp.observation_high[3]), None),
    ]
    ax0 = axes[0]
    ax0.set_xlim(-1.25, 1.25)
    ax0.set_ylim(-0.6, 3.6)
    ax0.set_yticks([3, 2, 1, 0])
    ax0.set_yticklabels([r[0] for r in cp_rows], fontsize=9.5)
    ax0.set_xticks([])
    for s in ("top", "right", "bottom"):
        ax0.spines[s].set_visible(False)
    for i, (_, lo, hi, term) in enumerate(cp_rows):
        y = 3 - i
        if np.isfinite(lo) and np.isfinite(hi):
            bar(ax0, -0.95, 0.95, y, 0.45, "#dbeafe", "#3b82f6")
            ax0.text(-0.98, y, f"{lo:.3g}", ha="right", va="center", fontsize=8.5, color="#1e3a8a")
            ax0.text(0.98, y, f"+{hi:.3g}", ha="left", va="center", fontsize=8.5, color="#1e3a8a")
            if term is not None:
                r = 0.95 * (term / hi)
                bar(ax0, -r, r, y, 0.45, "#0d9488", "#0f766e")
                ax0.text(0, y, f"Vùng an toàn [{-term:g}, +{term:g}]", ha="center", va="center", fontsize=8.3, color="white", fontweight="bold", zorder=4)
        else:
            bar(ax0, -0.9, 0.9, y, 0.42, "#f1f5f9", "#64748b", ls="--")
            ax0.text(-0.96, y, "-∞", ha="right", va="center", fontsize=10, fontweight="bold", color="#475569")
            ax0.text(0.96, y, "+∞", ha="left", va="center", fontsize=10, fontweight="bold", color="#475569")
            ax0.text(0, y, "Không giới hạn (M03 cần cắt biên)", ha="center", va="center", fontsize=8.5, style="italic", color="#475569", zorder=4)
    ax0.set_title("CartPole-v1: 4 chiều liên tục (2 chiều vận tốc vô hạn)", loc="left", fontsize=10, fontweight="bold", color="#0f172a")

    mc = runs["MountainCar-v0"].info
    mc_rows = [
        ("Vị trí xe (x)", float(mc.observation_low[0]), float(mc.observation_high[0]), 0.5),
        ("Vận tốc xe (v)", float(mc.observation_low[1]), float(mc.observation_high[1]), None),
    ]
    ax1 = axes[1]
    ax1.set_xlim(-1.25, 1.25)
    ax1.set_ylim(-0.6, 1.6)
    ax1.set_yticks([1, 0])
    ax1.set_yticklabels([r[0] for r in mc_rows], fontsize=9.5)
    ax1.set_xticks([])
    for s in ("top", "right", "bottom"):
        ax1.spines[s].set_visible(False)
    for i, (_, lo, hi, goal) in enumerate(mc_rows):
        y = 1 - i
        bar(ax1, -0.95, 0.95, y, 0.46, "#dbeafe", "#3b82f6")
        ax1.text(-0.98, y, f"{lo:g}", ha="right", va="center", fontsize=8.5, color="#1e3a8a")
        ax1.text(0.98, y, f"+{hi:g}", ha="left", va="center", fontsize=8.5, color="#1e3a8a")
        if goal is not None:
            gx = -0.95 + 1.9 * (goal - lo) / (hi - lo)
            bar(ax1, gx, 0.95, y, 0.46, "#16a34a", "#15803d")
            ax1.text((gx + 0.95) / 2, y, "Đích", ha="center", va="center", fontsize=8, color="white", fontweight="bold", zorder=4)
            ax1.text((-0.95 + gx) / 2, y, f"Di chuyển [{lo:g}, {goal:g})", ha="center", va="center", fontsize=8.5, color="#1e3a8a", zorder=4)
        else:
            ax1.text(0, y, f"Biên vận tốc hữu hạn [{lo:g}, +{hi:g}]", ha="center", va="center", fontsize=8.5, color="#1e3a8a", zorder=4)
    ax1.set_title("MountainCar-v0: 2 chiều liên tục đều hữu hạn", loc="left", fontsize=10, fontweight="bold", color="#0f172a")
    return _fig_to_uri(fig)


def _plot_m02(runs: dict[str, Any]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    colors = {"CartPole-v1": "#2563eb", "MountainCar-v0": "#ea580c"}
    for ax, (name, run) in zip(axes, runs.items()):
        r = run.random_stats.episode_rewards
        eps = np.arange(1, len(r) + 1)
        ax.plot(eps, r, alpha=0.3, color=colors[name], linewidth=1.0, label="Episode Reward")
        ax.plot(eps, _moving_avg(r, 10), color=colors[name], linewidth=2.0, label="Trung bình trượt (10 ep)")
        ax.axhline(run.random_stats.mean_reward, color="#0f172a", ls="--", lw=1.2, label=f"Mean = {run.random_stats.mean_reward:.2f}")
        ax.set_title(f"{name}: Random Agent ({len(r)} episodes)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Tổng phần thưởng")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return _fig_to_uri(fig)


def _plot_m03(runs: dict[str, Any]) -> str:
    fig = plt.figure(figsize=(11.5, 5.4))
    gs = fig.add_gridspec(2, 4, hspace=0.52, wspace=0.28)

    cp = runs["CartPole-v1"]
    cp_labels = ["Vị trí x", "Vận tốc x'", "Góc θ (rad)", "Vận tốc góc θ'"]
    for d in range(4):
        ax = fig.add_subplot(gs[0, d])
        vals = cp.sample_states[:, d]
        lo, hi, nb = float(cp.discretizer.low[d]), float(cp.discretizer.high[d]), int(cp.discretizer.bins[d])
        p_lo, p_hi = np.percentile(vals, [0.5, 99.5])
        ax.hist(vals, bins=35, range=(min(p_lo, lo), max(p_hi, hi)), color="#3b82f6", alpha=0.6)
        ax.axvspan(lo, hi, color="#f59e0b", alpha=0.14)
        for edge in np.linspace(lo, hi, nb + 1):
            ax.axvline(edge, color="#d97706", ls=":", lw=0.9)
        ax.set_title(f"CartPole: {cp_labels[d]}\n[{lo:g}, {hi:g}], {nb} bins", fontsize=8.8)
        ax.grid(alpha=0.2)

    mc = runs["MountainCar-v0"]
    mc_labels = ["Vị trí xe x", "Vận tốc xe v"]
    for d, sl in enumerate((slice(0, 2), slice(2, 4))):
        ax = fig.add_subplot(gs[1, sl])
        vals = mc.sample_states[:, d]
        lo, hi, nb = float(mc.discretizer.low[d]), float(mc.discretizer.high[d]), int(mc.discretizer.bins[d])
        ax.hist(vals, bins=40, range=(lo, hi), color="#10b981", alpha=0.6)
        for edge in np.linspace(lo, hi, nb + 1):
            ax.axvline(edge, color="#d97706", ls=":", lw=0.8)
        if d == 0:
            ax.axvline(0.5, color="#dc2626", ls="--", lw=1.4, label="Đích (x = 0.5)")
            ax.legend(fontsize=8)
        ax.set_title(f"MountainCar: {mc_labels[d]}, [{lo:g}, {hi:g}], {nb} bins", fontsize=9)
        ax.grid(alpha=0.2)
    return _fig_to_uri(fig)


def _plot_m04(runs: dict[str, Any]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))

    names = list(runs.keys())
    cov_s = [float((runs[n].mdp.visits.sum(axis=1) > 0).mean() * 100) for n in names]
    cov_sa = [float((runs[n].mdp.visits > 0).mean() * 100) for n in names]
    x = np.arange(len(names))
    w = 0.34
    axes[0].bar(x - w / 2, cov_s, w, label="Độ phủ trạng thái (%)", color="#2563eb")
    axes[0].bar(x + w / 2, cov_sa, w, label="Độ phủ cặp (s, a) (%)", color="#0d9488")
    for i, (vs, vsa) in enumerate(zip(cov_s, cov_sa)):
        axes[0].text(i - w / 2, vs + 1.5, f"{vs:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
        axes[0].text(i + w / 2, vsa + 1.5, f"{vsa:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Tỷ lệ đã quan sát (%)")
    axes[0].set_title("Độ phủ trạng thái và cặp (s, a)", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    colors = {"CartPole-v1": "#2563eb", "MountainCar-v0": "#10b981"}
    for name in names:
        v = runs[name].mdp.visits
        obs = v[v > 0]
        axes[1].hist(np.log10(obs), bins=25, alpha=0.55, color=colors[name], label=f"{name} (trung vị = {int(np.median(obs))})")
    axes[1].set_xlabel("log10(Số lần gặp cặp (s, a))")
    axes[1].set_ylabel("Số cặp (s, a)")
    axes[1].set_title("Phân bố mật độ mẫu visits[s, a] > 0", fontsize=10, fontweight="bold")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return _fig_to_uri(fig)


def _plot_m05_convergence(runs: dict[str, Any]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (name, run) in zip(axes, runs.items()):
        vi_d = np.maximum(np.asarray(run.vi_result.deltas, dtype=np.float64), 1e-16)
        pi_d = np.maximum(np.asarray(run.pi_result.deltas, dtype=np.float64), 1e-16)
        ax.semilogy(np.arange(1, vi_d.size + 1), vi_d, lw=2.0, color="#2563eb", label=f"Value Iteration ({vi_d.size} sweeps)")
        ax.semilogy(np.arange(1, pi_d.size + 1), pi_d, lw=2.0, marker="o", ms=5, color="#ea580c", label=f"Policy Iteration ({pi_d.size} vòng ngoài)")
        ax.axhline(1e-6, color="#334155", ls=":", lw=1.2, label="θ = 1e-6")
        ax.set_title(f"{name}: Đường hội tụ sai số Bellman", fontsize=10, fontweight="bold")
        ax.set_xlabel("Vòng lặp")
        ax.set_ylabel("Sai số Δ (log)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return _fig_to_uri(fig)


def _plot_m05_heatmaps(runs: dict[str, Any]) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))

    cp = runs["CartPole-v1"]
    seen = cp.mdp.active_states
    _, n_xdot, n_th, n_thd = (int(b) for b in cp.discretizer.bins)
    seen_3d = seen.reshape(1, n_xdot, n_th, n_thd)[0]
    V_3d = np.where(seen_3d, cp.vi_result.V.reshape(1, n_xdot, n_th, n_thd)[0], np.nan)
    pol_3d = np.where(seen_3d, cp.vi_result.policy.reshape(1, n_xdot, n_th, n_thd)[0], -1)
    counts = seen_3d.sum(axis=0)
    V_mean = np.divide(np.where(seen_3d, V_3d, 0.0).sum(axis=0), counts, out=np.full(counts.shape, np.nan), where=counts > 0)
    best_xd = int(np.argmax(seen_3d.sum(axis=(1, 2))))
    ext_cp = [cp.discretizer.low[2], cp.discretizer.high[2], cp.discretizer.low[3], cp.discretizer.high[3]]

    cmap_cp = plt.get_cmap("plasma").copy()
    cmap_cp.set_bad("#e2e8f0")
    im0 = axes[0, 0].imshow(V_mean.T, origin="lower", aspect="auto", extent=ext_cp, cmap=cmap_cp)
    axes[0, 0].set(title="CartPole-v1: Trung bình V*(θ, θ')", xlabel="Góc θ (rad)", ylabel="Vận tốc góc θ' (rad/s)")
    fig.colorbar(im0, ax=axes[0, 0], label="V*(s)")

    im1 = axes[0, 1].imshow(pol_3d[best_xd].T, origin="lower", aspect="auto", extent=ext_cp, cmap=ListedColormap(["#e2e8f0", "#2563eb", "#f97316"]), vmin=-1.5, vmax=1.5)
    axes[0, 1].set(title="CartPole-v1: Chính sách tối ưu π*(θ, θ')", xlabel="Góc θ (rad)", ylabel="Vận tốc góc θ' (rad/s)")
    cb1 = fig.colorbar(im1, ax=axes[0, 1], ticks=[-1, 0, 1])
    cb1.ax.set_yticklabels(["Chưa gặp", "0: Trái", "1: Phải"])

    mc = runs["MountainCar-v0"]
    seen_mc = mc.mdp.active_states
    bins_mc = tuple(int(b) for b in mc.discretizer.bins)
    V_mc = np.where(seen_mc, mc.vi_result.V, np.nan).reshape(bins_mc)
    pol_mc = np.where(seen_mc, mc.vi_result.policy, -1).reshape(bins_mc)
    ext_mc = [mc.discretizer.low[0], mc.discretizer.high[0], mc.discretizer.low[1], mc.discretizer.high[1]]

    cmap_mc = plt.get_cmap("viridis").copy()
    cmap_mc.set_bad("#e2e8f0")
    im2 = axes[1, 0].imshow(V_mc.T, origin="lower", aspect="auto", extent=ext_mc, cmap=cmap_mc)
    axes[1, 0].axvline(0.5, color="#dc2626", ls="--", lw=1.2)
    axes[1, 0].set(title="MountainCar-v0: Hàm giá trị V*(x, v)", xlabel="Vị trí x", ylabel="Vận tốc v")
    fig.colorbar(im2, ax=axes[1, 0], label="V*(s)")

    im3 = axes[1, 1].imshow(pol_mc.T, origin="lower", aspect="auto", extent=ext_mc, cmap=ListedColormap(["#e2e8f0", "#2563eb", "#eab308", "#16a34a"]), vmin=-1.5, vmax=2.5)
    axes[1, 1].axvline(0.5, color="#dc2626", ls="--", lw=1.2)
    axes[1, 1].axhline(0.0, color="#0f172a", ls=":", lw=1.0)
    axes[1, 1].set(title="MountainCar-v0: Chính sách tối ưu π*(x, v)", xlabel="Vị trí x", ylabel="Vận tốc v")
    cb3 = fig.colorbar(im3, ax=axes[1, 1], ticks=[-1, 0, 1, 2])
    cb3.ax.set_yticklabels(["Chưa gặp", "0: Trái", "1: Trôi", "2: Phải"])

    fig.tight_layout()
    return _fig_to_uri(fig)


def _plot_m06(runs: dict[str, Any]) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    palette = {"Random Agent": "#94a3b8", "Value Iteration": "#2563eb", "Policy Iteration": "#0d9488"}

    for row, (env_name, run) in enumerate(runs.items()):
        agents = list(run.eval_results.keys())
        means = [run.eval_results[a].mean_reward for a in agents]
        sems = [run.eval_results[a].std_reward / np.sqrt(len(run.eval_results[a].episode_rewards)) for a in agents]
        succ = [run.eval_results[a].success_rate * 100 for a in agents]

        ax_bar = axes[row, 0]
        bars = ax_bar.bar(agents, means, yerr=sems, capsize=4, color=[palette[a] for a in agents])
        ax_bar.margins(y=0.22)
        span = max(abs(max(means, default=1.0) - min(means, default=0.0)), max(abs(m) for m in means), 1.0)
        for b, m, sem, s in zip(bars, means, sems, succ):
            y_pos = m + sem + 0.04 * span if m >= 0 else m - sem - 0.04 * span
            ax_bar.text(
                b.get_x() + b.get_width() / 2,
                y_pos,
                f"{m:.1f}\n({s:.0f}%)",
                ha="center",
                va="bottom" if m >= 0 else "top",
                fontsize=8.3,
                fontweight="bold",
            )
        ax_bar.set_title(f"{env_name}: Phần thưởng trung bình và tỷ lệ thành công", fontsize=9.8, fontweight="bold")
        ax_bar.set_ylabel("Phần thưởng trung bình")
        ax_bar.grid(axis="y", alpha=0.25)

        ax_line = axes[row, 1]
        for a in agents:
            r = run.eval_results[a].episode_rewards
            eps = np.arange(1, len(r) + 1)
            ax_line.plot(eps, _moving_avg(r, 10), lw=2.0, color=palette[a], label=f"{a} ({run.eval_results[a].mean_reward:.1f})")
        ax_line.set_title(f"{env_name}: Phần thưởng trung bình trượt (100 paired seeds)", fontsize=9.8, fontweight="bold")
        ax_line.set_xlabel("Episode")
        ax_line.set_ylabel("Phần thưởng (TB10)")
        ax_line.grid(alpha=0.25)
        ax_line.legend(fontsize=8)

    fig.tight_layout()
    return _fig_to_uri(fig)


# ---------------------------------------------------------------------------
# Tạo file HTML độc lập
# ---------------------------------------------------------------------------


_CSS = """
:root { --bg:#f8fafc; --card:#ffffff; --text:#0f172a; --muted:#475569; --border:#e2e8f0; --primary:#2563eb; --accent:#0d9488; }
* { box-sizing:border-box; }
body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.65; }
nav { position:sticky; top:0; z-index:20; background:#0f172a; color:#f8fafc; padding:12px 24px; display:flex; flex-wrap:wrap; gap:14px; align-items:center; box-shadow:0 2px 10px rgba(0,0,0,.15); }
nav .brand { font-weight:700; margin-right:auto; color:#38bdf8; }
nav a { color:#cbd5e1; text-decoration:none; font-size:.9rem; font-weight:500; }
nav a:hover { color:#fff; }
main { max-width:1120px; margin:0 auto; padding:28px 20px 64px; }
section { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:26px 28px; margin-bottom:26px; box-shadow:0 1px 4px rgba(15,23,42,.04); }
h1 { margin:0 0 10px; font-size:1.8rem; }
h2 { margin:0 0 14px; font-size:1.3rem; color:#0f172a; border-bottom:2px solid #e2e8f0; padding-bottom:8px; }
h3 { margin:20px 0 8px; font-size:1.03rem; color:#1e293b; }
p.meta { color:var(--muted); font-size:.88rem; margin:0 0 16px; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:14px; margin-top:18px; }
.kpi { background:#f1f5f9; border-left:4px solid var(--primary); border-radius:10px; padding:14px 16px; }
.kpi.teal { border-left-color:var(--accent); }
.kpi .label { font-size:.8rem; color:var(--muted); text-transform:uppercase; letter-spacing:.03em; }
.kpi .val { font-size:1.4rem; font-weight:700; margin-top:4px; }
.kpi .sub { font-size:.82rem; color:var(--muted); }
.badge { display:inline-block; padding:2px 9px; border-radius:999px; font-size:.76rem; font-weight:600; background:#dbeafe; color:#1d4ed8; margin-bottom:4px; }
.badge.out { background:#ccfbf1; color:#0f766e; }
.io-grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin:12px 0 14px; }
.io-box { background:#f8fafc; border:1px solid var(--border); border-radius:10px; padding:12px 15px; font-size:.92rem; }
.io-box code, p code, li code { background:#e2e8f0; padding:1px 5px; border-radius:4px; font-size:.86rem; }
.sample { background:#fefce8; border:1px solid #fde68a; border-radius:8px; padding:10px 14px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.82rem; overflow-x:auto; margin-top:8px; white-space:pre; }
table { width:100%; border-collapse:collapse; margin:12px 0 16px; font-size:.9rem; }
th, td { border:1px solid var(--border); padding:9px 11px; text-align:left; }
th { background:#f1f5f9; font-weight:600; }
figure { margin:14px 0; text-align:center; }
figure img { max-width:100%; border:1px solid var(--border); border-radius:10px; }
figcaption { font-size:.84rem; color:var(--muted); margin-top:6px; }
pre { background:#0f172a; color:#e2e8f0; padding:16px 18px; border-radius:10px; overflow-x:auto; font-size:.83rem; line-height:1.5; margin:10px 0 0; }
.pipeline-flow { display:flex; flex-wrap:wrap; align-items:center; justify-content:center; gap:8px; margin:18px 0; }
.node { background:#eff6ff; border:1.5px solid #3b82f6; border-radius:10px; padding:10px 14px; text-align:center; min-width:130px; }
.node b { display:block; color:#1d4ed8; font-size:.9rem; }
.node span { font-size:.78rem; color:var(--muted); }
.arrow { font-size:1.25rem; color:#64748b; font-weight:700; }
@media (max-width:720px) { .io-grid { grid-template-columns:1fr; } }
"""


class HTMLReportBuilder:
    """Sinh 1 file report.html độc lập: Tổng quan -> Pipeline -> Chi tiết M01-M06 -> Kết luận."""

    def __init__(self, runs: dict[str, Any]) -> None:
        self.runs = runs

    def _module_block(
        self,
        anchor: str,
        title: str,
        idea: str,
        visual_html: str,
        input_desc: str,
        output_desc: str,
        sample_io: str,
        snippet: str,
    ) -> str:
        return f"""
<section id="{anchor}">
  <h2>{title}</h2>
  <h3>Ý tưởng</h3>
  <p>{idea}</p>
  <h3>Trực quan cách làm và kết quả</h3>
  {visual_html}
  <h3>Input và Output</h3>
  <div class="io-grid">
    <div class="io-box"><span class="badge">INPUT</span><br>{input_desc}</div>
    <div class="io-box"><span class="badge out">OUTPUT</span><br>{output_desc}</div>
  </div>
  <div class="sample">{html.escape(sample_io)}</div>
  <h3>Source code minh họa</h3>
  <pre><code>{html.escape(snippet)}</code></pre>
</section>
"""

    def build(self, output_path: str | Path = "results/report.html") -> Path:
        cp = self.runs["CartPole-v1"]
        mc = self.runs["MountainCar-v0"]

        img_m01 = _plot_m01(self.runs)
        img_m02 = _plot_m02(self.runs)
        img_m03 = _plot_m03(self.runs)
        img_m04 = _plot_m04(self.runs)
        img_m05_conv = _plot_m05_convergence(self.runs)
        img_m05_map = _plot_m05_heatmaps(self.runs)
        img_m06 = _plot_m06(self.runs)

        cp_rand = cp.eval_results["Random Agent"]
        cp_vi = cp.eval_results["Value Iteration"]
        mc_rand = mc.eval_results["Random Agent"]
        mc_vi = mc.eval_results["Value Iteration"]
        cp_gain = cp_vi.mean_reward / max(cp_rand.mean_reward, 1e-9)

        mc_vi_vmax = float(mc.vi_result.V[mc.mdp.active_states].max()) if mc.mdp.active_states.any() else 0.0
        mc_pi_vmax = float(mc.pi_result.V[mc.mdp.active_states].max()) if mc.mdp.active_states.any() else 0.0

        # --- Phần 1: Tổng quan ---
        overview_html = f"""
<section id="overview">
  <h1>Báo cáo thực hành Reinforcement Learning Fundamentals</h1>
  <p class="meta">Thời điểm xuất báo cáo: {datetime.now().strftime("%Y-%m-%d %H:%M")}</p>

  <h3>Bài toán</h3>
  <p>
    Dự án giải hai bài toán điều khiển liên tục từ thư viện Gymnasium là <code>CartPole-v1</code> và <code>MountainCar-v0</code>.
    Ở <code>CartPole-v1</code>, tác nhân đẩy xe trượt sang trái hoặc sang phải để giữ thanh thẳng đứng lâu nhất có thể trong tối đa 500 bước.
    Ở <code>MountainCar-v0</code>, tác nhân điều khiển xe lấy đà qua lại giữa hai sườn dốc để vượt lên đỉnh bên phải trong tối đa 200 bước.
  </p>

  <h3>Vấn đề và cách làm</h3>
  <p>
    Hai thuật toán quy hoạch động (Dynamic Programming) dạng bảng là Value Iteration và Policy Iteration cần không gian trạng thái hữu hạn cùng ma trận xác suất chuyển trạng thái <code>P</code> và hàm phần thưởng <code>R</code> biết trước.
    Cả hai môi trường trên lại có trạng thái liên tục và không công bố sẵn bảng <code>P</code>, <code>R</code>.
  </p>
  <p>
    Để giải quyết, hệ thống thực hiện theo trình tự sáu bước: khảo sát đặc trưng môi trường (M01), dùng Random Agent lấy mốc so sánh và thu thập mẫu tương tác (M02), chia lưới rời rạc hóa trạng thái thành các chỉ số nguyên (M03), ước lượng mô hình MDP bằng phương pháp hợp lý cực đại MLE từ tần suất mẫu (M04), chạy Value Iteration và Policy Iteration trên mô hình MDP ước lượng (M05), rồi đưa chính sách học được quay lại chạy trên môi trường liên tục thật để đo hiệu quả (M06).
  </p>

  <div class="kpis">
    <div class="kpi">
      <div class="label">CartPole-v1 (DP so với Random)</div>
      <div class="val">{cp_vi.mean_reward:.1f} vs {cp_rand.mean_reward:.1f}</div>
      <div class="sub">Gấp {cp_gain:.1f} lần, đạt 500 bước ở {cp_vi.success_rate*100:.0f}% số lượt</div>
    </div>
    <div class="kpi teal">
      <div class="label">MountainCar-v0 (DP so với Random)</div>
      <div class="val">{mc_vi.mean_reward:.1f} vs {mc_rand.mean_reward:.1f}</div>
      <div class="sub">Tỷ lệ lên đỉnh đạt {mc_vi.success_rate*100:.0f}% (Random đạt 0%)</div>
    </div>
    <div class="kpi">
      <div class="label">Độ khớp chính sách VI và PI</div>
      <div class="val">{_policy_match_pct(cp):.0f}% / {_policy_match_pct(mc):.0f}%</div>
      <div class="sub">Trên các trạng thái có dữ liệu (CartPole / MountainCar)</div>
    </div>
    <div class="kpi teal">
      <div class="label">Số trạng thái sau rời rạc hóa</div>
      <div class="val">{cp.discretizer.n_states} / {mc.discretizer.n_states}</div>
      <div class="sub">CartPole (4 chiều) / MountainCar (2 chiều)</div>
    </div>
  </div>
</section>
"""

        # --- Phần 2: Pipeline ---
        pipeline_html = """
<section id="pipeline">
  <h2>Pipeline xử lý dữ liệu</h2>
  <p>Sáu module được tổ chức thành các class độc lập với đầu vào và đầu ra cố định, truyền dữ liệu tuần tự từ môi trường đến bước đánh giá cuối cùng.</p>
  <div class="pipeline-flow">
    <div class="node"><b>M01</b><span>Environment</span></div><div class="arrow">→</div>
    <div class="node"><b>M02</b><span>RandomAgent</span></div><div class="arrow">→</div>
    <div class="node"><b>M03</b><span>StateDiscretizer</span></div><div class="arrow">→</div>
    <div class="node"><b>M04</b><span>MDPModel</span></div><div class="arrow">→</div>
    <div class="node"><b>M05</b><span>VI và PI</span></div><div class="arrow">→</div>
    <div class="node"><b>M06</b><span>PolicyEvaluator</span></div>
  </div>
  <table>
    <thead><tr><th>Module</th><th>Class</th><th>Đầu vào</th><th>Đầu ra</th></tr></thead>
    <tbody>
      <tr><td>M01</td><td><code>Environment</code></td><td>Tên môi trường <code>env_name</code></td><td>Đối tượng tương tác và <code>EnvInfo</code></td></tr>
      <tr><td>M02</td><td><code>RandomAgent</code></td><td><code>Environment</code></td><td><code>AgentStats</code> và danh sách <code>Transition</code> liên tục</td></tr>
      <tr><td>M03</td><td><code>StateDiscretizer</code></td><td><code>(low, high, bins)</code> và <code>Transition</code> liên tục</td><td><code>state_id</code> nguyên và danh sách <code>Transition</code> rời rạc</td></tr>
      <tr><td>M04</td><td><code>MDPModel</code></td><td>Danh sách <code>Transition</code> rời rạc, <code>n_states</code>, <code>n_actions</code></td><td><code>EstimatedMDP</code> (<code>P</code>, <code>R</code>, <code>P_continue</code>, <code>visits</code>)</td></tr>
      <tr><td>M05</td><td><code>ValueIteration</code>, <code>PolicyIteration</code></td><td><code>EstimatedMDP</code>, <code>gamma</code>, <code>theta</code></td><td><code>DPResult</code> (<code>V</code>, <code>policy</code>, lịch sử sai số)</td></tr>
      <tr><td>M06</td><td><code>PolicyEvaluator</code></td><td><code>Environment</code>, <code>StateDiscretizer</code>, <code>DPResult</code></td><td><code>dict[str, EvalResult]</code> trên 100 paired seeds</td></tr>
    </tbody>
  </table>
</section>
"""

        # --- Phần 3: Chi tiết từng module ---
        m01_visual = f"""
<table>
  <thead><tr><th>Môi trường</th><th>Số chiều trạng thái</th><th>Số hành động</th><th>Quy tắc phần thưởng</th><th>Điều kiện terminated</th><th>Giới hạn bước</th></tr></thead>
  <tbody>
    <tr><td>CartPole-v1</td><td>{cp.info.observation_shape} liên tục</td><td>{cp.info.n_actions}</td><td>{cp.info.reward}</td><td>{cp.info.termination}</td><td>{cp.info.max_steps}</td></tr>
    <tr><td>MountainCar-v0</td><td>{mc.info.observation_shape} liên tục</td><td>{mc.info.n_actions}</td><td>{mc.info.reward}</td><td>{mc.info.termination}</td><td>{mc.info.max_steps}</td></tr>
  </tbody>
</table>
<figure><img src="{img_m01}" alt="Giới hạn không gian trạng thái"><figcaption>Giới hạn không gian trạng thái và ngưỡng kết thúc vật lý của CartPole-v1 và MountainCar-v0.</figcaption></figure>
"""
        m01_html = self._module_block(
            anchor="m01",
            title="M01: Khám phá môi trường",
            idea="Giai đoạn này khởi tạo hai môi trường từ Gymnasium và kiểm tra các thông số nền tảng: số chiều trạng thái, biên trên dưới của từng chiều, tập hành động, quy tắc thưởng và điều kiện dừng. Kết quả khảo sát giúp nhận ra hai điểm cần xử lý ở các bước sau: CartPole có hai chiều vận tốc không giới hạn nên phải tự cắt biên khi chia lưới, đồng thời cần tách bạch cờ terminated (kết thúc do vật lý bài toán) với cờ truncated (dừng do hết giới hạn bước).",
            visual_html=m01_visual,
            input_desc="Tên môi trường <code>env_name</code> (<code>'CartPole-v1'</code> hoặc <code>'MountainCar-v0'</code>).",
            output_desc="Đối tượng tương tác <code>Environment</code> và bản ghi thông tin <code>EnvInfo</code>.",
            sample_io=f"EnvInfo(env_id='{cp.info.env_id}', observation_shape={cp.info.observation_shape}, n_actions={cp.info.n_actions}, max_steps={cp.info.max_steps})",
            snippet=_SNIPPET_M01,
        )

        m02_visual = f"""
<table>
  <thead><tr><th>Môi trường</th><th>Số episodes</th><th>Trung bình</th><th>Độ lệch chuẩn</th><th>Min / Max</th><th>Tỷ lệ thành công</th><th>Số mẫu thu thập</th></tr></thead>
  <tbody>
    <tr><td>CartPole-v1</td><td>{len(cp.random_stats.episode_rewards)}</td><td>{cp.random_stats.mean_reward:.2f}</td><td>{cp.random_stats.std_reward:.2f}</td><td>{cp.random_stats.min_reward:.1f} / {cp.random_stats.max_reward:.1f}</td><td>{cp.random_stats.success_rate*100:.0f}%</td><td>{cp.n_samples:,} (action_repeat={cp.action_repeat})</td></tr>
    <tr><td>MountainCar-v0</td><td>{len(mc.random_stats.episode_rewards)}</td><td>{mc.random_stats.mean_reward:.2f}</td><td>{mc.random_stats.std_reward:.2f}</td><td>{mc.random_stats.min_reward:.1f} / {mc.random_stats.max_reward:.1f}</td><td>{mc.random_stats.success_rate*100:.0f}%</td><td>{mc.n_samples:,} (action_repeat={mc.action_repeat})</td></tr>
  </tbody>
</table>
<figure><img src="{img_m02}" alt="Kết quả Random Agent"><figcaption>Phần thưởng theo từng episode của Random Agent trên 100 lượt chạy ở hai môi trường.</figcaption></figure>
"""
        st0 = cp.sample_transition_cont
        m02_html = self._module_block(
            anchor="m02",
            title="M02: Random Agent và thu thập dữ liệu",
            idea="Giai đoạn này cho tác nhân chọn hành động ngẫu nhiên đều trên tập hành động để thực hiện hai việc. Thứ nhất là chạy 100 lượt trên mỗi môi trường để ghi nhận mức điểm cơ sở (baseline) khi chưa áp dụng thuật toán học. Thứ hai là ghi lại hàng trăm nghìn bước tương tác (trạng thái, hành động, phần thưởng, trạng thái kế tiếp, cờ kết thúc) làm dữ liệu đầu vào cho việc ước lượng MDP. Trên MountainCar, hành động ngẫu nhiên đổi liên tục từng bước chỉ làm xe rung quanh đáy thung lũng và không chạm đích lần nào, nên khi thu mẫu ta giữ mỗi hành động tối đa 15 bước nhưng vẫn ghi riêng từng transition 1 bước.",
            visual_html=m02_visual,
            input_desc="Đối tượng <code>Environment</code> từ M01 cùng số lượt đánh giá và số bước thu mẫu.",
            output_desc="Thống kê baseline <code>AgentStats</code> và danh sách <code>Transition</code> liên tục đưa sang M03.",
            sample_io=f"Transition(state={np.round(st0.state, 3).tolist()}, action={st0.action}, reward={st0.reward}, next_state={np.round(st0.next_state, 3).tolist()}, terminated={st0.terminated}, truncated={st0.truncated})",
            snippet=_SNIPPET_M02,
        )

        m03_visual = f"""
<table>
  <thead><tr><th>Môi trường</th><th>Khoảng cắt [low, high]</th><th>Số bin từng chiều</th><th>Tổng số trạng thái |S|</th><th>Bộ nhớ mảng P</th></tr></thead>
  <tbody>
    <tr><td>CartPole-v1</td><td><code>{tuple(round(x, 4) for x in cp.discretizer.low.tolist())}</code> đến <code>{tuple(round(x, 4) for x in cp.discretizer.high.tolist())}</code></td><td><code>{tuple(int(b) for b in cp.discretizer.bins)}</code></td><td>{cp.discretizer.n_states}</td><td>{cp.mdp.P.nbytes/1e6:.2f} MB</td></tr>
    <tr><td>MountainCar-v0</td><td><code>{tuple(round(x, 4) for x in mc.discretizer.low.tolist())}</code> đến <code>{tuple(round(x, 4) for x in mc.discretizer.high.tolist())}</code></td><td><code>{tuple(int(b) for b in mc.discretizer.bins)}</code></td><td>{mc.discretizer.n_states}</td><td>{mc.mdp.P.nbytes/1e6:.2f} MB</td></tr>
  </tbody>
</table>
<figure><img src="{img_m03}" alt="Rời rạc hóa trạng thái"><figcaption>Phân bố giá trị liên tục thực tế và các đường chia bin đều trên từng chiều trạng thái.</figcaption></figure>
"""
        dt0 = cp.sample_transition_disc
        m03_html = self._module_block(
            anchor="m03",
            title="M03: Rời rạc hóa trạng thái",
            idea="Giai đoạn này biến vector trạng thái liên tục thành một chỉ số nguyên duy nhất để có thể lưu bảng xác suất chuyển và bảng giá trị. Mỗi chiều trạng thái được cắt về khoảng hữu hạn [low, high], chia thành các ô có độ rộng bằng nhau, gán các giá trị vượt biên vào ô đầu hoặc ô cuối, rồi gộp tọa độ các ô thành một mã số State ID từ 0 đến |S| - 1. Với CartPole, ta dồn độ mịn vào góc thanh và vận tốc góc (10x10 ô) và gộp vị trí xe thành 1 ô để giữ tổng số trạng thái ở mức 400, tránh làm bảng P quá lớn và thưa mẫu.",
            visual_html=m03_visual,
            input_desc="Cấu hình <code>(low, high, bins)</code> và danh sách <code>Transition</code> liên tục từ M02.",
            output_desc="Mã trạng thái <code>state_id</code> kiểu nguyên và danh sách <code>Transition</code> rời rạc cho M04.",
            sample_io=f"State liên tục {np.round(st0.state, 3).tolist()} -> bin={cp.discretizer.bin_indices(st0.state)} -> state_id={dt0.state}\nDiscrete Transition(state={dt0.state}, action={dt0.action}, reward={dt0.reward}, next_state={dt0.next_state}, terminated={dt0.terminated}, truncated={dt0.truncated})",
            snippet=_SNIPPET_M03,
        )

        m04_visual = f"""
<table>
  <thead><tr><th>Môi trường</th><th>Số mẫu</th><th>Kích thước P và P_continue</th><th>Kích thước R và visits</th><th>Độ phủ cặp (s, a)</th><th>Mẫu terminated</th><th>Mẫu truncated</th></tr></thead>
  <tbody>
    <tr><td>CartPole-v1</td><td>{cp.n_samples:,}</td><td><code>{cp.mdp.P.shape}</code></td><td><code>{cp.mdp.R.shape}</code></td><td>{(cp.mdp.visits > 0).mean()*100:.1f}%</td><td>{cp.n_terminated:,}</td><td>{cp.n_truncated:,}</td></tr>
    <tr><td>MountainCar-v0</td><td>{mc.n_samples:,}</td><td><code>{mc.mdp.P.shape}</code></td><td><code>{mc.mdp.R.shape}</code></td><td>{(mc.mdp.visits > 0).mean()*100:.1f}%</td><td>{mc.n_terminated:,}</td><td>{mc.n_truncated:,}</td></tr>
  </tbody>
</table>
<figure><img src="{img_m04}" alt="Độ phủ mô hình MDP"><figcaption>Tỷ lệ trạng thái đã quan sát và phân bố tần suất gặp của các cặp (s, a) trong dữ liệu mẫu.</figcaption></figure>
"""
        m04_html = self._module_block(
            anchor="m04",
            title="M04: Ước lượng mô hình MDP",
            idea="Giai đoạn này dựng mô hình MDP ước lượng từ tập transition rời rạc bằng cách đếm tần suất (MLE). Xác suất chuyển P(s'|s,a) bằng số lần đi từ (s, a) sang s' chia cho tổng số lần gặp (s, a), còn phần thưởng R(s, a) là trung bình phần thưởng tại cặp đó. Do phép clip ở M03 khiến trạng thái đổ thanh ở CartPole rơi trùng vào ô biên với trạng thái chưa đổ, ta tính thêm ma trận P_continue chỉ đếm những bước không có terminated = True. Nhờ vậy, bước kết thúc tự động ngắt giá trị tương lai mà không khóa nhầm cả ô biên, trong khi bước dừng do truncated vẫn giữ nguyên giá trị tương lai.",
            visual_html=m04_visual,
            input_desc="Số trạng thái <code>n_states</code>, số hành động <code>n_actions</code> và danh sách <code>Transition</code> rời rạc từ M03.",
            output_desc="Đối tượng <code>EstimatedMDP</code> chứa các mảng <code>P</code>, <code>R</code>, <code>P_continue</code>, <code>terminal_mask</code> và <code>visits</code>.",
            sample_io=f"EstimatedMDP(P.shape={cp.mdp.P.shape}, R.shape={cp.mdp.R.shape}, active_states={int(cp.mdp.active_states.sum())}/{cp.mdp.n_states}, total_visits={int(cp.mdp.visits.sum()):,})",
            snippet=_SNIPPET_M04,
        )

        m05_visual = f"""
<table>
  <thead><tr><th>Môi trường</th><th>Thuật toán</th><th>Hội tụ</th><th>Vòng lặp chính</th><th>Tổng số sweeps</th><th>Thời gian (giây)</th><th>Max V*(s)</th><th>Khớp chính sách VI và PI</th></tr></thead>
  <tbody>
    <tr><td rowspan="2">CartPole-v1</td><td>Value Iteration</td><td>{cp.vi_result.converged}</td><td>{cp.vi_result.num_iterations:,}</td><td>{cp.vi_result.total_eval_sweeps:,}</td><td>{cp.vi_result.execution_time:.3f}</td><td>{cp.vi_result.V.max():.2f}</td><td rowspan="2">{_policy_match_pct(cp):.1f}%</td></tr>
    <tr><td>Policy Iteration</td><td>{cp.pi_result.converged}</td><td>{cp.pi_result.num_iterations:,}</td><td>{cp.pi_result.total_eval_sweeps:,}</td><td>{cp.pi_result.execution_time:.3f}</td><td>{cp.pi_result.V.max():.2f}</td></tr>
    <tr><td rowspan="2">MountainCar-v0</td><td>Value Iteration</td><td>{mc.vi_result.converged}</td><td>{mc.vi_result.num_iterations:,}</td><td>{mc.vi_result.total_eval_sweeps:,}</td><td>{mc.vi_result.execution_time:.3f}</td><td>{mc_vi_vmax:.2f}</td><td rowspan="2">{_policy_match_pct(mc):.1f}%</td></tr>
    <tr><td>Policy Iteration</td><td>{mc.pi_result.converged}</td><td>{mc.pi_result.num_iterations:,}</td><td>{mc.pi_result.total_eval_sweeps:,}</td><td>{mc.pi_result.execution_time:.3f}</td><td>{mc_pi_vmax:.2f}</td></tr>
  </tbody>
</table>
<figure><img src="{img_m05_conv}" alt="Đường hội tụ DP"><figcaption>Sai số cập nhật lớn nhất qua các vòng lặp của Value Iteration và Policy Iteration (γ = 0.99, θ = 1e-6).</figcaption></figure>
<figure><img src="{img_m05_map}" alt="Hàm giá trị và chính sách tối ưu"><figcaption>Hàm giá trị tối ưu V*(s) và bản đồ chọn hành động π*(s) thu được sau khi hội tụ.</figcaption></figure>
"""
        m05_html = self._module_block(
            anchor="m05",
            title="M05: Value Iteration và Policy Iteration",
            idea="Giai đoạn này tính hàm giá trị tối ưu V* và chính sách hành động π* trên mô hình MDP ước lượng với hệ số chiết khấu gamma = 0.99 và ngưỡng dừng theta = 1e-6. Value Iteration cập nhật thẳng giá trị lớn nhất qua mọi hành động theo phương trình Bellman Optimality cho đến khi độ lệch nhỏ hơn theta. Policy Iteration tách thành hai pha lặp luân phiên: đánh giá giá trị của chính sách hiện tại theo Bellman Expectation rồi cập nhật chính sách tham lam đến khi không còn trạng thái nào đổi hành động. Các cặp (s, a) chưa từng xuất hiện trong mẫu bị che giá trị Q thành âm vô cực để thuật toán không chọn nhầm hành động chưa có dữ liệu.",
            visual_html=m05_visual,
            input_desc="Mô hình <code>EstimatedMDP</code> từ M04 cùng tham số <code>gamma = 0.99</code> và <code>theta = 1e-6</code>.",
            output_desc="Kết quả <code>DPResult</code> gồm mảng <code>V</code>, mảng <code>policy</code>, số vòng lặp, lịch sử sai số và thời gian chạy.",
            sample_io=f"CartPole VI -> V.shape={cp.vi_result.V.shape}, policy.shape={cp.vi_result.policy.shape}, iterations={cp.vi_result.num_iterations}, converged={cp.vi_result.converged}\nCartPole PI -> outer_iters={cp.pi_result.num_iterations}, eval_sweeps={cp.pi_result.total_eval_sweeps}, converged={cp.pi_result.converged}",
            snippet=_SNIPPET_M05,
        )

        m06_rows = []
        for env_name, run in self.runs.items():
            for agent_name, ev in run.eval_results.items():
                m06_rows.append(
                    f"<tr><td>{env_name}</td><td>{agent_name}</td>"
                    f"<td>{ev.mean_reward:.2f} ± {ev.std_reward:.2f}</td>"
                    f"<td>{ev.min_reward:.1f} / {ev.max_reward:.1f}</td>"
                    f"<td>{ev.mean_length:.1f}</td><td>{ev.success_rate*100:.0f}%</td></tr>"
                )
        m06_visual = f"""
<table>
  <thead><tr><th>Môi trường</th><th>Tác nhân / Thuật toán</th><th>Phần thưởng trung bình</th><th>Min / Max</th><th>Số bước trung bình</th><th>Tỷ lệ thành công</th></tr></thead>
  <tbody>{''.join(m06_rows)}</tbody>
</table>
<figure><img src="{img_m06}" alt="So sánh trên môi trường thật"><figcaption>Hiệu suất thực tế của Random Agent, Value Iteration và Policy Iteration qua 100 lượt chạy cùng bộ hạt giống ban đầu.</figcaption></figure>
"""
        m06_html = self._module_block(
            anchor="m06",
            title="M06: Đánh giá và so sánh trên môi trường thật",
            idea="Giai đoạn cuối kiểm chứng chính sách rời rạc trên môi trường Gymnasium liên tục thật thay vì chỉ tin vào điểm số trên mô hình ước lượng. Ở mỗi bước, trạng thái liên tục của môi trường đi qua bộ rời rạc hóa của M03 để lấy State ID rồi tra cứu hành động tương ứng trong bảng policy của M05. Random Agent, Value Iteration và Policy Iteration đều chạy 100 lượt từ đúng 100 trạng thái khởi tạo giống nhau (seed = 42 + episode) để so sánh công bằng phần thưởng trung bình, độ ổn định và tỷ lệ hoàn thành bài toán.",
            visual_html=m06_visual,
            input_desc="<code>Environment</code> (M01), <code>StateDiscretizer</code> (M03) và các kết quả <code>DPResult</code> (M05).",
            output_desc="Bảng kết quả <code>dict[str, EvalResult]</code> gồm phần thưởng từng lượt, trung bình, độ lệch chuẩn và tỷ lệ thành công.",
            sample_io=f"EvalResult(name='Value Iteration', mean_reward={cp_vi.mean_reward:.2f}, std_reward={cp_vi.std_reward:.2f}, success_rate={cp_vi.success_rate:.2f})",
            snippet=_SNIPPET_M06,
        )

        # --- Phần 4: Kết luận ---
        conclusion_html = f"""
<section id="conclusion">
  <h2>Kết luận</h2>
  <p>
    Trên <code>CartPole-v1</code>, hai thuật toán Dynamic Programming nâng phần thưởng trung bình từ {cp_rand.mean_reward:.2f} (Random Agent) lên {cp_vi.mean_reward:.2f}, gấp {cp_gain:.1f} lần, với {cp_vi.success_rate*100:.0f}% số lượt trụ đủ 500 bước.
    Trên <code>MountainCar-v0</code>, tỷ lệ xe lên tới đỉnh tăng từ 0% lên {mc_vi.success_rate*100:.0f}%, kéo phần thưởng trung bình từ {mc_rand.mean_reward:.2f} lên {mc_vi.mean_reward:.2f}.
  </p>
  <ul>
    <li>Value Iteration và Policy Iteration cho ra cùng một chính sách tối ưu trên {_policy_match_pct(cp):.0f}% trạng thái hoạt động của CartPole và {_policy_match_pct(mc):.0f}% của MountainCar. Policy Iteration hội tụ sau {cp.pi_result.num_iterations} vòng ngoài (CartPole) và {mc.pi_result.num_iterations} vòng ngoài (MountainCar).</li>
    <li>Hiệu suất trên môi trường thật chưa đạt 100% do hai nguyên nhân kỹ thuật: sai số rời rạc hóa khi gộp nhiều trạng thái liên tục vào cùng một ô (riêng CartPole gộp vị trí xe thành 1 ô nên xe có thể trôi dần ra biên |x| &gt; 2.4), và độ phủ mẫu hữu hạn khiến các trạng thái chưa từng gặp phải chọn hành động mặc định 0.</li>
    <li>Để cải thiện thêm mà không làm phình kích thước bảng trạng thái, hướng tiếp cận tiếp theo là thay bảng rời rạc bằng các phương pháp xấp xỉ hàm như Tile Coding, Q-Learning, DQN hoặc Policy Gradient.</li>
  </ul>
</section>
"""

        doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Báo cáo thực hành Reinforcement Learning Fundamentals</title>
  <style>{_CSS}</style>
</head>
<body>
  <nav>
    <span class="brand">RL Fundamentals</span>
    <a href="#overview">Tổng quan</a>
    <a href="#pipeline">Pipeline</a>
    <a href="#m01">M01</a>
    <a href="#m02">M02</a>
    <a href="#m03">M03</a>
    <a href="#m04">M04</a>
    <a href="#m05">M05</a>
    <a href="#m06">M06</a>
    <a href="#conclusion">Kết luận</a>
  </nav>
  <main>
    {overview_html}
    {pipeline_html}
    {m01_html}
    {m02_html}
    {m03_html}
    {m04_html}
    {m05_html}
    {m06_html}
    {conclusion_html}
  </main>
</body>
</html>
"""
        out = Path(output_path)
        if not out.is_absolute():
            out = PROJECT_ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(doc, encoding="utf-8")
        return out
