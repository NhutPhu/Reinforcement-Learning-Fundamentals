"""Benchmark helpers for M03: so sánh cấu hình bins (mục 7 của notebook 03)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.discretization.state_discretizer import StateDiscretizer
from src.environment.environment import create_env

SEEDS = [0, 1, 7, 42, 123]
MIN_SAMPLES = 30

CARTPOLE_LOW = (-1.0, -2.0, -0.2095, -2.5)
CARTPOLE_HIGH = (1.0, 2.0, 0.2095, 2.5)
CARTPOLE_CONFIGS: dict[str, dict[str, Any]] = {
    "A (mặc định cũ)": dict(low=(-2.4, -3.0, -0.2095, -3.5), high=(2.4, 3.0, 0.2095, 3.5), bins=(6, 6, 12, 12)),
    "B (thu hẹp)": dict(low=CARTPOLE_LOW, high=CARTPOLE_HIGH, bins=(3, 4, 10, 10)),
    "C (thô)": dict(low=CARTPOLE_LOW, high=CARTPOLE_HIGH, bins=(1, 3, 6, 6)),
    "D (cân bằng 4 chiều)": dict(low=CARTPOLE_LOW, high=CARTPOLE_HIGH, bins=(2, 4, 8, 8)),
    "E (tập trung góc và ω)": dict(low=CARTPOLE_LOW, high=CARTPOLE_HIGH, bins=(1, 4, 10, 10)),
}
MC_LOW, MC_HIGH = (-1.2, -0.07), (0.6, 0.07)
MC_CONFIGS: dict[str, dict[str, Any]] = {
    "Thô": dict(low=MC_LOW, high=MC_HIGH, bins=(9, 7)),
    "Gọn": dict(low=MC_LOW, high=MC_HIGH, bins=(18, 10)),
    "Mặc định cũ": dict(low=MC_LOW, high=MC_HIGH, bins=(18, 14)),
    "Trung bình mịn": dict(low=MC_LOW, high=MC_HIGH, bins=(24, 18)),
    "Mịn": dict(low=MC_LOW, high=MC_HIGH, bins=(36, 28)),
}


def collect_with_action_repeat(env, num_steps: int, action_repeat: int = 1) -> list[dict[str, Any]]:
    """Thu thập transition của Random Agent có giữ action (``k = action_repeat``).

    Theo mô tả ``action_repeat`` của M02 (``M02 sửa và bổ sung.md``), không sửa
    M02: mỗi action ngẫu nhiên được giữ tối đa ``k`` bước liên tiếp, bộ đếm được
    reset khi ``terminated or truncated``, và **mỗi bước vẫn ghi một transition
    đơn 1 bước** (``reward`` của một bước, ``num_steps`` là số bước môi trường).
    ``k = 1`` cho kết quả giống ``collect_transitions`` của M02.
    """
    if num_steps <= 0:
        raise ValueError("num_steps must be greater than 0.")
    if isinstance(action_repeat, bool) or not isinstance(action_repeat, int) or action_repeat <= 0:
        raise ValueError("action_repeat must be a positive integer.")

    transitions: list[dict[str, Any]] = []
    state, _ = env.reset()
    hold = 0
    action = 0
    for _ in range(num_steps):
        if hold == 0:
            action = env.action_space.sample()
            hold = action_repeat
        next_state, reward, terminated, truncated, _ = env.step(action)
        transitions.append(
            {
                "state": np.array(state, copy=True),
                "action": int(action),
                "reward": float(reward),
                "next_state": np.array(next_state, copy=True),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
            }
        )
        hold -= 1
        if terminated or truncated:
            state, _ = env.reset()
            hold = 0
        else:
            state = next_state
    return transitions


def collect(env_name: str, num_steps: int, seed: int, action_repeat: int = 1):
    env = create_env(env_name)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    transitions = collect_with_action_repeat(env, num_steps, action_repeat)
    n_actions = int(env.action_space.n)
    env.close()
    return transitions, n_actions


def evaluate(transitions, disc: StateDiscretizer, n_actions: int) -> dict[str, float]:
    """Compute all metrics of §4 for one config on one transition list."""
    t0 = time.perf_counter()
    discrete = disc.discretize_transitions(transitions)
    time_s = time.perf_counter() - t0

    s = np.array([t["state"] for t in discrete])
    a = np.array([t["action"] for t in discrete])
    s2 = np.array([t["next_state"] for t in discrete])
    terminated = int(sum(t["terminated"] for t in discrete))
    n_s = disc.n_states

    n_state = np.bincount(s, minlength=n_s)
    n_sa = np.bincount(s * n_actions + a, minlength=n_s * n_actions)
    visited_sa = n_sa[n_sa > 0]
    uniq_sas = len(np.unique((s * n_actions + a) * n_s + s2))

    # Sai số rời rạc hóa từng chiều (e_i, %), dùng state liên tục gốc.
    x = np.array([t["state"] for t in transitions], dtype=np.float64)
    centers = np.array([disc.bin_center(i) for i in range(n_s)])
    xc = np.clip(x, disc.low, disc.high)
    e = (np.abs(xc - centers[s]) / (disc.high - disc.low)).mean(axis=0) * 100.0

    out = {
        "n_states": n_s,
        "p_mem_mb": n_s * n_actions * n_s * 8 / 1e6,
        "terminated": terminated,
        "cov_s": 100.0 * (n_state > 0).sum() / n_s,
        "cov_sa": 100.0 * (n_sa > 0).sum() / (n_s * n_actions),
        "med_sa": float(np.median(visited_sa)),
        "pct_sa_ge30": 100.0 * (visited_sa >= MIN_SAMPLES).sum() / len(visited_sa),
        "uniq_sas": int(uniq_sas),
        "qErr_all": float(e.mean()),
        "time_s": time_s,
    }
    if disc.n_dims == 4:
        out["qErr_theta_omega"] = float((e[2] + e[3]) / 2)
    return out


def run_cartpole(seeds=SEEDS, step_levels=(50_000, 200_000)) -> list[dict[str, Any]]:
    rows = []
    for seed in seeds:
        transitions, n_actions = collect("CartPole-v1", max(step_levels), seed)
        for label, cfg in CARTPOLE_CONFIGS.items():
            disc = StateDiscretizer(cfg["low"], cfg["high"], cfg["bins"])
            for steps in step_levels:
                m = evaluate(transitions[:steps], disc, n_actions)
                rows.append(dict(env="CartPole-v1", config=label, steps=steps, k=1, seed=seed, **m))
    return rows


def run_mountaincar(seeds=SEEDS, step_levels=(50_000, 100_000), ks=(1, 10, 15)) -> list[dict[str, Any]]:
    rows = []
    for seed in seeds:
        for k in ks:
            transitions, n_actions = collect("MountainCar-v0", max(step_levels), seed, k)
            for label, cfg in MC_CONFIGS.items():
                disc = StateDiscretizer(cfg["low"], cfg["high"], cfg["bins"])
                for steps in step_levels:
                    m = evaluate(transitions[:steps], disc, n_actions)
                    rows.append(dict(env="MountainCar-v0", config=label, steps=steps, k=k, seed=seed, **m))
    return rows


def save(rows, path) -> None:
    Path(path).write_text(json.dumps(rows, ensure_ascii=False))


def load(path):
    return json.loads(Path(path).read_text())
