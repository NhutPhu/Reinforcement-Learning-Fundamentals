"""Chạy pipeline M01 -> M06 cho cấu hình tối ưu đã chốt (hỗ trợ cache .npz, xuất JSON và GIF)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from src.agent.random_agent import RandomAgent
from src.config import (
    EVAL_EPISODES,
    EVAL_SEED,
    GAMMA,
    GIF_DEMO_SEED,
    MIN_VISITS_RELIABLE,
    OPTIMAL_CONFIGS,
    SAMPLE_SEED,
    SAMPLE_STEPS,
    THETA,
)
from src.discretization.state_discretizer import StateDiscretizer
from src.dynamic_programming.policy_iteration import PolicyIteration
from src.dynamic_programming.value_iteration import DPResult, ValueIteration
from src.environment.environment import EnvInfo, Environment
from src.evaluation.metrics import EvalResult, FailureStats, PolicyEvaluator
from src.mdp.mdp_model import EstimatedMDP, MDPModel


@dataclass
class EnvRun:
    """Kết quả chạy pipeline M01 -> M06 cho một môi trường."""

    env_name: str
    grid_name: str
    k: int
    info: EnvInfo
    discretizer: StateDiscretizer
    mdp: EstimatedMDP
    loaded_from_cache: bool
    loaded_dp_from_cache: bool
    vi_result: DPResult
    pi_result: DPResult
    eval_results: dict[str, EvalResult]
    failure_stats: FailureStats


def _eval_to_dict(res: EvalResult) -> dict:
    n = len(res.episode_rewards)
    return {
        "name": res.name,
        "n_episodes": n,
        "mean_reward": res.mean_reward,
        "std_reward": res.std_reward,
        "sem_reward": res.std_reward / math.sqrt(n) if n > 0 else 0.0,
        "min_reward": res.min_reward,
        "max_reward": res.max_reward,
        "mean_length": res.mean_length,
        "std_length": res.std_length,
        "success_rate_pct": res.success_rate * 100.0,
        "execution_time_s": res.execution_time,
    }


def _generate_comparison_gif(
    env_name: str,
    discretizer: StateDiscretizer,
    vi_policy: np.ndarray,
    pi_policy: np.ndarray,
    out_path: Path,
    seed: int = GIF_DEMO_SEED,
) -> Path:
    from PIL import Image, ImageDraw

    panels = [
        ("Random Agent", lambda s, e: e.sample_action()),
        ("Value Iteration", lambda s, e: int(vi_policy[discretizer.discretize(s)])),
        ("Policy Iteration", lambda s, e: int(pi_policy[discretizer.discretize(s)])),
    ]
    runs = []
    for title, fn in panels:
        env = Environment(env_name, render_mode="rgb_array")
        try:
            env.seed(seed)
            state = env.reset(seed=seed)
            frames = [env.env.render()]
            total_reward, steps, terminated, truncated = 0.0, 0, False, False
            while not (terminated or truncated):
                state, reward, terminated, truncated = env.step(fn(state, env))
                total_reward += reward
                steps += 1
                frames.append(env.env.render())
            runs.append({
                "title": title,
                "frames": frames,
                "reward": total_reward,
                "steps": steps,
                "success": env.is_success(terminated, steps),
            })
        finally:
            env.close()

    max_len = max(len(r["frames"]) for r in runs)
    stride = 2 if max_len > 220 else 1
    indices = list(range(0, max_len, stride))
    if indices[-1] != max_len - 1:
        indices.append(max_len - 1)

    panel_w, panel_h, header_h, gap = 320, 220, 40, 6
    gif_frames = []
    for idx in indices:
        canvas = Image.new("RGB", (panel_w * 3 + gap * 2, panel_h + header_h), (248, 250, 252))
        draw = ImageDraw.Draw(canvas)
        for col, run in enumerate(runs):
            f_idx = min(idx, len(run["frames"]) - 1)
            done = idx >= len(run["frames"]) - 1
            x0 = col * (panel_w + gap)
            canvas.paste(Image.fromarray(run["frames"][f_idx]).resize((panel_w, panel_h)), (x0, header_h))
            status = f"{run['title']} | step {min(idx, run['steps'])}/{run['steps']}"
            if done:
                status += f" | R={run['reward']:.0f}"
            bg = (22, 163, 74) if (done and run["success"]) else (15, 23, 42)
            draw.rectangle([x0, 0, x0 + panel_w, header_h], fill=bg)
            draw.text((x0 + 8, 12), status, fill=(255, 255, 255))
        gif_frames.append(canvas.convert("P", palette=Image.ADAPTIVE, colors=128))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    gif_frames[0].save(
        out_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=50 if stride == 2 else 40,
        loop=0,
        optimize=True,
    )
    return out_path


class RLPipeline:
    """Điều phối luồng M01 -> M02 -> M03 -> M04 -> M05 -> M06 với cấu hình tối ưu."""

    def __init__(
        self,
        num_episodes: int = EVAL_EPISODES,
        gamma: float = GAMMA,
        theta: float = THETA,
        seed: int = EVAL_SEED,
        sample_seed: int = SAMPLE_SEED,
        cache_dir: str | Path | None = "data/processed",
        model_dir: str | Path | None = "models",
        use_cache: bool = True,
    ) -> None:
        self.num_episodes = num_episodes
        self.gamma = gamma
        self.theta = theta
        self.seed = seed
        self.sample_seed = sample_seed
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.use_cache = use_cache

    def _mdp_tag(self, env_name: str) -> str:
        cfg = OPTIMAL_CONFIGS[env_name]
        sig = f"dense|{cfg.grid.low}|{cfg.grid.high}|{cfg.grid.bins}|k={cfg.action_repeat}|n={SAMPLE_STEPS}|s={self.sample_seed}"
        short_hash = hashlib.sha1(sig.encode()).hexdigest()[:8]
        return f"{env_name}_k{cfg.action_repeat}_s{self.sample_seed}_{short_hash}"

    def _cache_path(self, env_name: str) -> Path | None:
        return self.cache_dir / f"{self._mdp_tag(env_name)}_mdp.npz" if self.cache_dir is not None else None

    def _model_path(self, env_name: str, algo: str) -> Path | None:
        if self.model_dir is None:
            return None
        dp_sig = f"{self._mdp_tag(env_name)}|g={self.gamma}|t={self.theta}"
        dp_hash = hashlib.sha1(dp_sig.encode()).hexdigest()[:8]
        return self.model_dir / f"{self._mdp_tag(env_name)}_{dp_hash}_{algo}.npz"

    def run_env(self, env_name: str) -> EnvRun:
        cfg = OPTIMAL_CONFIGS[env_name]
        env = Environment(env_name)
        info = env.info()
        discretizer = StateDiscretizer.from_config(cfg.grid)
        cache_path = self._cache_path(env_name)
        vi_path = self._model_path(env_name, "vi")
        pi_path = self._model_path(env_name, "pi")
        loaded_from_cache = False
        loaded_dp_from_cache = False

        try:
            if self.use_cache and cache_path is not None and cache_path.exists():
                cached = EstimatedMDP.load(cache_path)
                if cached.n_states == discretizer.n_states and cached.n_actions == env.n_actions:
                    mdp = cached
                    loaded_from_cache = True
            if not loaded_from_cache:
                agent = RandomAgent(env)
                cont_transitions = agent.collect_transitions(
                    num_steps=SAMPLE_STEPS,
                    action_repeat=cfg.action_repeat,
                    seed=self.sample_seed,
                )
                disc_transitions = discretizer.discretize_transitions(cont_transitions)
                mdp = MDPModel(discretizer.n_states, env.n_actions).fit(disc_transitions)
                if cache_path is not None:
                    mdp.save(cache_path)

            if (
                self.use_cache
                and loaded_from_cache
                and vi_path is not None
                and pi_path is not None
                and vi_path.exists()
                and pi_path.exists()
            ):
                cached_vi = DPResult.load(vi_path)
                cached_pi = DPResult.load(pi_path)
                if (
                    cached_vi.policy.shape == (discretizer.n_states,)
                    and cached_pi.policy.shape == (discretizer.n_states,)
                ):
                    vi_result, pi_result = cached_vi, cached_pi
                    loaded_dp_from_cache = True

            if not loaded_dp_from_cache:
                vi_result = ValueIteration(mdp, gamma=self.gamma, theta=self.theta).solve()
                pi_result = PolicyIteration(mdp, gamma=self.gamma, theta=self.theta).solve()
                if vi_path is not None and pi_path is not None:
                    vi_result.save(vi_path)
                    pi_result.save(pi_path)

            evaluator = PolicyEvaluator(
                env, discretizer, num_episodes=self.num_episodes, seed=self.seed
            )
            rand_eval = evaluator.evaluate_random()
            vi_eval, failure_stats = evaluator.evaluate_policy_with_diagnostics(
                vi_result.policy, mdp, name="Value Iteration"
            )
            pi_eval = evaluator.evaluate_policy(pi_result.policy, name="Policy Iteration")
            eval_results = {
                "Random Agent": rand_eval,
                "Value Iteration": vi_eval,
                "Policy Iteration": pi_eval,
            }
        finally:
            env.close()

        return EnvRun(
            env_name=env_name,
            grid_name=cfg.grid.name,
            k=cfg.action_repeat,
            info=info,
            discretizer=discretizer,
            mdp=mdp,
            loaded_from_cache=loaded_from_cache,
            loaded_dp_from_cache=loaded_dp_from_cache,
            vi_result=vi_result,
            pi_result=pi_result,
            eval_results=eval_results,
            failure_stats=failure_stats,
        )

    def run_all(self, save_json: Path | None = None, save_gif: bool = False) -> dict[str, EnvRun]:
        runs: dict[str, EnvRun] = {}
        export_payload: dict = {"environments": {}}

        for name in OPTIMAL_CONFIGS:
            run = self.run_env(name)
            runs[name] = run

            active = run.mdp.active_states
            match = float(np.mean(run.vi_result.policy[active] == run.pi_result.policy[active])) if active.any() else 1.0
            total_sa = run.mdp.n_states * run.mdp.n_actions
            cov_s = 100.0 * float(np.mean(run.mdp.valid_actions.any(axis=1)))
            cov_sa = 100.0 * float(np.sum(run.mdp.visits > 0)) / total_sa
            sa_ge30 = 100.0 * float(np.sum(run.mdp.visits >= MIN_VISITS_RELIABLE)) / total_sa
            src_tag = "cache .npz" if run.loaded_from_cache else "fresh fit"

            print(
                f"\n=== {name} | lưới '{run.grid_name}' ({run.discretizer.n_states} states) | "
                f"k={run.k} | {int(run.mdp.visits.sum()):,} visits ({src_tag}) ==="
            )
            print(f"M01: actions={run.info.n_actions} | max_steps={run.info.max_steps} | reward={run.info.reward}")
            print(
                f"M04: cov_s={cov_s:.1f}% | cov_sa={cov_sa:.1f}% | "
                f"sa_ge30/(|S|x|A|)={sa_ge30:.1f}% | RAM_P={run.mdp.p_mem_mb:.2f}MB"
            )
            dp_tag = "saved model" if run.loaded_dp_from_cache else "fresh solve"
            print(
                f"M05: VI={run.vi_result.num_iterations} sweeps ({run.vi_result.execution_time * 1000:.1f} ms) | "
                f"PI={run.pi_result.num_iterations} outer ({run.pi_result.total_eval_sweeps} PE sweeps, "
                f"{run.pi_result.execution_time * 1000:.1f} ms) | Policy match={match * 100:.1f}% ({dp_tag})"
            )
            for label, res in run.eval_results.items():
                print(
                    f"  {label:<18} reward={res.mean_reward:7.2f} ± {res.std_reward:5.2f} (ep) "
                    f"| success={res.success_rate * 100:5.1f}%"
                )
            fs = run.failure_stats
            print(
                f"  Diagnostics        reasons={fs.reasons} | "
                f"unseen={fs.unseen_steps}/{fs.total_steps} ({fs.unseen_rate * 100:.2f}%) | "
                f"ge30={fs.ge30_steps}/{fs.total_steps} ({fs.ge30_rate * 100:.2f}%)"
            )

            if save_gif:
                slug = "cartpole" if name == "CartPole-v1" else "mountaincar"
                gif_path = _generate_comparison_gif(
                    name,
                    run.discretizer,
                    run.vi_result.policy,
                    run.pi_result.policy,
                    Path(f"results/figures/demo_{slug}_policy.gif"),
                )
                print(f"  GIF: {gif_path}")

            if save_json is not None:
                export_payload["environments"][name] = {
                    "grid_name": run.grid_name,
                    "bins": list(OPTIMAL_CONFIGS[name].grid.bins),
                    "k": run.k,
                    "n_states": run.discretizer.n_states,
                    "p_mem_mb": run.mdp.p_mem_mb,
                    "cov_s_pct": cov_s,
                    "cov_sa_pct": cov_sa,
                    "sa_ge30_pct": sa_ge30,
                    "policy_match_active_pct": match * 100.0,
                    "eval": {k: _eval_to_dict(v) for k, v in run.eval_results.items()},
                    "diagnostics": {
                        "total_steps": fs.total_steps,
                        "unseen_steps": fs.unseen_steps,
                        "unseen_rate_pct": fs.unseen_rate * 100.0,
                        "ge30_steps": fs.ge30_steps,
                        "ge30_rate_pct": fs.ge30_rate * 100.0,
                        "reasons": fs.reasons,
                    },
                }

        if save_json is not None:
            save_json.parent.mkdir(parents=True, exist_ok=True)
            save_json.write_text(json.dumps(export_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\nĐã lưu kết quả vào {save_json}.")

        return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy pipeline M01 -> M06 với cấu hình tối ưu đã chốt.")
    parser.add_argument("--no-cache", action="store_true", help="Thu mẫu và fit lại MDP thay vì đọc cache .npz.")
    parser.add_argument("--save-json", type=Path, default=None, help="Đường dẫn lưu tóm tắt kết quả JSON.")
    parser.add_argument("--gif", action="store_true", help="Sinh lại GIF so sánh 3 cột (seed=45).")
    args = parser.parse_args()
    RLPipeline(use_cache=not args.no_cache).run_all(save_json=args.save_json, save_gif=args.gif)


if __name__ == "__main__":
    main()
