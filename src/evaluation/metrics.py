"""Module M06: Đánh giá và so sánh các chính sách trên môi trường Gymnasium thật."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from src.config import MIN_VISITS_RELIABLE
from src.discretization.state_discretizer import StateDiscretizer
from src.dynamic_programming.value_iteration import DPResult
from src.environment.environment import Environment
from src.mdp.mdp_model import EstimatedMDP


@dataclass
class FailureStats:
    """Thống kê nguyên nhân kết thúc episode, tỷ lệ trạng thái chưa gặp và bước có >= 30 mẫu."""

    total_steps: int
    unseen_steps: int
    unseen_rate: float
    ge30_steps: int
    ge30_rate: float
    reasons: dict[str, int]


@dataclass
class EvalResult:
    """Kết quả đánh giá một agent/policy trên môi trường thật."""

    name: str
    episode_rewards: list[float]
    episode_lengths: list[int]
    successes: list[bool]
    mean_reward: float
    std_reward: float
    min_reward: float
    max_reward: float
    mean_length: float
    std_length: float
    success_rate: float
    execution_time: float


def _sample_std(arr: np.ndarray) -> float:
    return float(arr.std(ddof=1)) if arr.size > 1 else 0.0


class PolicyEvaluator:
    """Đánh giá công bằng (paired seeds) giữa Random Agent và các Policy từ M05."""

    def __init__(
        self,
        env: Environment,
        discretizer: StateDiscretizer,
        num_episodes: int = 100,
        seed: int = 42,
    ) -> None:
        self.env = env
        self.discretizer = discretizer
        self.num_episodes = num_episodes
        self.seed = seed

    def _rollout(
        self,
        name: str,
        policy: np.ndarray | None = None,
        mdp: EstimatedMDP | None = None,
        min_visits: int = MIN_VISITS_RELIABLE,
    ) -> tuple[EvalResult, FailureStats | None]:
        seen = mdp.valid_actions.any(axis=1) if mdp is not None else None
        visits = mdp.visits if mdp is not None else None
        reasons: dict[str, int] = (
            {"success_500": 0, "cart_drift": 0, "pole_fall": 0, "both": 0}
            if self.env.name == "CartPole-v1"
            else {"goal_reached": 0, "timeout_200": 0}
        )
        theta_limit = 12.0 * np.pi / 180.0

        rewards, lengths, successes = [], [], []
        total_steps = unseen_steps = ge30_steps = 0
        t0 = time.perf_counter()

        for ep in range(self.num_episodes):
            state = self.env.reset(seed=self.seed + ep)
            total_reward, steps = 0.0, 0
            terminated = truncated = False

            while not (terminated or truncated):
                if policy is not None:
                    sid = self.discretizer.discretize(state)
                    action = int(policy[sid])
                    if mdp is not None:
                        total_steps += 1
                        unseen_steps += int(not seen[sid])
                        ge30_steps += int(visits[sid, action] >= min_visits)
                else:
                    action = self.env.sample_action()
                state, reward, terminated, truncated = self.env.step(action)
                total_reward += reward
                steps += 1

            rewards.append(total_reward)
            lengths.append(steps)
            successes.append(self.env.is_success(terminated, steps))

            if mdp is not None:
                if self.env.name == "CartPole-v1":
                    if not terminated:
                        reasons["success_500"] += 1
                    else:
                        x_out = abs(float(state[0])) > 2.4
                        theta_out = abs(float(state[2])) > theta_limit
                        key = "both" if (x_out and theta_out) else ("cart_drift" if x_out else "pole_fall")
                        reasons[key] += 1
                else:
                    reasons["goal_reached" if terminated else "timeout_200"] += 1

        elapsed = time.perf_counter() - t0
        r_arr = np.asarray(rewards, dtype=np.float64)
        l_arr = np.asarray(lengths, dtype=np.float64)
        eval_res = EvalResult(
            name=name,
            episode_rewards=rewards,
            episode_lengths=lengths,
            successes=successes,
            mean_reward=float(r_arr.mean()),
            std_reward=_sample_std(r_arr),
            min_reward=float(r_arr.min()),
            max_reward=float(r_arr.max()),
            mean_length=float(l_arr.mean()),
            std_length=_sample_std(l_arr),
            success_rate=float(np.mean(successes)),
            execution_time=elapsed,
        )
        if mdp is None:
            return eval_res, None
        return eval_res, FailureStats(
            total_steps=total_steps,
            unseen_steps=unseen_steps,
            unseen_rate=unseen_steps / total_steps if total_steps > 0 else 0.0,
            ge30_steps=ge30_steps,
            ge30_rate=ge30_steps / total_steps if total_steps > 0 else 0.0,
            reasons=reasons,
        )

    def evaluate_random(self, name: str = "Random Agent") -> EvalResult:
        self.env.seed(self.seed)
        return self._rollout(name)[0]

    def evaluate_policy(self, policy: np.ndarray, name: str) -> EvalResult:
        return self._rollout(name, policy=policy)[0]

    def compare(self, dp_results: dict[str, DPResult]) -> dict[str, EvalResult]:
        results = {"Random Agent": self.evaluate_random()}
        for name, dp in dp_results.items():
            results[name] = self.evaluate_policy(dp.policy, name)
        return results

    def evaluate_policy_with_diagnostics(
        self,
        policy: np.ndarray,
        mdp: EstimatedMDP,
        name: str = "Value Iteration",
        min_visits: int = MIN_VISITS_RELIABLE,
    ) -> tuple[EvalResult, FailureStats]:
        eval_res, fail_stats = self._rollout(
            name,
            policy=policy,
            mdp=mdp,
            min_visits=min_visits,
        )
        assert fail_stats is not None
        return eval_res, fail_stats

    def analyze_failures(
        self,
        policy: np.ndarray,
        mdp: EstimatedMDP,
        min_visits: int = MIN_VISITS_RELIABLE,
    ) -> FailureStats:
        return self.evaluate_policy_with_diagnostics(policy, mdp, min_visits=min_visits)[1]
