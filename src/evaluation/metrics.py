"""Module M06: Đánh giá và so sánh các chính sách trên môi trường Gymnasium thật."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import time

import numpy as np

from src.discretization.state_discretizer import StateDiscretizer
from src.dynamic_programming.value_iteration import DPResult
from src.environment.environment import Environment
from src.mdp.mdp_model import EstimatedMDP


@dataclass
class FailureStats:
    """Thống kê nguyên nhân kết thúc episode và tỷ lệ trạng thái chưa gặp (unseen)."""

    total_steps: int
    unseen_steps: int
    unseen_rate: float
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
    success_rate: float
    execution_time: float


class PolicyEvaluator:
    """Đánh giá công bằng (paired seeds) giữa Random Agent và các Policy từ M05.

    Input : env (M01), discretizer (M03), policies / DPResult (M05)
    Output: dict[str, EvalResult] (chỉ số hiệu suất để so sánh & xuất report)
    """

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

    def _run(self, action_fn: Callable[[np.ndarray], int], name: str) -> EvalResult:
        rewards, lengths, successes = [], [], []
        t0 = time.perf_counter()

        for ep in range(self.num_episodes):
            state = self.env.reset(seed=self.seed + ep)
            total_reward, steps = 0.0, 0
            terminated = truncated = False

            while not (terminated or truncated):
                state, reward, terminated, truncated = self.env.step(action_fn(state))
                total_reward += reward
                steps += 1

            rewards.append(total_reward)
            lengths.append(steps)
            successes.append(self.env.is_success(terminated, steps))

        arr = np.asarray(rewards, dtype=np.float64)
        return EvalResult(
            name=name,
            episode_rewards=rewards,
            episode_lengths=lengths,
            successes=successes,
            mean_reward=float(arr.mean()),
            std_reward=float(arr.std()),
            min_reward=float(arr.min()),
            max_reward=float(arr.max()),
            mean_length=float(np.mean(lengths)),
            success_rate=float(np.mean(successes)),
            execution_time=time.perf_counter() - t0,
        )

    def evaluate_random(self, name: str = "Random Agent") -> EvalResult:
        self.env.seed(self.seed)
        return self._run(lambda _: self.env.sample_action(), name)

    def evaluate_policy(self, policy: np.ndarray, name: str) -> EvalResult:
        return self._run(lambda s: int(policy[self.discretizer.discretize(s)]), name)

    def compare(self, dp_results: dict[str, DPResult]) -> dict[str, EvalResult]:
        results = {"Random Agent": self.evaluate_random()}
        for name, dp in dp_results.items():
            results[name] = self.evaluate_policy(dp.policy, name)
        return results

    def analyze_failures(self, policy: np.ndarray, mdp: EstimatedMDP) -> FailureStats:
        seen = mdp.valid_actions.any(axis=1)
        total_steps = 0
        unseen_steps = 0
        reasons: dict[str, int] = (
            {"success_500": 0, "cart_drift": 0, "pole_fall": 0, "both": 0}
            if self.env.name == "CartPole-v1"
            else {"goal_reached": 0, "timeout_200": 0}
        )
        theta_limit = 12.0 * np.pi / 180.0

        for ep in range(self.num_episodes):
            state = self.env.reset(seed=self.seed + ep)
            terminated = truncated = False

            while not (terminated or truncated):
                sid = self.discretizer.discretize(state)
                total_steps += 1
                if not seen[sid]:
                    unseen_steps += 1
                state, _, terminated, truncated = self.env.step(int(policy[sid]))

            if self.env.name == "CartPole-v1":
                if not terminated:
                    reasons["success_500"] += 1
                else:
                    x_out = abs(float(state[0])) > 2.4
                    theta_out = abs(float(state[2])) > theta_limit
                    if x_out and theta_out:
                        reasons["both"] += 1
                    elif x_out:
                        reasons["cart_drift"] += 1
                    else:
                        reasons["pole_fall"] += 1
            else:
                reasons["goal_reached" if terminated else "timeout_200"] += 1

        unseen_rate = unseen_steps / total_steps if total_steps > 0 else 0.0
        return FailureStats(
            total_steps=total_steps,
            unseen_steps=unseen_steps,
            unseen_rate=unseen_rate,
            reasons=reasons,
        )
