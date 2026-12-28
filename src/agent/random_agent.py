"""Module M02: Random Agent làm baseline và thu thập dữ liệu Transition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.environment.environment import Environment


@dataclass(slots=True)
class Transition:
    """Một bước tương tác (s, a, r, s', terminated, truncated)."""

    state: Any
    action: int
    reward: float
    next_state: Any
    terminated: bool
    truncated: bool


@dataclass
class AgentStats:
    """Kết quả đánh giá Baseline của Random Agent."""

    episode_rewards: list[float]
    episode_lengths: list[int]
    mean_reward: float
    std_reward: float
    min_reward: float
    max_reward: float
    success_rate: float


class RandomAgent:
    """Agent chọn hành động ngẫu nhiên đều trên Action Space.

    Input : env (Environment từ M01)
    Output: AgentStats (baseline) & list[Transition] (dữ liệu liên tục cho M03)
    """

    def __init__(self, env: Environment) -> None:
        self.env = env

    def select_action(self) -> int:
        return self.env.sample_action()

    def evaluate(self, num_episodes: int = 100, seed: int | None = None) -> AgentStats:
        if seed is not None:
            self.env.seed(seed)

        rewards, lengths, successes = [], [], []
        for ep in range(num_episodes):
            self.env.reset(seed=None if seed is None else seed + ep)
            total_reward, steps = 0.0, 0
            terminated = truncated = False

            while not (terminated or truncated):
                _, reward, terminated, truncated = self.env.step(self.select_action())
                total_reward += reward
                steps += 1

            rewards.append(total_reward)
            lengths.append(steps)
            successes.append(self.env.is_success(terminated, steps))

        arr = np.asarray(rewards, dtype=np.float64)
        std_val = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        return AgentStats(
            episode_rewards=rewards,
            episode_lengths=lengths,
            mean_reward=float(arr.mean()),
            std_reward=std_val,
            min_reward=float(arr.min()),
            max_reward=float(arr.max()),
            success_rate=float(np.mean(successes)),
        )

    def collect_transitions(
        self,
        num_steps: int,
        action_repeat: int = 1,
        seed: int | None = None,
    ) -> list[Transition]:
        if seed is not None:
            self.env.seed(seed)

        transitions: list[Transition] = []
        state = self.env.reset(seed=seed)
        hold, action = 0, 0

        for _ in range(num_steps):
            if hold == 0:
                action = self.select_action()
                hold = action_repeat

            next_state, reward, terminated, truncated = self.env.step(action)
            transitions.append(
                Transition(
                    state=state.copy(),
                    action=action,
                    reward=reward,
                    next_state=next_state.copy(),
                    terminated=terminated,
                    truncated=truncated,
                )
            )
            hold -= 1

            if terminated or truncated:
                state = self.env.reset()
                hold = 0
            else:
                state = next_state

        return transitions
