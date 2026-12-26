"""Chạy toàn bộ pipeline M01 → M06 và in bảng tóm tắt kết quả."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.agent.random_agent import AgentStats, RandomAgent, Transition
from src.discretization.state_discretizer import DEFAULT_CONFIGS, StateDiscretizer
from src.dynamic_programming.policy_iteration import PolicyIteration
from src.dynamic_programming.value_iteration import DPResult, ValueIteration
from src.environment.environment import EnvInfo, Environment
from src.evaluation.metrics import EvalResult, FailureStats, PolicyEvaluator
from src.mdp.mdp_model import EstimatedMDP, MDPModel


SAMPLE_STEPS = {
    "CartPole-v1": 200_000,
    "MountainCar-v0": 100_000,
}


@dataclass
class EnvRun:
    """Toàn bộ kết quả chạy pipeline M01 → M06 cho một môi trường."""

    env_name: str
    info: EnvInfo
    random_stats: AgentStats
    sample_transition_cont: Transition
    sample_transition_disc: Transition
    n_samples: int
    action_repeat: int
    discretizer: StateDiscretizer
    mdp: EstimatedMDP
    n_terminated: int
    n_truncated: int
    vi_result: DPResult
    pi_result: DPResult
    eval_results: dict[str, EvalResult]
    failure_stats: FailureStats


class RLPipeline:
    """Điều phối luồng M01 → M02 → M03 → M04 → M05 → M06."""

    def __init__(
        self,
        num_episodes: int = 100,
        gamma: float = 0.99,
        theta: float = 1e-6,
        seed: int = 42,
    ) -> None:
        self.num_episodes = num_episodes
        self.gamma = gamma
        self.theta = theta
        self.seed = seed

    def run_env(self, env_name: str) -> EnvRun:
        # M01: Khởi tạo môi trường
        env = Environment(env_name)
        info = env.info()

        try:
            # M02: Random Agent baseline + thu thập transitions liên tục
            agent = RandomAgent(env)
            random_stats = agent.evaluate(num_episodes=self.num_episodes, seed=self.seed)
            n_samples = SAMPLE_STEPS[env_name]
            action_repeat = DEFAULT_CONFIGS[env_name]["action_repeat"]
            cont_transitions = agent.collect_transitions(
                num_steps=n_samples, action_repeat=action_repeat, seed=self.seed
            )

            # M03: Rời rạc hóa trạng thái
            discretizer = StateDiscretizer.from_env(env_name)
            disc_transitions = discretizer.discretize_transitions(cont_transitions)

            # M04: Ước lượng mô hình MDP
            mdp = MDPModel(discretizer.n_states, env.n_actions).fit(disc_transitions)
            n_terminated = sum(1 for t in disc_transitions if t.terminated)
            n_truncated = sum(1 for t in disc_transitions if t.truncated)

            # M05: Dynamic Programming (Value Iteration & Policy Iteration)
            vi_result = ValueIteration(mdp, gamma=self.gamma, theta=self.theta).solve()
            pi_result = PolicyIteration(mdp, gamma=self.gamma, theta=self.theta).solve()

            # M06: Đánh giá công bằng (paired seeds) trên môi trường thật
            evaluator = PolicyEvaluator(
                env, discretizer, num_episodes=self.num_episodes, seed=self.seed
            )
            eval_results = evaluator.compare({
                "Value Iteration": vi_result,
                "Policy Iteration": pi_result,
            })
            failure_stats = evaluator.analyze_failures(vi_result.policy, mdp)
        finally:
            env.close()

        return EnvRun(
            env_name=env_name,
            info=info,
            random_stats=random_stats,
            sample_transition_cont=cont_transitions[0],
            sample_transition_disc=disc_transitions[0],
            n_samples=n_samples,
            action_repeat=action_repeat,
            discretizer=discretizer,
            mdp=mdp,
            n_terminated=n_terminated,
            n_truncated=n_truncated,
            vi_result=vi_result,
            pi_result=pi_result,
            eval_results=eval_results,
            failure_stats=failure_stats,
        )

    def run_all(self) -> dict[str, EnvRun]:
        runs: dict[str, EnvRun] = {}
        for name in SAMPLE_STEPS:
            run = self.run_env(name)
            runs[name] = run

            active = run.mdp.active_states
            match = float(np.mean(run.vi_result.policy[active] == run.pi_result.policy[active]))
            print(f"\n=== {name} ({run.discretizer.n_states} states, {run.n_samples:,} samples) ===")
            print(
                f"VI: {run.vi_result.num_iterations} sweeps ({run.vi_result.execution_time * 1000:.1f} ms) | "
                f"PI: {run.pi_result.num_iterations} outer ({run.pi_result.total_eval_sweeps} PE sweeps, "
                f"{run.pi_result.execution_time * 1000:.1f} ms) | Policy match: {match * 100:.1f}%"
            )
            for label, res in run.eval_results.items():
                print(
                    f"  {label:<18} reward={res.mean_reward:7.2f} +/- {res.std_reward:5.2f} "
                    f"| success={res.success_rate * 100:5.1f}%"
                )
            fs = run.failure_stats
            print(
                f"  Failure analysis   reasons={fs.reasons} | "
                f"unseen={fs.unseen_steps}/{fs.total_steps} ({fs.unseen_rate * 100:.2f}%)"
            )
        return runs


if __name__ == "__main__":
    RLPipeline().run_all()
