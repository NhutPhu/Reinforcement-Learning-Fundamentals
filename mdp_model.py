"""M04: estimate a tabular MDP from M03 discrete one-step transitions."""
from collections import Counter, defaultdict

import numpy as np


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def estimate_transition_probability(transition_counts, visits):
    """Divide counts of each (s,a,s') by all visits to (s,a)."""
    states, actions = visits.shape
    probability = np.zeros((states, actions, states))
    for (s, a, successor), n in transition_counts.items():
        probability[s, a, successor] = n / visits[s, a]
    return probability


def estimate_reward_function(reward_sums, visits):
    """Average immediate reward over all samples, including ending steps."""
    rewards = np.zeros(visits.shape)
    for (s, a), total in reward_sums.items():
        rewards[s, a] = total / visits[s, a]
    return rewards


def build_mdp(transitions, n_states, n_actions):
    """Return dense P, R, P_continue, terminal_mask and integer visits.

    P_continue[s,a,j] = Pr(next=j AND not terminated | s,a).
    Time limits alone retain bootstrap. terminal_mask describes bins reached
    exclusively by terminated samples, with no observed outgoing samples.
    Unobserved rows are zero; use visits > 0 to identify available evidence.
    """
    for size in (n_states, n_actions):
        if not _integer(size) or size <= 0:
            raise ValueError("State and action counts must be positive integers.")
    visits = np.zeros((n_states, n_actions), dtype=np.int64)
    edges = Counter()
    continued = Counter()
    sums = defaultdict(float)
    saw_terminal = np.zeros(n_states, dtype=bool)
    saw_live = np.zeros(n_states, dtype=bool)
    for t in transitions:
        s, a, j = t["state"], t["action"], t["next_state"]
        for index, size in ((s, n_states), (a, n_actions), (j, n_states)):
            if not _integer(index) or not 0 <= index < size:
                raise ValueError(f"Invalid discrete index: {index!r} for size {size}")
        for flag in ("terminated", "truncated"):
            if not isinstance(t[flag], (bool, np.bool_)):
                raise ValueError(f"{flag} must be boolean")
        reward = float(t["reward"])
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        visits[s, a] += 1
        edges[s, a, j] += 1
        sums[s, a] += reward
        saw_live[s] = True
        if t["terminated"]:
            saw_terminal[j] = True
        else:
            continued[s, a, j] += 1
            saw_live[j] = True

    return {
        "P": estimate_transition_probability(edges, visits),
        "R": estimate_reward_function(sums, visits),
        "terminal_mask": saw_terminal & ~saw_live,
        "P_continue": estimate_transition_probability(continued, visits),
        "visits": visits,
    }
