"""Epsilon-greedy agent for the k-armed bandit (Sutton & Barto, ch. 2, sections 2.1-2.6).

Tests: python -m pytest tests/test_bandit.py
"""
from __future__ import annotations

import numpy as np


class EpsilonGreedyAgent:
    """Keeps an estimate q[a] of each arm's mean reward and picks arms epsilon-greedily.

    Args:
        n_arms: number of arms, k.
        epsilon: probability of taking a random action, in [0, 1].
        initial_value: the starting estimate for every arm, Q1 (S&B 2.6).
        step_size: None for sample averages (S&B 2.4), or a constant alpha in (0, 1]
            for the exponential recency-weighted average (S&B 2.5).
        seed: seed for this agent's own random generator.

    Public attributes (the tests read them, and some tests set q directly):
        q:      float array, shape (n_arms,). The current estimate for each arm.
        counts: int array, shape (n_arms,). How many updates each arm has had.

    Randomness: every random draw comes from the agent's own generator built from
    `seed`, never from the global np.random. Two agents with the same seed make the
    same choices, even when their calls are interleaved.
    """

    def __init__(
        self,
        n_arms: int,
        epsilon: float,
        initial_value: float = 0.0,
        step_size: float | None = None,
        seed: int | None = None,
    ) -> None:
        if n_arms < 1:
            raise ValueError(f"n_arms must be >= 1, got {n_arms}")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")
        if step_size is not None and not 0.0 < step_size <= 1.0:
            raise ValueError(f"step_size must be in (0, 1], got {step_size}")

        self.n_arms = n_arms
        self.epsilon = epsilon
        self.step_size = step_size
        self.rng = np.random.default_rng(seed)
        self.q = np.full(n_arms, initial_value, dtype=float)
        self.counts = np.zeros(n_arms, dtype=int)

    def select_action(self) -> int:
        """Return an arm index in [0, n_arms).

        With probability epsilon, select randomly from among all the arms with equal
        probability. Otherwise act greedily: pick an arm with the highest q.
        Does not change q or counts.
        """
        dart = self.rng.random()

        if dart < self.epsilon:
            action = self.rng.integers(self.n_arms)
        else:
            top = self.q.max()
            best = np.flatnonzero(self.q == top)
            action = self.rng.choice(best)

        return int(action)

    def update(self, action: int, reward: float) -> None:
        """Fold one observed reward for `action` into q[action] and counts[action].

        step_size is None: q[action] is the sample average of every reward seen for
            that arm, computed incrementally, without storing the rewards (S&B 2.4).
        step_size is alpha: q[action] is the recency-weighted average of S&B 2.5.
        Either way, counts[action] goes up by one.
        """
        # Count first: the sample average's step is 1/n, and n includes this reward.
        self.counts[action] += 1
        step = 1.0 / self.counts[action] if self.step_size is None else self.step_size
        # NewEstimate = OldEstimate + StepSize * (Target - OldEstimate)   (S&B 2.4)
        self.q[action] += step * (reward - self.q[action])
