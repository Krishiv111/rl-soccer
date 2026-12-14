"""The k-armed testbed from Sutton & Barto, section 2.3.  (AI-written environment.)

Each arm a has a true mean reward q*(a). By default the means are drawn once from
N(0, 1); each pull of arm a returns a reward drawn from N(q*(a), reward_std**2).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


class GaussianBandit:
    """A stationary k-armed bandit with Gaussian rewards.

    Args:
        n_arms: number of arms. Ignored when `means` is given.
        means: the true mean of each arm. Default: drawn from N(0, 1) using `seed`.
        reward_std: standard deviation of each reward around its arm's mean.
            Use 0.0 for a deterministic bandit.
        seed: seed for this environment's own random generator.
    """

    def __init__(
        self,
        n_arms: int = 10,
        *,
        means: Sequence[float] | None = None,
        reward_std: float = 1.0,
        seed: int | None = None,
    ) -> None:
        if reward_std < 0:
            raise ValueError(f"reward_std must be >= 0, got {reward_std}")
        self.rng = np.random.default_rng(seed)
        if means is None:
            if n_arms < 1:
                raise ValueError(f"n_arms must be >= 1, got {n_arms}")
            self.means = self.rng.normal(0.0, 1.0, size=n_arms)
        else:
            self.means = np.asarray(means, dtype=float).copy()
            if self.means.ndim != 1 or self.means.size < 1:
                raise ValueError("means must be a non-empty 1-D sequence")
        self.reward_std = float(reward_std)

    @property
    def n_arms(self) -> int:
        return int(self.means.size)

    @property
    def optimal_arm(self) -> int:
        """Index of the arm with the highest true mean (the first, if tied)."""
        return int(np.argmax(self.means))

    def pull(self, arm: int) -> float:
        """Pull one arm and return its reward."""
        if not 0 <= arm < self.n_arms:
            raise IndexError(f"arm {arm} out of range for {self.n_arms} arms")
        return float(self.rng.normal(self.means[arm], self.reward_std))
