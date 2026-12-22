"""Generalized advantage estimation (Schulman et al. 2016, arXiv 1506.02438, eq. 16).

Tests: uv run pytest tests/test_gae.py

The baseline graded a move by G - v: what really happened over the WHOLE rest of the
game, minus the usual. GAE grades it by mixing a few real steps with the critic's guesses:

    delta_t = r_t + gamma * V(s_(t+1)) - V(s_t)     one real step, then the critic's guess
    A_t     = delta_t + gamma * lam * A_(t+1)       walked backwards, like discounted_returns

lam = 1 gives G - V, the baseline's check. lam = 0 gives one real step plus a guess.
In between, lam sets how far to trust real rewards before trusting the critic.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def gae(rewards: Sequence[float], values: Sequence[float], gamma: float, lam: float,
        last_value: float = 0.0) -> np.ndarray:
    """The advantage of every step of one episode.

    Args:
        rewards: r_0 ... r_(T-1), one per step.
        values: the critic's guesses V(s_0) ... V(s_(T-1)), one per step: how the game
            usually goes from the spot the agent was in at that step.
        gamma: how much later rewards count, as in discounted_returns.
        lam: lambda. 1 = trust the real rewards all the way to the end; 0 = one real
            step, then trust the critic.
        last_value: V(s_T), the guess for the spot where the episode stopped. 0 if the
            game really ended (nothing comes after); the critic's guess if the game was
            cut off early.

    Returns a float array, the same length as `rewards`.
    """
    grades = np.zeros(len(rewards))                     # one empty slot per step
    running = 0.0                                       # the grade after the last step is 0
    for t in reversed(range(len(rewards))):             # last step first
        next_value = values[t + 1] if t + 1 < len(rewards) else last_value   # guess after
        delta = rewards[t] + gamma * next_value - values[t]                  # the surprise
        running = delta + gamma * lam * running         # surprise + a share of the next grade
        grades[t] = running
    return grades
