"""REINFORCE: Monte Carlo policy gradient with a softmax policy (Sutton & Barto 13.1-13.3).

Tests: python -m pytest tests/test_reinforce.py

The agent no longer keeps a score per action and picks the best. It keeps a
*preference* per action, turns preferences into probabilities, and samples. Learning
means nudging preferences so that actions followed by good returns become more likely.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

Step = Tuple[int, int, float]  # (obs, action, reward) for one time step


def softmax(prefs: np.ndarray) -> np.ndarray:
    """Turn a 1-D array of action preferences into probabilities (S&B eq. 13.2).

    Every output is positive and they sum to 1. Adding the same constant to every
    preference must not change the result, and large preferences (like 1000) must
    not overflow to inf or nan.
    """
    shifted = prefs - prefs.max()  # biggest becomes 0, so exp can't overflow
    exps = np.exp(shifted)         # e^x for every entry at once, no loop
    return exps / exps.sum()       # divide by the total so they add up to 1


def discounted_returns(rewards: Sequence[float], gamma: float) -> np.ndarray:
    """G_t for every step t of one episode: the reward at t, plus gamma times the
    reward after it, plus gamma**2 times the one after that, and so on (S&B 3.3).

    Returns a float array the same length as `rewards`.
    """
    returns = np.zeros(len(rewards))
    total = 0.0
    for t in reversed(range(len(rewards))):  # last step first: its G is just its reward
        total = rewards[t] + gamma * total    # G_t = r_t + gamma * G_(t+1)
        returns[t] = total
    return returns


class REINFORCEAgent:
    """Softmax policy over a table of preferences theta[obs, action], trained by REINFORCE.

    Args:
        n_obs: number of distinct observations (1 for the short corridor).
        n_actions: number of actions.
        step_size: alpha, the learning rate.
        init_prefs: optional starting preferences, shape (n_actions,), copied into
            every row of theta. Default: all zeros (every action equally likely).
        seed: seed for this agent's own random generator.

    Public attributes:
        theta: float array, shape (n_obs, n_actions). The preferences.

    Episodes use gamma = 1 (no discounting), so the book's gamma**t factor is 1.
    All randomness comes from the agent's own generator, never global np.random.
    """

    def __init__(
        self,
        n_obs: int,
        n_actions: int,
        step_size: float,
        init_prefs: Sequence[float] | None = None,
        seed: int | None = None,
    ) -> None:
        if n_obs < 1 or n_actions < 1:
            raise ValueError(f"need at least one observation and one action, got {n_obs}, {n_actions}")
        if step_size <= 0:
            raise ValueError(f"step_size must be positive, got {step_size}")
        self.n_obs = n_obs
        self.n_actions = n_actions
        self.step_size = step_size
        self.rng = np.random.default_rng(seed)  # this agent's own dice, like the bandit
        self.theta = np.zeros((n_obs, n_actions))
        if init_prefs is not None:
            if len(init_prefs) != n_actions:
                raise ValueError(f"init_prefs needs {n_actions} entries, got {len(init_prefs)}")
            self.theta[:] = init_prefs  # broadcasting copies it into every row

    def probs(self, obs: int) -> np.ndarray:
        """pi(. | obs): the probability of each action, shape (n_actions,)."""
        return softmax(self.theta[obs])

    def select_action(self, obs: int) -> int:
        """Sample an action from pi(. | obs). Not the most likely one: a sample."""
        return int(self.rng.choice(self.n_actions, p=self.probs(obs)))

    def grad_log_prob(self, obs: int, action: int) -> np.ndarray:
        """The gradient of ln pi(action | obs) with respect to theta.

        Same shape as theta. Work out what it is for a softmax policy on paper first
        (S&B eq. 13.9 gives the linear-features version; a table is the special case
        where each feature is "this observation and this action").
        """
        grad = np.zeros_like(self.theta)  # other observations' rows don't affect this pi
        did = np.zeros(self.n_actions)
        did[action] = 1.0                 # what you did: a one-hot
        grad[obs] = did - self.probs(obs) # minus what you expected to do
        return grad

    def update(self, episode: Sequence[Step]) -> None:
        """One REINFORCE update from a finished episode (S&B 13.3, the boxed algorithm).

        `episode` is the list of (obs, action, reward), in order. For every step t,
        theta moves by step_size * G_t * grad ln pi(A_t | S_t).

        Compute every gradient with the policy that played the episode (theta before
        this update), then apply. The book's box updates theta inside the loop instead;
        for a small step size the two barely differ, and batched methods like PPO
        work the way we do here.
        """
        rewards = [reward for _, _, reward in episode]
        returns = discounted_returns(rewards, gamma=1.0)
        delta = np.zeros_like(self.theta)
        for (obs, action, _), g in zip(episode, returns):
            # theta isn't touched inside the loop, so every gradient uses the policy that played
            delta += self.step_size * g * self.grad_log_prob(obs, action)
        self.theta += delta
