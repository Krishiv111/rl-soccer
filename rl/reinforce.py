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
    shift = prefs - prefs.max()
    exps = np.e ** shift
    return exps / exps.sum()


def discounted_returns(rewards: Sequence[float], gamma: float) -> np.ndarray:
    """G_t for every step t of one episode: the reward at t, plus gamma times the
    reward after it, plus gamma**2 times the one after that, and so on (S&B 3.3).

    Returns a float array the same length as `rewards`.
    """
    returns = np.zeros(len(rewards))          # empty slots to fill in
    total = 0.0                               # G after the end is 0
    for t in reversed(range(len(rewards))):   # last step first
        total = rewards[t] + gamma * total    # reward at t + gamma × total
        returns[t] = total                    # save it in slot t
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
        self.n_obs = n_obs
        self.n_actions = n_actions
        self.step_size = step_size
        self.rng = np.random.default_rng(seed)       # the agent's own dice
        self.theta = np.zeros((n_obs, n_actions))    # rows = obs, columns = actions
        if init_prefs is not None:
            self.theta[:] = init_prefs               # copy into every row

    def probs(self, obs: int) -> np.ndarray:
        """pi(. | obs): the probability of each action, shape (n_actions,)."""
        return softmax(self.theta[obs])              # grab row obs, turn it into chances

    def select_action(self, obs: int) -> int:
        """Sample an action from pi(. | obs). Not the most likely one: a sample."""
        return int(self.rng.choice(self.n_actions, p=self.probs(obs)))

    def grad_log_prob(self, obs: int, action: int) -> np.ndarray:
        """The gradient of ln pi(action | obs) with respect to theta.

        Same shape as theta. Work out what it is for a softmax policy on paper first
        (S&B eq. 13.9 gives the linear-features version; a table is the special case
        where each feature is "this observation and this action").
        """
        grad = np.zeros_like(self.theta)        # one slot per dial in theta, all 0
        did = np.zeros(self.n_actions)
        did[action] = 1.0                       # what we did: a 1 in the pressed button's slot
        grad[obs] = did - self.probs(obs)       # row obs: what we did minus what we expected
        return grad                             # every other row stays 0

    def update(self, episode: Sequence[Step]) -> None:
        """One REINFORCE update from a finished episode (S&B 13.3, the boxed algorithm).

        `episode` is the list of (obs, action, reward), in order. For every step t,
        theta moves by step_size * G_t * grad ln pi(A_t | S_t).

        Compute every gradient with the policy that played the episode (theta before
        this update), then apply. The book's box updates theta inside the loop instead;
        for a small step size the two barely differ, and batched methods like PPO
        work the way we do here.
        """
        rewards = [reward for _, _, reward in episode]          # the replay's scoreboard
        returns = discounted_returns(rewards, gamma=1.0)        # G_t for every step
        delta = np.zeros_like(self.theta)                       # running total of nudges
        for (obs, action, _), g in zip(episode, returns):       # every step with its G
            delta += self.step_size * g * self.grad_log_prob(obs, action)  # step_size × G × push
        self.theta += delta                                     # change theta once, after the game


class REINFORCEBaselineAgent(REINFORCEAgent):
    """REINFORCE with a learned baseline (S&B 13.4): grade each move against what usually happens.

    Everything REINFORCEAgent has (theta, probs, select_action, grad_log_prob) is inherited
    unchanged. What's new is a critic `v`: one number per observation, the G the agent
    usually gets from there. The update nudges by (G - v) instead of G, so a move followed
    by a better-than-usual return gets pushed up, and a worse-than-usual one down.

    Args (on top of REINFORCEAgent's):
        baseline_step_size: how fast v moves toward each new G (like the bandit's step size).
        init_value: the starting value of v for every observation. Default 0.

    Public attributes:
        v: float array, shape (n_obs,). The critic's guess of G for each observation.
    """

    def __init__(
        self,
        n_obs: int,
        n_actions: int,
        step_size: float,
        baseline_step_size: float,
        init_prefs: Sequence[float] | None = None,
        init_value: float = 0.0,
        seed: int | None = None,
    ) -> None:
        # the actor: run REINFORCEAgent's own setup (theta table + the agent's dice)
        super().__init__(n_obs, n_actions, step_size, init_prefs=init_prefs, seed=seed)
        # the critic: how fast the bar moves, and the bar itself (one "usual G" per obs)
        self.baseline_step_size = baseline_step_size
        self.v = np.full(n_obs, float(init_value))

    def update(self, episode: Sequence[Step]) -> None:
        """REINFORCE with baseline from a finished episode.

        1. G for every step, as before.
        2. delta_t = G_t - v[obs_t]: better (+) or worse (-) than usual. Use v as it was
           before this update for every step.
        3. theta moves by step_size * delta_t * grad ln pi(A_t | S_t), summed and applied once.
        4. Then the critic learns, one step at a time, in order:
           v[obs_t] += baseline_step_size * (G_t - v[obs_t])   (the bandit's update)
        """
        rewards = [reward for _, _, reward in episode]
        returns = discounted_returns(rewards, gamma=1.0)        # G_t for every step

        # job 1: grade each move against the bar (as it was during the game), nudge theta once
        delta = np.zeros_like(self.theta)
        for (obs, action, _), g in zip(episode, returns):
            check = g - self.v[obs]                             # better (+) or worse (-) than usual
            delta += self.step_size * check * self.grad_log_prob(obs, action)
        self.theta += delta

        # job 2: move the bar toward what actually happened, one step at a time
        for (obs, _, _), g in zip(episode, returns):
            self.v[obs] += self.baseline_step_size * (g - self.v[obs])
