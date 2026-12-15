"""The short corridor with switched actions (Sutton & Barto, Example 13.1).

Three squares, then the goal:

    [ 0 ] [ 1 ] [ 2 ] [ G ]
    start  swapped

Every step costs -1. In squares 0 and 2, LEFT and RIGHT do what they say (LEFT in
square 0 bumps the wall and stays put). In square 1 they are swapped. The agent gets
the same observation in every square, so it can't tell where it is. Any policy that
always picks the same action loops forever; the best policy is random, going RIGHT
with probability 2 - sqrt(2) (about 0.586), for an average return of about -11.66.
"""
from __future__ import annotations

import math

import numpy as np

LEFT, RIGHT = 0, 1
GOAL = 3


class ShortCorridor:
    """Episodic corridor. Observation is always 0; the true square is `self.state`.

    step() returns (obs, reward, terminated, truncated):
        terminated: reached the goal, so the episode really ended.
        truncated: cut off after max_steps without reaching the goal.
    """

    n_obs = 1
    n_actions = 2

    def __init__(self, max_steps: int = 1000) -> None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.max_steps = max_steps
        self.state = 0
        self.t = 0
        self.done = True

    def reset(self) -> int:
        self.state = 0
        self.t = 0
        self.done = False
        return 0

    def step(self, action: int):
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        if action not in (LEFT, RIGHT):
            raise ValueError(f"action must be {LEFT} (left) or {RIGHT} (right), got {action}")
        moves_right = (action == RIGHT) != (self.state == 1)  # square 1 swaps the actions
        self.state = self.state + 1 if moves_right else max(self.state - 1, 0)
        self.t += 1
        terminated = self.state == GOAL
        truncated = not terminated and self.t >= self.max_steps
        self.done = terminated or truncated
        return 0, -1.0, terminated, truncated


def corridor_value(p_right: float) -> float:
    """Exact expected return from the start for a policy that goes RIGHT with
    probability p_right in every square (no step limit). -inf if it never finishes."""
    p = float(p_right)
    if not 0.0 < p < 1.0:
        return -math.inf
    # Bellman equations for squares 0, 1, 2:
    #   V0 = -1 + p V1 + (1-p) V0
    #   V1 = -1 + p V0 + (1-p) V2      (swapped square)
    #   V2 = -1 + (1-p) V1             (RIGHT reaches the goal, worth 0)
    a = np.array([[p, -p, 0.0], [-p, 1.0, -(1 - p)], [0.0, -(1 - p), 1.0]])
    return float(np.linalg.solve(a, -np.ones(3))[0])


OPTIMAL_P_RIGHT = 2.0 - math.sqrt(2.0)
OPTIMAL_VALUE = corridor_value(OPTIMAL_P_RIGHT)
