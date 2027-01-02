"""What counts as a pass in 2v2, and rewards that use it.

A pass: a player kicks the ball and the next player to touch it is their teammate, when
    - the ball travelled at least MIN_TRAVEL (closer than that is a bump),
    - it didn't bounce off a wall on the way (that could be luck), and
    - the kick wasn't heading into the goal they attack (that's a shot, and a rebound), unless
      it was too far out for a goal to count (SoccerConfig.shot_range).
An opponent's touch in between always breaks it.
"""
from __future__ import annotations

import numpy as np

from envs.soccer import SoccerEnv, sparse_goal_reward

MIN_TRAVEL = 1.0


def is_shot(env: SoccerEnv, ball, direction, sign=1.0) -> np.ndarray:
    """Is the ball, moving in `direction` (B, 2) from `ball` (B, 2), headed into the goal at
    x = sign * L/2?"""
    dx, dy = direction[:, 0] * sign, direction[:, 1]
    y = ball[:, 1] + (env._hl - ball[:, 0] * sign) / np.where(dx > 1e-9, dx, 1.0) * dy
    return (dx > 1e-9) & (np.abs(y) < env._ghw)


class PassTracker:
    """Follows the ball in every game. Call update(env, info) once after each step.

    passed (B,): the passer's team if a pass was completed on this step, else -1.
    lost (B,): the kicker's team if an opponent got their kick instead, else -1.
    buildup (B,): the team that has completed a pass since the other team last touched it, else -1.
    """

    def __init__(self, n_envs: int) -> None:
        self.kicker = np.full(n_envs, -1)
        self.spot = np.zeros((n_envs, 2))
        self.spoiled = np.zeros(n_envs, bool)
        self.buildup = np.full(n_envs, -1)

    def update(self, env: SoccerEnv, info: dict) -> None:
        B = env.n_envs
        new = env.t == 1  # first step of a new game: forget the last one
        self.kicker[new], self.buildup[new] = -1, -1
        team = np.append(env.team, -1)  # team[-1] is "nobody"
        touched, who = info["touched"].any(1), info["last_touch"]
        before, now = team[self.kicker], team[who]
        moved_on = touched & (self.kicker >= 0) & (who != self.kicker)
        far = np.linalg.norm(info["prev_ball_pos"] - self.spot, axis=1) >= MIN_TRAVEL
        ok = moved_on & (before == now) & far & ~self.spoiled
        self.passed = np.where(ok, before, -1)
        self.lost = np.where(moved_on & (before != now), before, -1)
        self.buildup = np.where(ok, before, np.where(touched & (now != self.buildup), -1, self.buildup))

        kicked = info["kicked"].any(1)
        self.kicker = np.where(kicked, info["kicked"].argmax(1), np.where(touched, -1, self.kicker))
        self.spot = np.where(kicked[:, None], info["prev_ball_pos"], self.spot)
        k = np.maximum(self.kicker, 0)
        h = env.heading[np.arange(B), k]
        shot = is_shot(env, self.spot, np.stack([np.cos(h), np.sin(h)], 1), env.team_sign[k])
        if env.cfg.shot_range is not None:
            goal = np.stack([env.team_sign[k] * env._hl, np.zeros(B)], 1)
            shot &= np.linalg.norm(self.spot - goal, axis=1) <= env.cfg.shot_range
        self.spoiled = np.where(kicked, shot, self.spoiled | info["wall_bounce"])


class PassReward:
    """The team reward, changed so that passing pays.

    Args:
        solo: what a goal is worth to the scoring team without a pass in the build-up (1 after one).
        bonus: paid to both teammates for their team's first pass of each game. Only the
            first, so it can't be farmed by passing back and forth.
    Conceding always costs 1.
    """

    def __init__(self, solo: float = 1.0, bonus: float = 0.0) -> None:
        self.solo, self.bonus, self.tracker = solo, bonus, None

    def __call__(self, env: SoccerEnv, info: dict) -> np.ndarray:
        if self.tracker is None:
            self.tracker = PassTracker(env.n_envs)
            self.paid = np.zeros((env.n_envs, 2), bool)
        self.paid[env.t == 1] = False
        self.tracker.update(env, info)
        shared = sparse_goal_reward(env, info)
        assisted = self.tracker.buildup == info["scoring_team"]
        reward = np.where((shared > 0) & ~assisted[:, None], self.solo, shared)
        g = np.flatnonzero(self.tracker.passed >= 0)
        first = g[~self.paid[g, self.tracker.passed[g]]]
        reward[first] += self.bonus * (env.team[None, :] == self.tracker.passed[first, None])
        self.paid[first, self.tracker.passed[first]] = True
        return reward
