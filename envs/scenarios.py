"""1v1 games that start in a chosen part of the field, so an agent practises every situation.

Zones are named from team 0's side. In the box zones the attacker has the ball at its
feet in half the games; in the other half the ball is loose.

    our_box     the ball is near the goal team 0 defends, the opponent attacks
    midfield    a loose ball around the centre
    their_box   the ball is near the goal team 0 attacks, team 0 attacks
    kickoff     the normal 1v1 start
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from envs.soccer import STAGES, SoccerConfig, SoccerEnv

ZONES = ("our_box", "midfield", "their_box", "kickoff")
TRAIN_MIX = {"our_box": 0.3, "midfield": 0.3, "their_box": 0.2, "kickoff": 0.2}


class ScenarioEnv(SoccerEnv):
    """A 1v1 SoccerEnv whose games start in zones drawn from `mix` (zone -> probability).
    `zone` holds each running game's zone, as an index into ZONES."""

    def __init__(self, n_envs: int, seed=0, *, mix: dict | None = None, controlled=(0,), opponent=None, **kw) -> None:
        mix = TRAIN_MIX if mix is None else mix
        if set(mix) - set(ZONES) or abs(sum(mix.values()) - 1) > 1e-9:
            raise ValueError(f"mix must give probabilities over {ZONES} that sum to 1, got {mix}")
        self.weights = np.array([mix.get(z, 0.0) for z in ZONES])
        self.zone = np.zeros(n_envs, dtype=np.int64)
        super().__init__(replace(SoccerConfig(), **STAGES["1v1"]), n_envs, seed,
                         controlled=list(controlled), opponent=opponent, **kw)

    def _kickoff(self, g: int) -> None:
        rng = self._rngs[g]
        zone = ZONES[rng.choice(len(ZONES), p=self.weights)]
        self.zone[g] = ZONES.index(zone)
        if zone == "kickoff":
            return super()._kickoff(g)
        cfg = self.cfg
        side = {"our_box": -1.0, "midfield": 0.0, "their_box": 1.0}[zone]
        attacker = 1 if zone == "our_box" else 0
        at_feet = side != 0 and rng.random() < 0.5
        for _ in range(1000):
            if side == 0:
                ball = np.array([rng.uniform(-1.5, 1.5), rng.uniform(-2.5, 2.5)])
                pos = np.stack([rng.uniform([-4, -3], [1.5, 3]), rng.uniform([-1.5, -3], [4, 3])])
            else:
                ball = np.array([side * rng.uniform(2.8, 4.8), rng.uniform(-2.2, 2.2)])
                pos = np.empty((2, 2))
                pos[1 - attacker] = side * rng.uniform(2.5, 5.4), rng.uniform(-2.2, 2.2)
                pos[attacker] = side * rng.uniform(0.5, 4.5), rng.uniform(-3, 3)
            head = rng.uniform(-np.pi, np.pi, size=2)
            if at_feet:  # just behind the ball, facing the goal it attacks
                aim = np.arctan2(-ball[1], side * self._hl - ball[0]) + rng.uniform(-0.4, 0.4)
                pos[attacker] = ball - 0.6 * np.array([np.cos(aim), np.sin(aim)])
                head[attacker] = (aim + np.pi) % (2 * np.pi) - np.pi
            gap = cfg.player_radius + cfg.ball_radius
            ok = (np.linalg.norm(pos - ball, axis=1).min() >= gap
                  and np.linalg.norm(pos[0] - pos[1]) >= 2 * cfg.player_radius + 0.1
                  and (np.abs(pos) <= [self._px, self._py]).all() and (np.abs(pos).sum(1) <= self._pc).all()
                  and np.abs(ball).sum() <= self._bc)
            if ok:
                break
        else:
            raise RuntimeError(f"could not place a {zone} start")
        self.pos[g], self.heading[g], self.vel[g] = pos, head, 0.0
        self.ball_pos[g], self.ball_vel[g] = ball, 0.0
