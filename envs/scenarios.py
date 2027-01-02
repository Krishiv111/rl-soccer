"""1v1 and 2v2 games that start in a chosen part of the field, so an agent practises every situation.

Zones are named from team 0's side. In the box zones the attacker has the ball at its
feet in half the games; in the other half the ball is loose.

    our_box     the ball is near the goal team 0 defends, the opponent attacks
    midfield    a loose ball around the centre
    their_box   the ball is near the goal team 0 attacks, team 0 attacks
    kickoff     the normal start

In 2v2 the ball is always loose, and all four players start at random spots around it.
One more zone is for 2v2 only:

    pass_on     we have the ball close by (facing any way), an opponent blocks the way to goal, and the
                teammate is open further up the field
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from envs.soccer import STAGES, SoccerConfig, SoccerEnv, sparse_goal_reward

ZONES = ("our_box", "midfield", "their_box", "kickoff", "pass_on")
TRAIN_MIX = {"our_box": 0.3, "midfield": 0.3, "their_box": 0.2, "kickoff": 0.2}


class ScenarioEnv(SoccerEnv):
    """A SoccerEnv (1v1, or 2v2 with team_size=2) whose games start in zones drawn from `mix` (zone -> probability).
    n_opponents can outnumber us (default: team_size). max_touches, shot_range: see SoccerConfig.
    `zone` holds each running game's zone, as an index into ZONES."""

    def __init__(self, n_envs: int, seed=0, *, mix: dict | None = None, team_size: int = 1,
                 n_opponents: int | None = None, max_touches: int | None = None,
                 shot_range: float | None = None,
                 controlled=None, opponent=None, **kw) -> None:
        mix = TRAIN_MIX if mix is None else mix
        if set(mix) - set(ZONES) or abs(sum(mix.values()) - 1) > 1e-9:
            raise ValueError(f"mix must give probabilities over {ZONES} that sum to 1, got {mix}")
        self.weights = np.array([mix.get(z, 0.0) for z in ZONES])
        self.zone = np.zeros(n_envs, dtype=np.int64)
        cfg = replace(SoccerConfig(), **{**STAGES["1v1"], "n_team0": team_size,
                                        "n_team1": n_opponents or team_size,
                                        "max_touches": max_touches, "shot_range": shot_range})
        controlled = list(range(team_size)) if controlled is None else list(controlled)
        super().__init__(cfg, n_envs, seed, controlled=controlled, opponent=opponent, **kw)

    def _kickoff(self, g: int) -> None:
        rng = self._rngs[g]
        zone = ZONES[rng.choice(len(ZONES), p=self.weights)]
        self.zone[g] = ZONES.index(zone)
        if zone == "kickoff":
            return super()._kickoff(g)
        if zone == "pass_on":
            return self._pass_start(g, rng)
        if self.cfg.n_team0 > 1:
            return self._team_start(g, zone, rng)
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

    def _team_start(self, g: int, zone: str, rng) -> None:
        """A loose ball in the zone, with every player at a random spot within 4 of it."""
        cfg, P = self.cfg, self.n_players
        lim = np.array([self._px, self._py])
        for _ in range(5000):
            if zone == "midfield":
                ball = np.array([rng.uniform(-1.5, 1.5), rng.uniform(-2.5, 2.5)])
            else:
                side = -1.0 if zone == "our_box" else 1.0
                ball = np.array([side * rng.uniform(2.8, 4.8), rng.uniform(-2.2, 2.2)])
            pos = rng.uniform(np.maximum(ball - 4, -lim), np.minimum(ball + 4, lim), size=(P, 2))
            pairs = np.linalg.norm(pos[:, None] - pos[None], axis=-1)[np.triu_indices(P, 1)]
            if (np.linalg.norm(pos - ball, axis=1).min() >= cfg.player_radius + cfg.ball_radius + 0.1
                    and pairs.min() >= 2 * cfg.player_radius + 0.1
                    and (np.abs(pos).sum(1) <= self._pc).all() and np.abs(ball).sum() <= self._bc):
                break
        else:
            raise RuntimeError(f"could not place a {zone} start")
        self.pos[g], self.heading[g] = pos, rng.uniform(-np.pi, np.pi, size=P)
        self.vel[g], self.ball_pos[g], self.ball_vel[g] = 0.0, ball, 0.0

    def _pass_start(self, g: int, rng) -> None:
        if self.cfg.n_team0 != 2:
            raise ValueError("pass_on needs team_size=2")
        cfg = self.cfg
        lim = np.array([self._px, self._py])
        for _ in range(5000):
            ball = np.array([rng.uniform(-2.0, 2.5), rng.uniform(-2.5, 2.5)])
            goal = np.array([self._hl, 0.0]) - ball
            goal /= np.linalg.norm(goal)
            a = rng.uniform(0.4, 1.3) * rng.choice([-1, 1]) + np.arctan2(goal[1], goal[0])
            to_mate = np.array([np.cos(a), np.sin(a)])
            mate = ball + rng.uniform(2.0, 4.0) * to_mate
            passer = ball - 0.6 * to_mate
            blocker = ball + rng.uniform(0.9, 1.8) * goal
            others = ball + rng.uniform(-4, 4, (self.n_players - 3, 2))
            pos = np.concatenate([[passer, mate, blocker], others])
            t = np.clip((others - ball) @ to_mate, 0, 4)[:, None]  # keep the passing lane open
            lane = np.linalg.norm(others - ball - t * to_mate, axis=1).min()
            pairs = np.linalg.norm(pos[:, None] - pos[None], axis=-1)[np.triu_indices(self.n_players, 1)]
            if (pairs.min() >= 2 * cfg.player_radius + 0.1 and lane > 1.2 and np.linalg.norm(others - mate, axis=1).min() > 1.5
                    and np.linalg.norm(others - ball, axis=1).min() > 1.5
                    and (np.abs(pos) <= lim).all() and (np.abs(pos).sum(1) <= self._pc).all()):
                break
        else:
            raise RuntimeError("could not place a pass_on start")
        # either teammate can have the ball, unless we only control one: then it's always that one
        order = rng.permutation(2) if len(self.controlled) == 2 else np.array([0, 1])
        self.pos[g, order], self.pos[g, 2:] = pos[:2], pos[2:]
        self.heading[g] = rng.uniform(-np.pi, np.pi, self.n_players)
        self.vel[g], self.ball_pos[g], self.ball_vel[g] = 0.0, ball, 0.0


def team_reward(env: SoccerEnv, info: dict) -> np.ndarray:
    """Shared: every player on the scoring team gets +1, every player on the other team -1."""
    return sparse_goal_reward(env, info)


def individual_reward(env: SoccerEnv, info: dict) -> np.ndarray:
    """Selfish: only the player who touched the ball last gets the +1. Conceding still
    costs everyone on that team 1. An own goal gives nobody a +1."""
    shared = sparse_goal_reward(env, info)
    scorer = np.arange(env.n_players)[None, :] == info["last_touch"][:, None]
    return np.where(shared > 0, shared * scorer, shared)


REWARDS = {"team": team_reward, "individual": individual_reward}
