"""A 2v2 or 2v3 team that plans ahead instead of learning, to measure what passing is worth.

Every few steps it makes up a set of random plans ("player 1 kicks at this spot this hard while
player 0 runs there"), plays each one forward in a copy of the game, and follows the plan that
ends best. The same planner can be told not to pass: it then skips every plan in which one
teammate kicks the ball and the other gets it. Both versions draw the same kinds of plans and
look equally far ahead, so the difference between them is what passing is worth to this player.
A third version is a control: it loses the same number of plans, but picked at random.

It sees the whole game state and imagines how the opponents will move with `model`, so it is
a measuring tool, not a fair opponent for a trained network.
"""
from __future__ import annotations

import numpy as np

from envs.scripted import ScriptedPlayer
from envs.soccer import (BACK, FORWARD, HARD, LEFT, N_KICKS, N_TURNS, NO_KICK, RIGHT, SOFT, STAY,
                         TURN_LEFT, TURN_NONE, TURN_RIGHT, SoccerEnv, _wrap)
from envs.passes import MIN_TRAVEL

STATE = ("pos", "vel", "heading", "ball_pos", "ball_vel", "used", "launch", "kick_team", "last_touch", "t")
_AHEAD = np.arange(0, 2.01, 0.2)  # seconds


class RelayTracker:
    """Did a kick by one teammate reach the other? Broader than passes.PassTracker: wall bounces
    and balls heading for the goal count too, so a planner told not to pass can't hide behind them."""

    def __init__(self, n: int) -> None:
        self.kicker, self.spot = np.full(n, -1), np.zeros((n, 2))

    def update(self, team: np.ndarray, info: dict) -> np.ndarray:
        """Returns the team that completed a relay on this step, -1 if none."""
        t, who = np.append(team, -1), info["last_touch"]
        touched, kicked = info["touched"].any(1), info["kicked"].any(1)
        far = np.linalg.norm(info["prev_ball_pos"] - self.spot, axis=1) >= MIN_TRAVEL
        ok = touched & (self.kicker >= 0) & (who != self.kicker) & (t[who] == t[self.kicker]) & far
        out = np.where(ok, t[self.kicker], -1)
        self.kicker = np.where(kicked, info["kicked"].argmax(1), np.where(touched, -1, self.kicker))
        self.spot = np.where(kicked[:, None], info["prev_ball_pos"], self.spot)
        return out


def go(env: SoccerEnv, p, goal, face, near) -> tuple:
    """Move player p (B,) toward `goal` (B, 2); within reach of it (`near`) face `face` instead."""
    cfg, r = env.cfg, np.arange(env.n_envs)
    d = goal - env.pos[r, p] - env.vel[r, p] * cfg.player_accel_time
    dist, th, tr = np.linalg.norm(d, axis=1), env.heading[r, p], cfg.turn_rate
    err = _wrap(np.where(near, face, np.arctan2(d[:, 1], d[:, 0])) - th)
    turn = np.where(err > tr / 2, TURN_LEFT, np.where(err < -tr / 2, TURN_RIGHT, TURN_NONE))
    th = th + np.where(turn == TURN_LEFT, tr, np.where(turn == TURN_RIGHT, -tr, 0))
    u = d / np.maximum(dist, 1e-9)[:, None]
    fwd, left = np.cos(th) * u[:, 0] + np.sin(th) * u[:, 1], np.cos(th) * u[:, 1] - np.sin(th) * u[:, 0]
    speed = np.stack([np.zeros_like(fwd), fwd, -cfg.back_speed_frac * fwd,
                      cfg.strafe_speed_frac * left, -cfg.strafe_speed_frac * left])
    move = np.array([STAY, FORWARD, BACK, LEFT, RIGHT])[speed.argmax(0)]
    return np.where(dist < 0.1, STAY, move), turn, th


def arrival(env: SoccerEnv, p) -> tuple:
    """(seconds until player p can reach the ball, where the ball is then), ignoring walls."""
    r, drag = np.arange(env.n_envs), env.cfg.ball_drag
    roll = (1 - np.exp(-drag * _AHEAD)) / drag
    spots = env.ball_pos[:, None] + env.ball_vel[:, None] * roll[None, :, None]
    lim = np.array([env._bx, env._by])
    spots = np.clip(spots, -lim, lim)
    gap = np.linalg.norm(spots - env.pos[r, p][:, None], axis=-1) - env._reach
    ok = gap <= env.cfg.player_speed * _AHEAD
    k = np.where(ok.any(1), ok.argmax(1), len(_AHEAD) - 1)
    return np.where(ok.any(1), _AHEAD[k], 2 + np.maximum(gap[:, -1], 0) / env.cfg.player_speed), spots[r, k]


def play_ball(env: SoccerEnv, p, target, power) -> np.ndarray:
    """Player p (B,) gets to the ball and kicks it at `target` (B, 2) with `power` (B,)."""
    r = np.arange(env.n_envs)
    _, ball = arrival(env, p)
    to = target - ball
    aim = np.arctan2(to[:, 1], to[:, 0])
    u = np.stack([np.cos(aim), np.sin(aim)], 1)
    me = env.pos[r, p]
    near = np.linalg.norm(env.ball_pos - me, axis=1) < 1.3
    move, turn, th = go(env, p, ball - 0.55 * u, aim, near)
    d = env.ball_pos - me
    can = (np.linalg.norm(d, axis=1) <= env._reach - 0.02) & (d[:, 0] * np.cos(th) + d[:, 1] * np.sin(th) > 0)
    kick = np.where(can & (np.abs(_wrap(th - aim)) <= env.cfg.turn_rate / 2 + 1e-6), power, NO_KICK)
    return (move * N_TURNS + turn) * N_KICKS + kick


def run_to(env: SoccerEnv, p, spot) -> np.ndarray:
    """Player p (B,) runs to `spot` (B, 2), then watches the ball."""
    d = env.ball_pos - env.pos[np.arange(env.n_envs), p]
    near = np.linalg.norm(spot - env.pos[np.arange(env.n_envs), p], axis=1) < 0.4
    move, turn, _ = go(env, p, spot, np.arctan2(d[:, 1], d[:, 0]), near)
    return (move * N_TURNS + turn) * N_KICKS + NO_KICK


class Planner:
    """Plays team 0 (players 0 and 1).

    Args:
        passing: "yes"; "no" skips plans where a kick by one teammate reaches the other;
            "control" skips as many plans as "no" would, picked at random.
        plans: how many plans it tries each time, per game.
        horizon: how many steps ahead it plays each one.
        every: how many steps it follows a plan before thinking again.
        model: how it imagines the opponents. It can be wrong about them.
    """

    def __init__(self, passing: str = "yes", plans: int = 48, horizon: int = 30, every: int = 4, seed: int = 0,
                 model=None) -> None:
        if passing not in ("yes", "no", "control"):
            raise ValueError(f"passing must be yes, no or control, got {passing!r}")
        self.passing, self.K, self.H, self.every = passing, plans, horizon, every
        self.rng, self.model = np.random.default_rng(seed), model or ScriptedPlayer()
        self.sim, self.plan, self.tracker = None, None, None

    def _draw(self, env: SoccerEnv) -> dict:
        """K random plans per game, as arrays of length B * K."""
        B, K, rng, n = env.n_envs, self.K, self.rng, env.n_envs * self.K
        t = np.stack([arrival(env, np.full(B, p))[0] for p in (0, 1)], 1)
        first = np.repeat(t.argmin(1), K)
        handler = np.where(rng.random(n) < 0.8, first, 1 - first)
        lim = np.array([env._px, env._py])
        ball = np.repeat(env.ball_pos, K, 0)
        kind = rng.random(n)
        angle, dist = rng.uniform(-np.pi, np.pi, n), rng.uniform(2, 5, n)
        anywhere = ball + np.stack([np.abs(np.cos(angle)), np.sin(angle)], 1) * dist[:, None]
        goal = np.stack([np.full(n, env._hl), rng.uniform(-0.9, 0.9, n) * env._ghw], 1)
        run = np.stack([rng.uniform(-3, 5, n), rng.uniform(-3.2, 3.2, n)], 1)
        return {"handler": handler, "at_mate": kind < 0.35, "lead": rng.uniform(0, 1, n),
                "target": np.where((kind > 0.7)[:, None], goal, np.clip(anywhere, -lim, lim)),
                "power": rng.integers(SOFT, HARD + 1, n), "run": run}

    def _act(self, env: SoccerEnv, plan: dict, kicked: np.ndarray) -> np.ndarray:
        """What both players do under the plan; once its kick is made (`kicked`), the one who can
        get to the ball first plays it at goal and the other keeps running to the spot."""
        n, r = env.n_envs, np.arange(env.n_envs)
        left = env._touches_left() > 0
        t = np.stack([arrival(env, np.full(n, p))[0] + 99 * ~left[:, p] for p in (0, 1)], 1)
        h = np.where(kicked, t.argmin(1), plan["handler"])
        mate = env.pos[r, 1 - h]
        target = np.where(plan["at_mate"][:, None], mate + plan["lead"][:, None] * (plan["run"] - mate), plan["target"])
        goal = np.array([env._hl, 0.0])
        close = np.linalg.norm(env.ball_pos - goal, axis=1) < (env.cfg.shot_range or 4.0)
        target = np.where(kicked[:, None], goal, target)
        power = np.where(kicked, np.where(close, HARD, SOFT), plan["power"])
        out = np.empty((n, 2), dtype=np.int64)
        out[r, h] = play_ball(env, h, target, power)
        out[r, 1 - h] = run_to(env, 1 - h, plan["run"])
        return out

    def _think(self, env: SoccerEnv) -> None:
        B, K = env.n_envs, self.K
        n = B * K
        if self.sim is None:
            self.sim = SoccerEnv(env.cfg, n, 0, auto_reset=False)
        sim, plan = self.sim, self._draw(env)
        if self.plan is not None:  # always reconsider what it is already doing
            for k in plan:
                plan[k][::K] = self.plan[k]
        for k in STATE:
            getattr(sim, k)[:] = np.repeat(getattr(env, k), K, 0)
        relay = RelayTracker(n)
        relay.kicker, relay.spot = np.repeat(self.tracker.kicker, K), np.repeat(self.tracker.spot, K, 0)
        kicked = np.zeros(n, bool)
        kicked[::K] = self.kicked
        value, over, passed = np.zeros(n), np.zeros(n, bool), np.zeros(n, bool)
        foes = np.arange(2, env.n_players)
        act = np.empty((n, env.n_players), dtype=np.int64)
        for s in range(self.H):
            act[:, :2], act[:, 2:] = self._act(sim, plan, kicked), self.model.act(sim, foes)
            info = sim._advance(act)
            passed |= ~over & (relay.update(sim.team, info) == 0)
            kicked |= info["kicked"][np.arange(n), plan["handler"]]
            new = info["goal"] & ~over
            value[new] = np.where(info["scoring_team"][new] == 0, 1, -1) * 0.99 ** s
            over |= new
        # no goal yet: a little better with the ball up the field and us nearer to it than them
        d = np.linalg.norm(sim.ball_pos[:, None] - sim.pos, axis=-1)
        ours = d[:, 2:].min(1) - d[:, :2].min(1)
        value = np.where(over, value, 0.25 * sim.ball_pos[:, 0] / env._hl + 0.15 * np.tanh(ours))
        if self.passing == "control":
            passed = self.rng.permuted(passed.reshape(B, K), axis=1).ravel()
        if self.passing != "yes":
            value -= 10.0 * passed
        best = np.arange(B) * K + value.reshape(B, K).argmax(1)
        self.plan = {k: v[best].copy() for k, v in plan.items()}
        self.kicked = self.kicked & (best % K == 0)

    def act(self, env: SoccerEnv, players) -> np.ndarray:
        if self.plan is None:
            self.tracker, self.kicked = RelayTracker(env.n_envs), np.zeros(env.n_envs, bool)
            self.step = 0
        if self.step % self.every == 0:
            self._think(env)
        self.step += 1
        return self._act(env, self.plan, self.kicked)

    def saw(self, env: SoccerEnv, info: dict) -> np.ndarray:
        """Tell it what happened in the step. Returns the team that completed a relay, -1 if none."""
        self.kicked |= info["kicked"][np.arange(env.n_envs), self.plan["handler"]]
        return self.tracker.update(env.team, info)
