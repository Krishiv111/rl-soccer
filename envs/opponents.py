"""Opponents for 1v1: past copies of the agent, a mix of several, and test-only players."""
from __future__ import annotations

import numpy as np
import torch

from envs.scripted import ScriptedPlayer
from envs.soccer import (FORWARD, N_ACTIONS, N_KICKS, N_TURNS, NO_KICK, STAY, TURN_LEFT, TURN_NONE,
                         TURN_RIGHT, SoccerEnv, _wrap)


class NetPlayer:
    """A trained (or half-trained) policy network playing any seat."""

    def __init__(self, actor) -> None:
        self.actor = actor

    @torch.no_grad()
    def act(self, env: SoccerEnv, players, games=slice(None)) -> np.ndarray:
        return self.actor(torch.from_numpy(env.observe(players)[games])).sample().numpy()


class MixedOpponent:
    """A different opponent in different games. `who[g]` is the index of game g's opponent."""

    def __init__(self, opponents: list, who: np.ndarray) -> None:
        self.opponents, self.who = list(opponents), np.asarray(who)

    def act(self, env: SoccerEnv, players) -> np.ndarray:
        out = np.empty((env.n_envs, len(players)), dtype=np.int64)
        for k, opponent in enumerate(self.opponents):
            games = np.flatnonzero(self.who == k)
            if len(games) == 0:
                continue
            if isinstance(opponent, NetPlayer):
                out[games] = opponent.act(env, players, games)
            else:
                out[games] = opponent.act(env, players)[games]
        return out


class Keeper:
    """Test only, never trained against. Guards its goal, and plays the ball only when it's close."""

    def __init__(self, guard: float = 1.0, close: float = 2.0) -> None:
        self.guard, self.close, self.attack = guard, close, ScriptedPlayer()

    def act(self, env: SoccerEnv, players) -> np.ndarray:
        players = np.asarray(players, dtype=np.intp)
        p, th = env.pos[:, players], env.heading[:, players]
        ball = env.ball_pos[:, None]
        goal = np.stack([-env.team_sign[players] * env._hl, np.zeros(len(players))], -1)
        line = ball - goal
        spot = goal + line / np.maximum(np.linalg.norm(line, axis=-1, keepdims=True), 1e-9) * self.guard
        d = spot - p
        far = np.linalg.norm(d, axis=-1) > 0.2
        want = np.where(far, np.arctan2(d[..., 1], d[..., 0]), np.arctan2(*(ball - p)[..., ::-1].transpose(2, 0, 1)))
        err, tr = _wrap(want - th), env.cfg.turn_rate
        turn = np.where(err > tr / 2, TURN_LEFT, np.where(err < -tr / 2, TURN_RIGHT, TURN_NONE))
        move = np.where(far & (np.abs(err) < 0.8), FORWARD, STAY)
        hold = (move * N_TURNS + turn) * N_KICKS + NO_KICK
        near = np.linalg.norm(ball - p, axis=-1) < self.close
        return np.where(near, self.attack.act(env, players), hold)


class StandStill:
    """An opponent that only gets in the way, for drills."""

    def act(self, env: SoccerEnv, players) -> np.ndarray:
        return np.full((env.n_envs, len(players)), (STAY * N_TURNS + TURN_NONE) * N_KICKS + NO_KICK)


class RandomPlayer:
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, env: SoccerEnv, players) -> np.ndarray:
        return self.rng.integers(0, N_ACTIONS, (env.n_envs, len(players)))
