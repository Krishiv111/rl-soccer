"""Opponents for 1v1: past copies of the agent, a mix of several, and test-only players."""
from __future__ import annotations

import numpy as np
import torch

from envs.scripted import ScriptedPlayer
from envs.soccer import (FORWARD, N_ACTIONS, N_KICKS, N_TURNS, NO_KICK, OBS_FIXED, STAY, TURN_LEFT, TURN_NONE,
                         TURN_RIGHT, SoccerEnv, _wrap)


def slots_of(obs_dim: int) -> tuple:
    """(teammate slots, opponent slots) of a network that reads obs_dim numbers."""
    return {20: (0, 1), 30: (1, 2), 40: (2, 3)}[obs_dim]


def kept_columns(small: int, big: int) -> np.ndarray:
    """Where a `small` observation sits inside a `big` one: same start, fewer player slots."""
    (m, o), (M, _) = slots_of(small), slots_of(big)
    return np.r_[0:OBS_FIXED + 5 * m, OBS_FIXED + 5 * M:OBS_FIXED + 5 * (M + o)]


class NetPlayer:
    """A trained (or half-trained) policy network playing any seat. In a game with more players
    than it was trained with, it doesn't see the extra ones; with fewer, it sees empty slots."""

    def __init__(self, actor) -> None:
        self.actor = actor

    @torch.no_grad()
    def act(self, env: SoccerEnv, players, games=slice(None)) -> np.ndarray:
        obs = env.observe(players)[games]
        size = self.actor.net[0].in_features
        if size < obs.shape[-1]:
            obs = np.ascontiguousarray(obs[..., kept_columns(size, obs.shape[-1])])
        elif size > obs.shape[-1]:  # fewer players than in training: leave their slots empty
            full = np.zeros((*obs.shape[:-1], size), dtype=obs.dtype)
            full[..., kept_columns(obs.shape[-1], size)] = obs
            obs = full
        return self.actor(torch.from_numpy(obs)).sample().numpy()


def grow_input(weights: dict, small: int, big: int) -> dict:
    """A saved network that reads `small` numbers, rebuilt to read `big`. The new inputs start with
    weight 0, so at first it plays exactly as before."""
    old = weights["net.0.weight"]
    new = torch.zeros(old.shape[0], big)
    new[:, kept_columns(small, big)] = old
    return {**weights, "net.0.weight": new}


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
