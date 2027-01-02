"""Count passes in 2v2, for a trained team and for teams that can't be passing on purpose.

    uv run python -m experiments.passing results/2v2/team_s0/model.pt

A pass: a player kicks the ball and the next player to touch it is their teammate, when
    - the ball travelled at least 1 unit (closer than that is a bump),
    - it didn't bounce off a wall on the way (that could be luck), and
    - the kick wasn't heading into the goal they attack (that's a shot, and a rebound).
An opponent's touch in between always breaks it. An assisted goal comes after a pass with
no opponent touch in between.

A pass by that rule can still be lucky. So `aim_check` asks whether kicks follow the
teammate: it freezes real moments where a player can kick, moves the teammate to a random
spot, and plays on until the kick. "at teammate" is the share of kicks within 20 degrees of
where the teammate really is, "at nobody" the same for a second random spot where nobody
stands. Aiming on purpose makes the first clearly bigger than the second.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from envs.opponents import NetPlayer, RandomPlayer
from envs.scenarios import ScenarioEnv
from envs.scripted import ScriptedPlayer
from envs.soccer import FORWARD, MEDIUM, N_KICKS, N_TURNS, NO_KICK, STAY, TURN_LEFT, TURN_NONE, TURN_RIGHT, _wrap
from experiments.report_card import load_actor

MIN_TRAVEL = 1.0
AIM_CONE = np.deg2rad(20)


def is_shot(env, ball, direction) -> np.ndarray:
    """Is the ball, moving in `direction` (B, 2) from `ball` (B, 2), headed into the goal team 0 attacks?"""
    dx, dy = direction[:, 0], direction[:, 1]
    y = ball[:, 1] + (env._hl - ball[:, 0]) / np.where(dx > 1e-9, dx, 1.0) * dy
    return (dx > 1e-9) & (np.abs(y) < env._ghw)


class Passer:
    """A check for aim_check: always turns to its teammate and passes. 2v2 only."""

    def act(self, env, players) -> np.ndarray:
        players = np.asarray(players)
        me, mate = env.pos[:, players], env.pos[:, players ^ 1]
        ball = env.ball_pos[:, None] - me
        reach = np.linalg.norm(ball, axis=-1) <= env._reach
        to = np.where(reach[..., None], mate - me, ball)
        err, tr = _wrap(np.arctan2(to[..., 1], to[..., 0]) - env.heading[:, players]), env.cfg.turn_rate
        turn = np.where(err > tr / 2, TURN_LEFT, np.where(err < -tr / 2, TURN_RIGHT, TURN_NONE))
        kick = np.where(reach & (np.abs(err) < tr), MEDIUM, NO_KICK)
        return (np.where(reach, STAY, FORWARD) * N_TURNS + turn) * N_KICKS + kick


def count_passes(team, opponent, n_games: int = 1000, seed: int = 60_000, zone: str = "kickoff") -> dict:
    """Play one game per seed with `team` (anything with act) as team 0; per-game numbers."""
    env = ScenarioEnv(n_games, seed, mix={zone: 1.0}, team_size=2, opponent=opponent)
    env.reset()
    kicker = np.full(n_games, -1)           # who kicked last, if nobody has touched it since
    spot = np.zeros((n_games, 2))           # where from
    spoiled = np.zeros(n_games, bool)       # the kick was a shot, or the ball hit a wall since
    assisted = np.zeros(n_games, bool)      # our side has completed a pass since the last opponent touch
    over, passes, lost = np.zeros(n_games, bool), np.zeros(n_games), np.zeros(n_games)
    goals = np.zeros(n_games, bool)
    assists = np.zeros(n_games, bool)
    while not over.all():
        _, _, terminated, truncated, info = env.step(team.act(env, [0, 1]))
        live = ~over
        # ball position before the kick that starts a pass; the toucher is this step's last_touch
        touched = info["touched"].any(1) & live
        who = info["last_touch"]
        travelled = np.linalg.norm(info["prev_ball_pos"] - spot, axis=1) >= MIN_TRAVEL
        moved_on = touched & (kicker >= 0) & (who != kicker)
        done_pass = moved_on & travelled & ~spoiled & (kicker < 2) & (who < 2)
        passes += done_pass
        lost += moved_on & (kicker < 2) & (who >= 2)
        assisted = np.where(done_pass, True, np.where(touched & (who >= 2), False, assisted))
        kicked = info["kicked"].any(1) & live
        kicker = np.where(kicked, info["kicked"].argmax(1), np.where(touched, -1, kicker))
        spot = np.where(kicked[:, None], info["prev_ball_pos"], spot)
        h = env.heading[np.arange(n_games), np.maximum(kicker, 0)]
        shot = is_shot(env, spot, np.stack([np.cos(h), np.sin(h)], 1))
        spoiled = np.where(kicked, shot, spoiled | info["wall_bounce"])
        scored = (info["scoring_team"] == 0) & live
        goals |= scored
        assists |= scored & assisted
        over |= terminated | truncated
        reset = terminated | truncated
        kicker[reset], assisted[reset] = -1, False
    return {"passes_per_game": float(passes.mean()), "completed": float(passes.sum() / max(passes.sum() + lost.sum(), 1)),
            "scored": float(goals.mean()), "goals_from_a_pass": float(assists.sum() / max(goals.sum(), 1))}


def _place(env, src: dict, rows: np.ndarray) -> None:
    for name, value in src.items():
        getattr(env, name)[:] = value[rows]
    env.t[:], env.last_touch[:], env._over[:] = 0, -1, False


def _random_spots(env, anchor: np.ndarray, rng) -> np.ndarray:
    """One spot per row, 1.5 to 5 units from `anchor`, inside the field and clear of the opponents."""
    n, out, todo = len(anchor), np.zeros_like(anchor), np.ones(len(anchor), bool)
    for _ in range(200):
        r, a = rng.uniform(1.5, 5.0, n), rng.uniform(-np.pi, np.pi, n)
        p = anchor + np.stack([r * np.cos(a), r * np.sin(a)], 1)
        ok = (np.abs(p) <= [env._px, env._py]).all(1) & (np.abs(p).sum(1) <= env._pc)
        ok &= np.linalg.norm(env.pos[:, 2:] - p[:, None], axis=-1).min(1) >= 0.8
        ok &= np.linalg.norm(env.ball_pos - p, axis=1) >= 0.8
        out[todo & ok] = p[todo & ok]
        todo &= ~ok
    return out


def aim_check(team, opponent, n_moments: int = 4000, seed: int = 61_000, max_wait: int = 10) -> dict:
    """Do kicks follow the teammate when we move them? See the module docstring."""
    rng = np.random.default_rng(seed)
    env = ScenarioEnv(500, seed, team_size=2, opponent=opponent)
    env.reset()
    saved, who, had = [], [], np.zeros((500, 2), bool)
    while sum(len(w) for w in who) < n_moments:  # moments when a player has just reached the ball
        d = env.ball_pos[:, None] - env.pos[:, :2]
        can = np.linalg.norm(d, axis=-1) <= env._reach
        g, p = np.nonzero(can & ~had)
        saved.append({k: getattr(env, k)[g].copy() for k in ("pos", "vel", "heading", "ball_pos", "ball_vel")})
        who.append(p)
        had = can
        *_, te, tr, _ = env.step(team.act(env, [0, 1]))
        had[te | tr] = False
    src = {k: np.concatenate([m[k] for m in saved])[:n_moments] for k in saved[0]}
    me = np.concatenate(who)[:n_moments]
    rows = np.arange(n_moments)
    test = ScenarioEnv(n_moments, seed + 1, team_size=2, opponent=opponent)
    test.reset()
    _place(test, src, rows)
    real, nobody = (_random_spots(test, test.pos[rows, me], rng) for _ in range(2))
    test.pos[rows, 1 - me], test.vel[rows, 1 - me] = real, 0.0
    kicked, at_mate, at_nobody = (np.zeros(n_moments, bool) for _ in range(3))
    over = np.zeros(n_moments, bool)
    for _ in range(max_wait):
        *_, te, tr, info = test.step(team.act(test, [0, 1]))
        now = info["kicked"][rows, me] & ~over & ~kicked & ~(te | tr)
        h = test.heading[rows, me]
        for spot, hit in ((test.pos[rows, 1 - me], at_mate), (nobody, at_nobody)):
            to = spot - info["prev_ball_pos"]
            hit |= now & (np.abs(_wrap(np.arctan2(to[:, 1], to[:, 0]) - h)) < AIM_CONE)
        kicked |= now
        over |= te | tr
    n = max(kicked.sum(), 1)
    a, b = at_mate.sum() / n, at_nobody.sum() / n
    return {"kicks": int(kicked.sum()), "at_mate": float(a), "at_nobody": float(b), "gap": float(a - b),
            "error": float(1.96 * np.sqrt((a * (1 - a) + b * (1 - b)) / n))}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--games", type=int, default=1000)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    teams = {p.parent.name: NetPlayer(load_actor(p)) for p in args.models}
    teams.update({"scripted pair": ScriptedPlayer(), "random pair": RandomPlayer(1), "always passes": Passer()})
    print(f"{'team':<15}{'passes/game':>12}{'completed':>10}{'scored':>8}{'from a pass':>12}"
          f"{'at teammate':>13}{'at nobody':>10}{'gap':>14}")
    for name, team in teams.items():
        r, aim = count_passes(team, ScriptedPlayer(), args.games), aim_check(team, ScriptedPlayer())
        print(f"{name:<15}{r['passes_per_game']:>12.3f}{r['completed']:>10.1%}{r['scored']:>8.0%}"
              f"{r['goals_from_a_pass']:>12.1%}{aim['at_mate']:>13.1%}{aim['at_nobody']:>10.1%}"
              f"{aim['gap']:>+8.1%} ±{aim['error']:.1%}", flush=True)


if __name__ == "__main__":
    main()
