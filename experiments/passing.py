"""Count passes in 2v2, for a trained team and for teams that can't be passing on purpose.

    uv run python -m experiments.passing results/2v2/team_s0/model.pt

What counts as a pass is defined in envs/passes.py. An assisted goal comes after a pass with
no opponent touch in between.

A pass by that rule can still be lucky. So `aim_check` asks whether kicks follow the
teammate: it freezes real moments where a player can kick, moves the teammate to a random
spot, and plays on until the kick. "at teammate" is the share of kicks within 20 degrees of
where the teammate really is, "at nobody" the same for a second random spot where nobody
stands. Aiming on purpose makes the first clearly bigger than the second. It looks at every
kick, so a team that mostly dribbles can hide real passes in it; `replay_check` rewinds only
the moments that became passes, and is the sharper test.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from envs.passes import PassTracker
from envs.opponents import NetPlayer, RandomPlayer, StandStill
from envs.scenarios import ScenarioEnv
from envs.scripted import ScriptedPlayer
from envs.soccer import FORWARD, MEDIUM, N_KICKS, N_TURNS, NO_KICK, STAY, TURN_LEFT, TURN_NONE, TURN_RIGHT, _wrap, sparse_goal_reward
from experiments.report_card import load_actor

AIM_CONE = np.deg2rad(20)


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


def count_passes(team, opponent, n_games: int = 1000, seed: int = 60_000, zone: str = "kickoff", n_opponents: int = 2, max_touches: int | None = None) -> dict:
    """Play one game per seed with `team` (anything with act) as team 0; per-game numbers."""
    tracker = PassTracker(n_games)

    def follow(env, info):  # the reward hook runs before finished games restart
        tracker.update(env, info)
        info.update(passed=tracker.passed, lost=tracker.lost, buildup=tracker.buildup)
        return sparse_goal_reward(env, info)

    env = ScenarioEnv(n_games, seed, mix={zone: 1.0}, team_size=2, n_opponents=n_opponents, max_touches=max_touches, opponent=opponent, reward_fn=follow)
    env.reset()
    over = np.zeros(n_games, bool)
    passes = lost = goals = assists = 0
    while not over.all():
        _, _, terminated, truncated, info = env.step(team.act(env, [0, 1]))
        live = ~over
        passes += int((live & (info["passed"] == 0)).sum())
        lost += int((live & (info["lost"] == 0)).sum())
        scored = live & (info["scoring_team"] == 0)
        goals += int(scored.sum())
        assists += int((scored & (info["buildup"] == 0)).sum())
        over |= terminated | truncated
    return {"passes_per_game": passes / n_games, "completed": passes / max(passes + lost, 1),
            "scored": goals / n_games, "goals_from_a_pass": assists / max(goals, 1)}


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


def aim_check(team, opponent, n_moments: int = 4000, seed: int = 61_000, max_wait: int = 10,
              n_opponents: int = 2, max_touches: int | None = None) -> dict:
    """Do kicks follow the teammate when we move them? See the module docstring."""
    rng = np.random.default_rng(seed)
    env = ScenarioEnv(500, seed, team_size=2, n_opponents=n_opponents, max_touches=max_touches, opponent=opponent)
    env.reset()
    saved, who, had = [], [], np.zeros((500, 2), bool)
    while sum(len(w) for w in who) < n_moments:  # moments when a player has just reached the ball
        d = env.ball_pos[:, None] - env.pos[:, :2]
        can = np.linalg.norm(d, axis=-1) <= env._reach
        g, p = np.nonzero(can & ~had)
        saved.append({k: getattr(env, k)[g].copy() for k in STATE})
        who.append(p)
        had = can
        *_, te, tr, _ = env.step(team.act(env, [0, 1]))
        had[te | tr] = False
    src = {k: np.concatenate([m[k] for m in saved])[:n_moments] for k in saved[0]}
    me = np.concatenate(who)[:n_moments]
    rows = np.arange(n_moments)
    test = ScenarioEnv(n_moments, seed + 1, team_size=2, n_opponents=n_opponents, max_touches=max_touches, opponent=opponent)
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


STATE = ("pos", "vel", "heading", "ball_pos", "ball_vel", "used", "launch", "kick_team")


def replay_check(team, opponent, n_passes: int = 300, copies: int = 10, rewind: int = 5, window: int = 10,
                 zone: str = "pass_on", seed: int = 62_000, max_steps: int = 6000,
                 n_opponents: int = 2, max_touches: int | None = None) -> dict:
    """Rewind to `rewind` steps before real passes and play on, with the teammate left where it
    was ("stays") and moved to a random spot ("moved"). Each is the share of replays where the
    passer kicks within 20 degrees of the teammate's ORIGINAL spot. If the pass was meant for
    the teammate, moving them away makes that kick rarer, so stays - moved is above zero.
    `follow` is the other half: how much more often the passer kicks toward the NEW spot when
    the teammate is there than when it isn't. Without it, a gap could just mean the moved
    teammate got to the ball first and the passer never kicked.

    Unlike aim_check this only looks at moments that led to a pass, so a team that also
    dribbles with many small kicks can't hide its passes in them. The error is over passes.
    """
    rng = np.random.default_rng(seed)
    tracker = PassTracker(500)

    def follow(env, info):
        tracker.update(env, info)
        info["passed"] = tracker.passed
        return sparse_goal_reward(env, info)

    env = ScenarioEnv(500, seed, mix={zone: 1.0}, team_size=2, n_opponents=n_opponents, max_touches=max_touches, opponent=opponent, reward_fn=follow)
    env.reset()
    past, src, who, target = [], [], [], []
    pending = {"g": np.zeros(500, bool), "p": np.zeros(500, int), "mate": np.zeros((500, 2))}
    held = {k: getattr(env, k).copy() for k in STATE}
    for _ in range(max_steps):
        past.append({k: getattr(env, k).copy() for k in STATE} | {"t": env.t.copy()})
        past = past[-rewind:]
        *_, te, tr, info = env.step(team.act(env, [0, 1]))
        g = np.flatnonzero((info["passed"] == 0) & pending["g"])
        if len(g):
            src.append({k: held[k][g].copy() for k in STATE})
            who.append(pending["p"][g].copy())
            target.append(pending["mate"][g].copy())
        kicked = info["kicked"][:, :2].any(1) & ~(te | tr)
        fresh = np.flatnonzero(kicked)
        pending["g"][info["touched"].any(1) | te | tr] = False
        fresh = fresh[past[0]["t"][fresh] + len(past) - 1 == past[-1]["t"][fresh]]  # same game at the rewind
        for k in STATE:
            held[k][fresh] = past[0][k][fresh]
        p = info["kicked"][fresh, :2].argmax(1)
        pending["g"][fresh], pending["p"][fresh] = True, p
        pending["mate"][fresh] = info["prev_pos"][fresh, 1 - p]
        if sum(map(len, who)) >= n_passes:
            break
    n = min(sum(map(len, who)), n_passes)
    if n < 20:
        return {"passes": n, "stays": float("nan"), "moved": float("nan"), "gap": float("nan"), "error": float("nan"),
                "follow": float("nan"), "follow_error": float("nan")}
    src = {k: np.repeat(np.concatenate([m[k] for m in src])[:n], copies, 0) for k in STATE}
    me, spot = np.repeat(np.concatenate(who)[:n], copies), np.repeat(np.concatenate(target)[:n], copies, 0)
    rows, hits, hits_new = np.arange(n * copies), [], []
    new_spot = None
    for move in (True, False):
        test = ScenarioEnv(len(rows), seed + 1, team_size=2, n_opponents=n_opponents, max_touches=max_touches, opponent=opponent)
        test.reset()
        _place(test, src, rows)
        if move:
            new_spot = _random_spots(test, test.pos[rows, me], rng)
            test.pos[rows, 1 - me], test.vel[rows, 1 - me] = new_spot, 0.0
        hit, hit_new, over = (np.zeros(len(rows), bool) for _ in range(3))
        for _ in range(window):
            *_, te, tr, info = test.step(team.act(test, [0, 1]))
            over |= te | tr
            for place, h in ((spot, hit), (new_spot, hit_new)):
                to = place - info["prev_ball_pos"]
                off = np.abs(_wrap(np.arctan2(to[:, 1], to[:, 0]) - test.heading[rows, me]))
                h |= info["kicked"][rows, me] & ~over & (off < AIM_CONE)
        hits.insert(0, hit.reshape(n, copies).mean(1))
        hits_new.insert(0, hit_new.reshape(n, copies).mean(1))
    gap = hits[0] - hits[1]
    follow_gap = hits_new[1] - hits_new[0]
    return {"passes": n, "stays": float(hits[0].mean()), "moved": float(hits[1].mean()), "gap": float(gap.mean()),
            "error": float(1.96 * gap.std() / np.sqrt(n)), "follow": float(follow_gap.mean()),
            "follow_error": float(1.96 * follow_gap.std() / np.sqrt(n))}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--opponent", choices=["scripted", "still"], default="scripted")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    opponent = {"scripted": ScriptedPlayer(), "still": StandStill()}[args.opponent]
    teams = {p.parent.name: NetPlayer(load_actor(p)) for p in args.models}
    teams.update({"scripted pair": ScriptedPlayer(), "random pair": RandomPlayer(1), "always passes": Passer()})
    print(f"{'team':<15}{'passes/game':>12}{'completed':>10}{'scored':>8}{'from a pass':>12}{'aim gap':>16}"
          f"{'stays':>8}{'moved':>7}{'replay gap':>16}{'follows':>16}{'passes':>8}")
    for name, team in teams.items():
        r, aim, rp = count_passes(team, opponent, args.games), aim_check(team, opponent), replay_check(team, opponent)
        print(f"{name:<15}{r['passes_per_game']:>12.3f}{r['completed']:>10.1%}{r['scored']:>8.0%}"
              f"{r['goals_from_a_pass']:>12.1%}{aim['gap']:>+9.1%} ±{aim['error']:>5.1%}"
              f"{rp['stays']:>8.0%}{rp['moved']:>7.0%}{rp['gap']:>+9.1%} ±{rp['error']:>5.1%}{rp['follow']:>+9.1%} ±{rp['follow_error']:>5.1%}{rp['passes']:>8}", flush=True)


if __name__ == "__main__":
    main()
