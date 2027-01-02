"""Can passing win in this game? The same planning team with passing allowed (yes), forbidden (no),
and with as many plans taken away at random (control).

    uv run python -m experiments.passing_value --rules none range both --opponents 2 3

See envs/planner.py for the team. "wins" counts goals: a game ends at the first one.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from envs.opponents import NetPlayer
from envs.passes import PassTracker
from envs.planner import Planner
from envs.scenarios import ScenarioEnv
from envs.scripted import ScriptedPlayer
from envs.soccer import sparse_goal_reward
from experiments.common import git_state
from experiments.report_card import load_actor

RULES = {"none": {}, "range": {"shot_range": 3.0}, "touches": {"max_touches": 2},
         "both": {"shot_range": 3.0, "max_touches": 2}}


def run(job: dict) -> dict:
    """One game per seed from kickoff; every arm with the same seed gets the same kickoffs."""
    torch.set_num_threads(1)
    torch.manual_seed(job["seed"])
    n = job["games"]
    foe = ScriptedPlayer() if job["foe"] == "scripted" else NetPlayer(load_actor(job["foe"]))
    team = Planner(job["passing"], job["plans"], job["horizon"], seed=job["seed"])
    tracker, seen = PassTracker(n), {}

    def watch(env, info):  # runs before finished games restart
        tracker.update(env, info)
        seen["relay"] = team.saw(env, info)
        return sparse_goal_reward(env, info)

    env = ScenarioEnv(n, 70_000 + job["seed"], mix={"kickoff": 1.0}, team_size=2, n_opponents=job["opponents"],
                      opponent=foe, reward_fn=watch, auto_reset=False, **RULES[job["rule"]])
    env.reset()
    result, passes, relays, assisted = np.full(n, 9), np.zeros(n), np.zeros(n), np.zeros(n, bool)
    while (result == 9).any():
        live = result == 9
        *_, te, tr, info = env.step(team.act(env, [0, 1]))
        passes += live & (tracker.passed == 0)
        relays += live & (seen["relay"] == 0)
        assisted |= live & (info["scoring_team"] == 0) & (tracker.buildup == 0)
        done = (te | tr) & live
        result[done] = info["scoring_team"][done]
        env._over[:] = False  # finished games idle on; they are no longer counted
    return {**job, "won": (result == 0).tolist(), "lost": (result == 1).tolist(),
            "passes": passes.tolist(), "relays": relays.tolist(), "assisted": assisted.tolist()}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rules", nargs="+", choices=list(RULES), default=list(RULES))
    parser.add_argument("--opponents", nargs="+", type=int, default=[2, 3])
    parser.add_argument("--foe", default="scripted", help='"scripted" or a model.pt')
    parser.add_argument("--games", type=int, default=100, help="per batch")
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--plans", type=int, default=48)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    arms = [(r, o, p) for r in args.rules for o in args.opponents for p in ("yes", "no", "control")]
    jobs = [dict(rule=r, opponents=o, passing=p, seed=s, games=args.games, plans=args.plans,
                 horizon=args.horizon, foe=args.foe) for s in range(args.batches) for r, o, p in arms]
    with ProcessPoolExecutor(args.workers) as pool:
        done = list(pool.map(run, jobs))
    rows = []
    print(f"vs {args.foe}\n{'rule':<9}{'foes':>5}{'passing':>9}{'wins':>8}{'losses':>8}{'passes':>8}{'relays':>8}{'from pass':>11}")
    for r, o, p in arms:
        mine = [d for d in done if (d["rule"], d["opponents"], d["passing"]) == (r, o, p)]
        get = lambda k: np.concatenate([d[k] for d in mine]).astype(float)
        won = get("won")
        row = dict(rule=r, opponents=o, passing=p, games=len(won), wins=won.mean(), losses=get("lost").mean(),
                   passes=get("passes").mean(), relays=get("relays").mean(), from_pass=get("assisted").sum() / max(won.sum(), 1))
        rows.append(row)
        line = (f"{r:<9}{o:>5}{p:>9}{row['wins']:>8.0%}{row['losses']:>8.0%}"
                f"{row['passes']:>8.2f}{row['relays']:>8.2f}{row['from_pass']:>11.0%}")
        if p == "yes":
            base = won
        else:
            gap = base - won  # same kickoffs, so compare game by game
            row["gain"], row["gain_error"] = gap.mean(), 1.96 * gap.std() / np.sqrt(len(gap))
            line += f"   \"yes\" wins {gap.mean():+.0%} ±{row['gain_error']:.0%} more"
        print(line, flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"git": git_state(), "args": {**vars(args), "out": str(args.out)}, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
