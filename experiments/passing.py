"""Count passes in 2v2, for a trained team and for teams that can't be passing on purpose.

    uv run python -m experiments.passing results/2v2/team_s0/model.pt

A pass here: a player kicks the ball, it travels at least 1 unit, and the next player to
touch it is their teammate. An assisted goal: the goal comes after such a pass, with no
opponent touch in between. This is a first, simple definition; lucky deflections count too,
which is why the scripted and random teams are shown for comparison.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from envs.opponents import NetPlayer, RandomPlayer
from envs.scenarios import ScenarioEnv
from envs.scripted import ScriptedPlayer
from experiments.report_card import load_actor

MIN_TRAVEL = 1.0


def count_passes(team, opponent, n_games: int = 1000, seed: int = 60_000, zone: str = "kickoff") -> dict:
    """Play one game per seed with `team` (anything with act) as team 0; per-game numbers."""
    env = ScenarioEnv(n_games, seed, mix={zone: 1.0}, team_size=2, opponent=opponent)
    env.reset()
    kicker = np.full(n_games, -1)           # who kicked last, if nobody has touched it since
    spot = np.zeros((n_games, 2))           # where from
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
        done_pass = moved_on & travelled & (kicker < 2) & (who < 2)
        passes += done_pass
        lost += moved_on & (kicker < 2) & (who >= 2)
        assisted = np.where(done_pass, True, np.where(touched & (who >= 2), False, assisted))
        kicked = info["kicked"].any(1) & live
        kicker = np.where(kicked, info["kicked"].argmax(1), np.where(touched, -1, kicker))
        spot = np.where(kicked[:, None], info["prev_ball_pos"], spot)
        scored = (info["scoring_team"] == 0) & live
        goals |= scored
        assists |= scored & assisted
        over |= terminated | truncated
        reset = terminated | truncated
        kicker[reset], assisted[reset] = -1, False
    return {"passes_per_game": float(passes.mean()), "completed": float(passes.sum() / max(passes.sum() + lost.sum(), 1)),
            "scored": float(goals.mean()), "goals_from_a_pass": float(assists.sum() / max(goals.sum(), 1))}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--games", type=int, default=1000)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    teams = {p.parent.name: NetPlayer(load_actor(p)) for p in args.models}
    teams.update({"scripted pair": ScriptedPlayer(), "random pair": RandomPlayer(1)})
    print(f"{'team':<18}{'passes/game':>12}{'completed':>11}{'scored':>8}{'goals from a pass':>19}")
    for name, team in teams.items():
        r = count_passes(team, ScriptedPlayer(), args.games)
        print(f"{name:<18}{r['passes_per_game']:>12.2f}{r['completed']:>11.0%}{r['scored']:>8.0%}{r['goals_from_a_pass']:>19.0%}")


if __name__ == "__main__":
    main()
