"""Score a trained agent (1v1 or 2v2): every zone, against several opponents, 1,000 games each.

    uv run python -m experiments.report_card results/1v1/s0/model.pt --unseen results/1v1/s1/model.pt

"unseen" agents come from other training runs, so this agent never played them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from envs.opponents import Keeper, NetPlayer, RandomPlayer
from envs.scenarios import ZONES, ScenarioEnv
from envs.scripted import ScriptedPlayer
from envs.soccer import N_ACTIONS
from experiments.common import git_state
from rl.networks import Actor


def load_actor(path) -> Actor:
    saved = torch.load(path)
    actor = Actor(saved["obs_dim"], N_ACTIONS, saved["hidden"])
    actor.load_state_dict(saved["actor"])
    return actor.eval()


@torch.no_grad()
def play(actor, opponent, zone: str, n_games: int = 1000, seed: int = 50_000, team_size: int = 1,
         n_opponents: int | None = None, max_touches: int | None = None,
         shot_range: float | None = None) -> tuple:
    """One game per seed. Returns the shares (we score, they score, nobody)."""
    env = ScenarioEnv(n_games, seed, mix={zone: 1.0}, team_size=team_size, n_opponents=n_opponents, max_touches=max_touches,
                      shot_range=shot_range,
                      opponent=opponent)
    obs, result = env.reset(), np.full(n_games, 9)  # 9 = still playing
    while (result == 9).any():
        action = actor(torch.from_numpy(obs.copy())).sample().numpy()
        obs, _, terminated, truncated, info = env.step(action)
        done = (terminated | truncated) & (result == 9)
        result[done] = info["scoring_team"][done]
    return tuple(float((result == k).mean()) for k in (0, 1, -1))


def report(path, unseen=(), n_games: int = 1000, seed: int = 50_000) -> dict:
    torch.manual_seed(seed)
    actor = load_actor(path)
    team_size = torch.load(path).get("team_size", 1)
    opponents = {"scripted": ScriptedPlayer(), "keeper (unseen)": Keeper(), "random": RandomPlayer(seed)}
    for other in unseen:
        opponents[f"agent {Path(other).parent.name} (unseen)"] = NetPlayer(load_actor(other))
    card = {}
    for name, opponent in opponents.items():
        card[name] = {zone: play(actor, opponent, zone, n_games, seed, team_size) for zone in ZONES if zone != "pass_on"}
        print(f"\nvs {name}\n{'':<12}{'we score':>9}{'they score':>12}{'nobody':>8}")
        for zone, (us, them, nobody) in card[name].items():
            print(f"{zone:<12}{us:>9.1%}{them:>12.1%}{nobody:>8.1%}")
    return card


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--unseen", type=Path, nargs="*", default=[])
    parser.add_argument("--games", type=int, default=1000)
    args = parser.parse_args(argv)
    card = report(args.model, args.unseen, args.games)
    record = {"model": str(args.model), "games": args.games, "git": git_state(), "card": card}
    (args.model.parent / "report_card.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
