"""Watch a trained agent: test it on new games and save a replay GIF next to its model.

    uv run python -m experiments.watch_agent                      # newest empty_goal agent
    uv run python -m experiments.watch_agent --stage 1v1 --seed 7
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from envs.scripted import ScriptedPlayer
from envs.soccer import N_ACTIONS, make_env
from envs.soccer_render import record_episode, save_gif
from experiments.common import ROOT
from rl.networks import Actor


def goal_times(stage: str, make_policy, n_games: int, seed: int) -> np.ndarray:
    """Steps until we scored in each game; nan where we didn't."""
    env = make_env(stage, n_games, seed)
    policy = make_policy(env)
    obs, steps, over = env.reset(), np.full(n_games, np.nan), np.zeros(n_games, bool)
    while not over.all():
        obs, _, terminated, truncated, info = env.step(policy(obs))
        ended = (terminated | truncated) & ~over
        won = ended & (info["scoring_team"] == 0)
        steps[won] = info["episode_steps"][won]
        over |= ended
    return steps


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["empty_goal", "1v1"], default="empty_goal")
    parser.add_argument("--model", type=Path, help="a model.pt; default: the newest for this stage")
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=77_000)
    args = parser.parse_args(argv)

    path = args.model or max((ROOT / "results" / f"ppo_{args.stage}").glob("*/model.pt"))
    saved = torch.load(path)
    actor = Actor(saved["obs_dim"], N_ACTIONS, saved.get("hidden", 64))
    actor.load_state_dict(saved["actor"])
    torch.manual_seed(args.seed)

    @torch.no_grad()
    def agent(obs):
        return actor(torch.from_numpy(obs.copy())).sample().numpy()

    bot = ScriptedPlayer()
    players = {"your agent": lambda env: agent, "scripted player": lambda env: lambda obs: bot.act(env, env.controlled)}
    for name, make_policy in players.items():
        steps = goal_times(args.stage, make_policy, args.games, args.seed)
        print(f"{name:<16} scored in {np.mean(~np.isnan(steps)):.1%} of {args.games} new games, "
              f"typically after {np.nanmedian(steps):.0f} steps")

    gif = path.parent / f"replay_{args.seed}.gif"
    save_gif(record_episode(make_env(args.stage, 1, args.seed), agent), gif)
    print(f"replay: {gif}")


if __name__ == "__main__":
    main()
