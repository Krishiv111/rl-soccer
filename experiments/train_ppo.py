"""Train PPO in the soccer sim.

    uv run python -m experiments.train_ppo --stage empty_goal
    uv run python -m experiments.train_ppo --stage 1v1 --rounds 500

Each round: play 64 games x 128 steps, grade with GAE, learn for 4 passes. Saves the two
networks and a summary.json (seed, git commit, settings, scores) under results/ppo_<stage>/.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import numpy as np
import torch

from envs.soccer import N_ACTIONS, STAGES, SoccerConfig, make_env
from experiments.common import git_state, new_results_dir
from rl.networks import Actor, Critic
from rl.ppo import ppo_update
from rl.rollout import collect


# Where kickoffs happen at level 0: player and ball close to the goal we attack.
EASY = dict(ball_spawn_x=(0.7, 0.8), ball_spawn_y=(-0.2, 0.2), player_spawn_x=(0.4, 0.6), player_spawn_y=(-0.2, 0.2))


def start_boxes(stage: str, level: float) -> dict:
    """Spawn boxes part way from EASY (level 0) to the stage's real kickoff (level 1)."""
    full = {name: STAGES[stage].get(name, getattr(SoccerConfig(), name)) for name in EASY}
    return {name: tuple((1 - level) * e + level * f for e, f in zip(EASY[name], full[name])) for name in EASY}


@torch.no_grad()
def evaluate(stage: str, actor, n_games: int = 200, seed: int = 10_000) -> dict:
    """One game per seed on kickoffs training never saw. Returns the share we scored and conceded."""
    env = make_env(stage, n_games, seed, auto_reset=True)
    obs = env.reset()
    result = np.full(n_games, 9)  # 9 = still playing
    while (result == 9).any():
        a = actor(torch.from_numpy(obs[:, 0].copy())).sample().numpy()
        obs, _, terminated, truncated, info = env.step(a)
        finished = (terminated | truncated) & (result == 9)
        result[finished] = info["scoring_team"][finished]  # 0 us, 1 them, -1 time ran out
    return {"scored": float((result == 0).mean()), "conceded": float((result == 1).mean())}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["empty_goal", "1v1"], default="empty_goal")
    parser.add_argument("--rounds", type=int, default=150)
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-close", action="store_true",
                        help="begin near the goal and move back as the scoring rate rises")
    parser.add_argument("--advance-at", type=float, default=0.7, help="scoring rate that moves the start back")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)  # tiny networks: more threads only add overhead
    env = make_env(args.stage, args.envs, args.seed)
    actor, critic = Actor(env.obs_dim, N_ACTIONS), Critic(env.obs_dim)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=args.lr, eps=1e-5)

    before = evaluate(args.stage, actor)
    print(f"before training: scored {before['scored']:.0%}, conceded {before['conceded']:.0%}")

    level = 0.0 if args.start_close else 1.0
    env.cfg = replace(env.cfg, **start_boxes(args.stage, level))
    obs, goals, games, history, start = env.reset(), 0, 0, [], time.perf_counter()
    for r in range(1, args.rounds + 1):
        batch, obs, stats = collect(env, obs, actor, critic, args.steps)
        losses = ppo_update(actor, critic, optimizer, **batch, entropy_coef=args.entropy)
        goals, games = goals + stats["goals"], games + stats["games"]
        if r % 10 == 0 or r == args.rounds:
            rate = goals / max(games, 1)
            history.append({"round": r, "level": level, "scored": rate, "games": games, **losses})
            print(f"round {r:>4}: level {level:.1f} | scored in {rate:6.1%} of {games} games | "
                  f"randomness {losses['entropy']:.2f}")
            goals = games = 0
            if level < 1.0 and rate >= args.advance_at:  # good enough here: start further back
                level = min(1.0, round(level + 0.1, 2))
                env.cfg = replace(env.cfg, **start_boxes(args.stage, level))

    after = evaluate(args.stage, actor)
    print(f"after training:  scored {after['scored']:.0%}, conceded {after['conceded']:.0%} "
          f"(200 new games, {time.perf_counter() - start:.0f}s of training)")

    out = new_results_dir(f"ppo_{args.stage}")
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "obs_dim": env.obs_dim}, out / "model.pt")
    record = {"settings": vars(args), "git": git_state(), "before": before, "after": after, "history": history}
    (out / "summary.json").write_text(json.dumps(record, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
