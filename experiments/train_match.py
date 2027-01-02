"""Train a 1v1 or 2v2 agent: first against the scripted player, then by self-play.

    uv run python -m experiments.train_match --name s0 --seed 0
    uv run python -m experiments.train_match --team-size 2 --reward team --name team_s0

Games start in a mix of zones (envs/scenarios.py). The reward is only +1 / -1 per goal:
--reward team gives both teammates the +1, --reward individual only the last to touch it.
Teammates share one network, each acting from its own view.
Phase 1 plays the scripted player. Phase 2 (self-play) splits the games between the
scripted player, a recent copy of the agent, and one older copy from the pool.
Saves to results/1v1/<name>/ or results/2v2/<name>/.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import replace

import numpy as np
import torch

from envs.opponents import MixedOpponent, NetPlayer, RandomPlayer, StandStill, grow_input
from envs.passes import PassReward
from envs.scenarios import REWARDS, TRAIN_MIX, ScenarioEnv
from envs.scripted import ScriptedPlayer
from envs.soccer import N_ACTIONS
from experiments.common import ROOT, git_state
from experiments.report_card import load_actor, play
from rl.networks import Actor, Critic
from rl.ppo import ppo_update
from rl.rollout import collect


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--team-size", type=int, choices=[1, 2], default=1)
    parser.add_argument("--reward", choices=sorted(REWARDS), default="team")
    parser.add_argument("--solo-goal", type=float, default=1.0, help="2v2: a goal without a pass is worth this (1 after one)")
    parser.add_argument("--pass-bonus", type=float, default=0.0, help="2v2: paid for a team's first pass of each game")
    parser.add_argument("--first-opponent", choices=["scripted", "random", "still"], default="scripted",
                        help="who phase 1 plays")
    parser.add_argument("--n-opponents", type=int, choices=[2, 3], default=2, help="2v2: defenders to play against")
    parser.add_argument("--max-touches", type=int, help="kicks and bumps a player gets before someone else must play the ball")
    parser.add_argument("--defenders", nargs="*", default=[],
                        help="trained model.pt files to play against, mixed with 10%% scripted and 10%% random play")
    parser.add_argument("--aim-drill", action="store_true",
                        help="2v2: control one player; the teammate and opponents stand still, games last 40 steps")
    parser.add_argument("--pass-starts", type=float, default=0.0, help="share of 2v2 games that start with a pass on")
    parser.add_argument("--script-rounds", type=int, default=600)
    parser.add_argument("--selfplay-rounds", type=int, default=600)
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--resume", help="a model.pt to carry on from")
    parser.add_argument("--random-share", type=float, default=0.0,
                        help="share of self-play games against a random player")
    parser.add_argument("--aim-mix", type=int, default=0,
                        help="2v2: also play this many aim-drill games every round, so aiming isn't forgotten")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    out = ROOT / "results" / f"{args.team_size}v{args.team_size}" / args.name
    out.mkdir(parents=True, exist_ok=True)

    bot = ScriptedPlayer()
    reward_fn = REWARDS[args.reward]
    if args.solo_goal != 1.0 or args.pass_bonus:
        if args.team_size != 2 or args.reward != "team":
            parser.error("--solo-goal and --pass-bonus need --team-size 2 --reward team")
        reward_fn = PassReward(args.solo_goal, args.pass_bonus)
    if args.team_size == 1:
        args.n_opponents = 1
    if (args.defenders or args.n_opponents == 3) and (args.selfplay_rounds or args.aim_mix):
        parser.error("--defenders and --n-opponents 3 need --selfplay-rounds 0 and no --aim-mix")
    first = {"scripted": bot, "random": RandomPlayer(args.seed), "still": StandStill()}[args.first_opponent]
    if args.defenders:
        nets = [NetPlayer(load_actor(p)) for p in args.defenders]
        share = [0.1, 0.1] + [0.8 / len(nets)] * len(nets)
        first = MixedOpponent([bot, RandomPlayer(args.seed), *nets], rng.choice(len(share), args.envs, p=share))
    mix = {z: w * (1 - args.pass_starts) for z, w in TRAIN_MIX.items()} | {"pass_on": args.pass_starts}
    env = ScenarioEnv(args.envs, args.seed, team_size=args.team_size, n_opponents=args.n_opponents, max_touches=args.max_touches, opponent=first, reward_fn=reward_fn, mix=mix,
                      controlled=[0] if args.aim_drill else None)
    drill = None
    if args.aim_mix:
        drill = ScenarioEnv(args.aim_mix, args.seed + 1000, team_size=2, controlled=[0], opponent=StandStill(),
                            reward_fn=PassReward(solo=0.0, bonus=1.0), mix={"pass_on": 1.0})
        drill.cfg = replace(drill.cfg, max_steps=40)
        drill_obs = drill.reset()
    if args.aim_drill:
        env.cfg = replace(env.cfg, max_steps=40)
    actor, critic = Actor(env.obs_dim, N_ACTIONS, args.hidden), Critic(env.obs_dim, args.hidden)
    if args.resume:
        saved = torch.load(args.resume)
        for net, part in ((actor, "actor"), (critic, "critic")):
            weights = saved[part]
            if saved["obs_dim"] != env.obs_dim:
                weights = grow_input(weights, saved["obs_dim"], env.obs_dim)
            net.load_state_dict(weights)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=args.lr, eps=1e-5)

    def save(name: str) -> None:
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "obs_dim": env.obs_dim,
                    "hidden": args.hidden, "team_size": args.team_size}, out / name)

    obs, history, start = env.reset(), [], time.perf_counter()
    goals = conceded = games = 0
    pool: list = []
    total = args.script_rounds + args.selfplay_rounds
    for r in range(1, total + 1):
        selfplay = r > args.script_rounds
        if r == args.script_rounds + 1:  # the scripted-only agent is kept; self-play starts
            save("scripted_only.pt")
            latest = NetPlayer(copy.deepcopy(actor))
            pool = [copy.deepcopy(actor)]
            keep = 1.0 - args.random_share  # the rest: scripted, latest copy, older copy, random
            group = rng.choice(4, size=args.envs, p=[0.3 * keep, 0.45 * keep, 0.25 * keep, args.random_share])
            env.opponent = MixedOpponent([bot, latest, latest, RandomPlayer(args.seed)], group)
        if selfplay:
            since = r - args.script_rounds
            if since % 10 == 0:
                latest.actor.load_state_dict(actor.state_dict())
            if since % 40 == 0:
                pool.append(copy.deepcopy(actor))
            env.opponent.opponents[2] = NetPlayer(pool[rng.integers(len(pool))])

        for g in optimizer.param_groups:  # smaller steps toward the end
            g["lr"] = args.lr * (1 - 0.8 * r / total)
        batch, obs, stats = collect(env, obs, actor, critic, args.steps, gamma=args.gamma)
        if drill is not None:
            extra, drill_obs, _ = collect(drill, drill_obs, actor, critic, args.steps, gamma=args.gamma)
            batch = {k: torch.cat([batch[k], extra[k]]) for k in batch}
        losses = ppo_update(actor, critic, optimizer, **batch, minibatch_size=2048, entropy_coef=args.entropy)
        goals, conceded, games = goals + stats["goals"], conceded + stats["conceded"], games + stats["games"]

        if r % 25 == 0 or r == total:
            us, them, _ = play(actor, bot, "kickoff", n_games=200, seed=90_000, team_size=args.team_size,
                               n_opponents=args.n_opponents, max_touches=args.max_touches)
            row = {"round": r, "phase": "self-play" if selfplay else "scripted",
                   "train_scored": goals / max(games, 1), "train_conceded": conceded / max(games, 1),
                   "kickoff_vs_scripted": [us, them], "seconds": round(time.perf_counter() - start), **losses}
            history.append(row)
            print(f"round {r:>5} {row['phase']:<9} training: {row['train_scored']:5.1%} for, "
                  f"{row['train_conceded']:5.1%} against | kickoff vs scripted: {us:5.1%} for, {them:5.1%} against "
                  f"| {row['seconds']}s", flush=True)
            goals = conceded = games = 0
            save("model.pt")
            record = {"settings": vars(args), "git": git_state(), "history": history}
            (out / "summary.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
