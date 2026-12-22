"""Record a few soccer games and write the 3D replay page.

    uv run python -m experiments.replay_3d

Plays five games in the real sim (the scripted player alone on an empty goal, two 1v1s
of scripted vs scripted, random actions vs scripted, and a 2v2 of scripted players) and
writes results/replays_3d/<time>/index.html. Open it in a browser with internet access
(three.js loads from a CDN): pick a game, play or scrub it, drag to orbit.
"""
from __future__ import annotations

import numpy as np

from envs.scripted import ScriptedPlayer
from envs.soccer import N_ACTIONS, SoccerConfig, SoccerEnv, make_env
from envs.soccer_render import record_episode, save_3d
from experiments.common import new_results_dir


def demo_games() -> list:
    bot = ScriptedPlayer()
    rng = np.random.default_rng(0)

    def scripted(env):
        return lambda obs: bot.act(env, env.controlled)

    def random_actions(env):
        return lambda obs: rng.integers(0, N_ACTIONS, obs.shape[:2])

    two_v_two = SoccerConfig(n_team0=2, n_team1=2, max_steps=400)
    specs = [
        ("Empty goal", "The scripted player alone: get behind the ball, face the goal, shoot.",
         make_env("empty_goal", n_envs=1, seed=0), scripted),
        ("1v1, blue wins", "Scripted vs scripted. Same bot on both sides, seed 8.",
         make_env("1v1", n_envs=1, seed=8), scripted),
        ("1v1, long fight", "Scripted vs scripted, seed 2: a long scramble before red scores.",
         make_env("1v1", n_envs=1, seed=2), scripted),
        ("Untrained vs scripted", "Blue picks random actions, like a policy before training. Red is scripted.",
         make_env("1v1", n_envs=1, seed=0), random_actions),
        ("2v2 preview", "Four scripted players, seed 2. No passing yet: everyone chases the ball.",
         SoccerEnv(two_v_two, n_envs=1, seed=2, controlled=[0, 1], opponent=bot), scripted),
    ]
    return [{"name": name, "blurb": blurb, "episode": record_episode(env, policy(env))}
            for name, blurb, env, policy in specs]


def main() -> None:
    games = demo_games()
    for g in games:
        ep = g["episode"]
        result = f"team {ep['scoring_team']} scored" if ep["scoring_team"] >= 0 else "no goal"
        print(f"{g['name']:<24}{result} after {len(ep['frames']) - 1} steps")
    out = new_results_dir("replays_3d") / "index.html"
    save_3d(games, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
