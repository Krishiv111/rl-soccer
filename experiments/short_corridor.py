"""Train REINFORCE on the short corridor (S&B figure 13.1).

Write your prediction in LOG.md BEFORE running. Then:

    uv run python -m experiments.short_corridor
    uv run python -m experiments.short_corridor --alphas 2^-12 2^-13 2^-14 --runs 100

Every agent starts out almost always going LEFT (P(right) = 0.05, like epsilon-greedy
"left" with epsilon = 0.1). Each step size faces the same seeds. Saves a plot and a
summary.json (seed, git commit, settings, numbers) under results/corridor/<time>/.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from envs.corridor import OPTIMAL_P_RIGHT, OPTIMAL_VALUE, RIGHT, ShortCorridor, corridor_value
from experiments.common import ROOT, git_state, new_results_dir
from rl.reinforce import REINFORCEAgent, REINFORCEBaselineAgent


def run_episode(agent, env):
    """Play one episode. Returns (episode, terminated): the list of (obs, action, reward)
    and whether it reached the goal (False if it was cut off at max_steps)."""
    obs = env.reset()
    episode = []
    while True:
        action = agent.select_action(obs)
        next_obs, reward, terminated, truncated = env.step(action)
        episode.append((obs, action, reward))
        obs = next_obs
        if terminated or truncated:
            return episode, terminated


def prefs_for(p_right: float):
    """Preferences [LEFT, RIGHT] whose softmax goes right with probability p_right."""
    return [math.log(1.0 - p_right), math.log(p_right)]


def train_runs(step_size: float, n_episodes: int, n_runs: int, init_p_right: float = 0.05,
               seed: int = 0, max_steps: int = 1000, baseline_step_size: float | None = None):
    """Train n_runs independent agents. Returns (returns, p_right), each shape
    (n_runs, n_episodes): the total reward of each episode, and P(right) after its update.
    With baseline_step_size, the agents are REINFORCE with a learned baseline (S&B 13.4)."""
    returns = np.zeros((n_runs, n_episodes))
    p_right = np.zeros((n_runs, n_episodes))
    for run, child in enumerate(np.random.SeedSequence(seed).spawn(n_runs)):
        agent_seed = int(child.generate_state(1)[0])
        if baseline_step_size is None:
            agent = REINFORCEAgent(1, 2, step_size, init_prefs=prefs_for(init_p_right), seed=agent_seed)
        else:
            agent = REINFORCEBaselineAgent(1, 2, step_size, baseline_step_size,
                                           init_prefs=prefs_for(init_p_right), seed=agent_seed)
        env = ShortCorridor(max_steps=max_steps)
        for i in range(n_episodes):
            episode, _ = run_episode(agent, env)
            agent.update(episode)
            returns[run, i] = sum(r for _, _, r in episode)
            p_right[run, i] = agent.probs(0)[RIGHT]
    return returns, p_right


def run_reinforce(step_size: float, n_episodes: int, n_runs: int, init_p_right: float = 0.05,
                  seed: int = 0, max_steps: int = 1000):
    """Like train_runs, averaged over runs: (avg_return, avg_p_right), each shape (n_episodes,)."""
    returns, p_right = train_runs(step_size, n_episodes, n_runs, init_p_right, seed, max_steps)
    return returns.mean(axis=0), p_right.mean(axis=0)


def near_deterministic(p_right_final, low: float = 0.1, high: float = 0.9) -> int:
    """How many runs ended with P(right) below `low` or above `high`. After a full run
    this means stuck: here any near-deterministic policy barely reaches the goal."""
    p = np.asarray(p_right_final)
    return int(((p < low) | (p > high)).sum())


def parse_alpha(text: str) -> float:
    """'2^-13' or '0.0001'."""
    if "^" in text:
        base, exp = text.split("^")
        return float(base) ** float(exp)
    return float(text)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alphas", nargs="+", default=["2^-12", "2^-13", "2^-14"])
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=100, help="independent runs to average (S&B: 100)")
    parser.add_argument("--init-p-right", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--last", type=int, default=100, help="summary averages over the last N episodes")
    args = parser.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = new_results_dir("corridor")
    fig, (ax_g, ax_p) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    episodes = np.arange(1, args.episodes + 1)
    summary = []
    for text in args.alphas:
        alpha = parse_alpha(text)
        start = time.perf_counter()
        returns, p_runs = train_runs(alpha, args.episodes, args.runs, args.init_p_right, args.seed)
        avg_return, avg_p = returns.mean(axis=0), p_runs.mean(axis=0)
        seconds = time.perf_counter() - start
        label = f"alpha={text}"
        ax_g.plot(episodes, avg_return, label=label, linewidth=1)
        ax_p.plot(episodes, avg_p, label=label, linewidth=1)
        final_p = float(avg_p[-1])
        row = {
            "alpha": alpha,
            "label": label,
            f"avg_return_last_{args.last}": round(float(avg_return[-args.last:].mean()), 3),
            "final_p_right": round(final_p, 4),
            "value_of_final_p_right": round(corridor_value(final_p), 3),
            "near_deterministic_runs": near_deterministic(p_runs[:, -1]),
            "seconds": round(seconds, 1),
        }
        summary.append(row)
        print(f"{label:<14} return {row[f'avg_return_last_{args.last}']:>8.2f}   "
              f"P(right) {final_p:.3f}   near-deterministic runs {row['near_deterministic_runs']}/{args.runs}   ({seconds:.1f}s)")

    ax_g.axhline(OPTIMAL_VALUE, color="gray", linestyle="--", linewidth=1, label=f"best possible ({OPTIMAL_VALUE:.2f})")
    ax_p.axhline(OPTIMAL_P_RIGHT, color="gray", linestyle="--", linewidth=1, label=f"best P(right) ({OPTIMAL_P_RIGHT:.3f})")
    ax_g.set_ylabel("total reward per episode")
    ax_g.set_ylim(max(-100.0, ax_g.get_ylim()[0]), -5)
    ax_p.set_ylabel("P(right)")
    ax_p.set_xlabel("episode")
    ax_g.legend()
    ax_p.legend()
    ax_g.set_title(f"REINFORCE on the short corridor, {args.runs} runs, seed {args.seed}")
    fig.tight_layout()
    fig.savefig(out_dir / "corridor.png", dpi=120)

    record = {"seed": args.seed, "runs": args.runs, "episodes": args.episodes,
              "init_p_right": args.init_p_right, "git": git_state(), "agents": summary}
    (out_dir / "summary.json").write_text(json.dumps(record, indent=2))
    print(f"saved {out_dir.relative_to(ROOT)}/corridor.png and summary.json")


if __name__ == "__main__":
    main()
