"""Run your EpsilonGreedyAgent on the 10-armed testbed (S&B figures 2.2 and 2.3).

Write your prediction in LOG.md BEFORE running. Then:

    python -m experiments.bandit_testbed
    python -m experiments.bandit_testbed --agent eps=0.1,alpha=0.1 --agent eps=0,q1=5,alpha=0.1

Each --agent is one configuration: eps (epsilon), q1 (initial value), alpha (constant
step size; omit for sample averages). Every configuration faces the same bandit
problems and the same agent seeds, so differences come from the settings alone.

Saves a plot and a JSON summary (seed, git commit, settings, numbers) under
results/bandit/<time>/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from envs.testbed import GaussianBandit
from rl.bandit import EpsilonGreedyAgent

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AgentConfig:
    epsilon: float
    initial_value: float = 0.0
    step_size: Optional[float] = None

    @classmethod
    def parse(cls, text: str) -> "AgentConfig":
        """Parse 'eps=0.1,q1=5,alpha=0.1' (q1 and alpha optional)."""
        fields = dict(part.split("=", 1) for part in text.split(",") if part)
        unknown = set(fields) - {"eps", "q1", "alpha"}
        if "eps" not in fields or unknown:
            raise argparse.ArgumentTypeError(
                f"bad --agent {text!r}: need eps=..., optional q1=..., alpha=..."
            )
        alpha = fields.get("alpha")
        return cls(
            epsilon=float(fields["eps"]),
            initial_value=float(fields.get("q1", 0.0)),
            step_size=None if alpha is None else float(alpha),
        )

    @property
    def label(self) -> str:
        parts = [f"eps={self.epsilon:g}"]
        if self.initial_value != 0.0:
            parts.append(f"Q1={self.initial_value:g}")
        parts.append("sample avg" if self.step_size is None else f"alpha={self.step_size:g}")
        return ", ".join(parts)


def run_episode(agent, env: GaussianBandit, n_steps: int):
    """Let `agent` play `env` for n_steps. Returns (rewards, actions) arrays."""
    rewards = np.empty(n_steps)
    actions = np.empty(n_steps, dtype=int)
    for t in range(n_steps):
        a = agent.select_action()
        r = env.pull(a)
        agent.update(a, r)
        actions[t] = a
        rewards[t] = r
    return rewards, actions


def run_seeds(n_runs: int, seed: int):
    """(env_seed, agent_seed) for each run, all derived from one master seed."""
    pairs = []
    for child in np.random.SeedSequence(seed).spawn(n_runs):
        env_ss, agent_ss = child.spawn(2)
        pairs.append((int(env_ss.generate_state(1)[0]), int(agent_ss.generate_state(1)[0])))
    return pairs


def run_testbed(config: AgentConfig, n_runs: int, n_steps: int, n_arms: int = 10, seed: int = 0):
    """Average over n_runs independent bandit problems.

    Returns (avg_reward, frac_optimal), each shape (n_steps,): the mean reward at step t,
    and the fraction of runs that chose the truly best arm at step t.
    """
    reward_sum = np.zeros(n_steps)
    optimal_sum = np.zeros(n_steps)
    for env_seed, agent_seed in run_seeds(n_runs, seed):
        env = GaussianBandit(n_arms, seed=env_seed)
        agent = EpsilonGreedyAgent(
            n_arms,
            config.epsilon,
            initial_value=config.initial_value,
            step_size=config.step_size,
            seed=agent_seed,
        )
        rewards, actions = run_episode(agent, env, n_steps)
        reward_sum += rewards
        optimal_sum += actions == env.optimal_arm
    return reward_sum / n_runs, optimal_sum / n_runs


def git_state() -> dict:
    def git(*args):
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip() if out.returncode == 0 else None

    return {"commit": git("rev-parse", "HEAD") or "no commits yet", "dirty": bool(git("status", "--porcelain"))}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", type=AgentConfig.parse, action="append", dest="agents",
                        help="eps=...[,q1=...][,alpha=...]; repeat for each configuration")
    parser.add_argument("--runs", type=int, default=2000, help="bandit problems to average over (S&B: 2000)")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--arms", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--last", type=int, default=100, help="summary averages over the last N steps")
    args = parser.parse_args(argv)
    agents = args.agents or [AgentConfig(0.0), AgentConfig(0.01), AgentConfig(0.1)]

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = ROOT / "results" / "bandit" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax_r, ax_o) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    summary = []
    for config in agents:
        start = time.perf_counter()
        avg_reward, frac_optimal = run_testbed(config, args.runs, args.steps, args.arms, args.seed)
        seconds = time.perf_counter() - start
        steps = np.arange(1, args.steps + 1)
        ax_r.plot(steps, avg_reward, label=config.label, linewidth=1)
        ax_o.plot(steps, 100 * frac_optimal, label=config.label, linewidth=1)
        row = {
            **asdict(config),
            "label": config.label,
            f"avg_reward_last_{args.last}": round(float(avg_reward[-args.last:].mean()), 4),
            f"pct_optimal_last_{args.last}": round(float(100 * frac_optimal[-args.last:].mean()), 2),
            "seconds": round(seconds, 2),
        }
        summary.append(row)
        print(f"{config.label:<32} reward {row[f'avg_reward_last_{args.last}']:>7.3f}   "
              f"optimal {row[f'pct_optimal_last_{args.last}']:>6.2f}%   ({seconds:.1f}s)")

    ax_r.set_ylabel("average reward")
    ax_o.set_ylabel("% optimal action")
    ax_o.set_xlabel("step")
    ax_r.legend()
    ax_r.set_title(f"{args.arms}-armed testbed, {args.runs} runs, seed {args.seed}")
    fig.tight_layout()
    fig.savefig(out_dir / "testbed.png", dpi=120)

    record = {"seed": args.seed, "runs": args.runs, "steps": args.steps, "arms": args.arms,
              "git": git_state(), "agents": summary}
    (out_dir / "summary.json").write_text(json.dumps(record, indent=2))
    print(f"saved {out_dir.relative_to(ROOT)}/testbed.png and summary.json")


if __name__ == "__main__":
    main()
