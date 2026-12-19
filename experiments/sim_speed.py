"""How fast is the soccer sim? Steps per second with random actions.

    uv run python -m experiments.sim_speed
    uv run python -m experiments.sim_speed --n-envs 1 64 256 1024 --seconds 3

For each stage and number of parallel games, times env.step with random actions for
the controlled players (team 1 is the scripted player in "1v1"; "1v1_selfplay" has
random actions for both players, so it shows the cost of the scripted player). Reports
step calls per second and game steps per second (calls x games). Saves summary.json,
with the machine and git commit, under results/sim_speed/<time>/.
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np

from envs.soccer import N_ACTIONS, make_env
from experiments.common import git_state, new_results_dir

STAGES = {  # name -> make_env arguments
    "1v1": dict(stage="1v1"),
    "empty_goal": dict(stage="empty_goal"),
    "1v1_selfplay": dict(stage="1v1", controlled=[0, 1]),
}


def time_steps(env, seconds: float, seed: int = 0) -> tuple[int, float]:
    """Step env with random actions for about `seconds`; returns (step calls, elapsed)."""
    rng = np.random.default_rng(seed)
    acts = rng.integers(0, N_ACTIONS, size=(256, env.n_envs, len(env.controlled)))
    env.reset()
    for a in acts[:20]:  # warm up
        env.step(a)
    calls, start = 0, time.perf_counter()
    while True:
        for a in acts:
            env.step(a)
        calls += len(acts)
        elapsed = time.perf_counter() - start
        if elapsed >= seconds:
            return calls, elapsed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-envs", type=int, nargs="+", default=[1, 64, 256])
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    ap.add_argument("--seconds", type=float, default=2.0, help="timing length per setting")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = []
    print(f"{'stage':<14}{'games':>7}{'step calls/s':>15}{'game steps/s':>15}")
    for stage in args.stages:
        for n in args.n_envs:
            env = make_env(n_envs=n, seed=args.seed, **STAGES[stage])
            calls, elapsed = time_steps(env, args.seconds, args.seed)
            row = {"stage": stage, "n_envs": n, "step_calls": calls, "seconds": round(elapsed, 3),
                   "step_calls_per_s": round(calls / elapsed, 1),
                   "game_steps_per_s": round(calls * n / elapsed, 1)}
            rows.append(row)
            print(f"{stage:<14}{n:>7}{row['step_calls_per_s']:>15,.0f}{row['game_steps_per_s']:>15,.0f}")

    out = new_results_dir("sim_speed")
    summary = {
        "git": git_state(),
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "machine": platform.machine(), "python": platform.python_version(),
                    "numpy": np.__version__},
        "settings": vars(args),
        "results": rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"saved {out / 'summary.json'}")


if __name__ == "__main__":
    main()
