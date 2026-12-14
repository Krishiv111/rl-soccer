# Did they really learn to pass?

Self-play soccer: learn RL by building it, then test hard whether the teamwork is real.
Plan and rules: `../rl-soccer-plan.md` and `../rl-soccer-handoff.md`.

## Who writes what

| Yours (no AI code) | AI's |
|---|---|
| `rl/` (bandit, REINFORCE, baseline, GAE, PPO), `reward.py`, `selfplay.py`, `evals/metrics.py` | environments and sim, experiments, plots, logging, tests |

AI files carry a note saying so at the top. Your files start as stubs that raise `NotImplementedError`.

## Run

```bash
python -m pytest                    # everything
python -m pytest -m "not slow"      # skip the slow behavior tests
python -m experiments.bandit_testbed
```

Results go to `results/` (git-ignored) with the seed and commit recorded.

## Layout

```
rl/bandit.py                  YOURS: epsilon-greedy agent (Mon)
envs/testbed.py               10-armed testbed (S&B 2.3)
experiments/bandit_testbed.py runs agents on the testbed, saves plot + summary
tests/                        test_bandit.py fails until rl/bandit.py is done
LOG.md                        predictions before each run, results after
```
