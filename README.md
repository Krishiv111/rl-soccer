# Did they really learn to pass?

Soccer agents that learn by self-play, and a hard test of whether their teamwork is real.

Agents are trained with PPO in a small, fast, top-down 2D soccer simulator, starting at
1v1 and moving to 2v2. A high win rate doesn't prove the agents pass to each other. A
lucky bounce can look like a pass, and a policy can beat its training partners while
losing to anything new. So half of this project is evaluation:

- teamwork metrics that chance can't fake, checked against hand-built replays
- exploiter agents trained to find a team's weaknesses
- held-out opponents that are never used to choose a model
- several seeds per comparison, confidence intervals, and failed runs reported

The RL is built from scratch, one piece at a time: bandits, REINFORCE, actor-critic,
GAE, PPO, then self-play.

## Status

- [x] Epsilon-greedy bandit on the 10-armed testbed
- [x] REINFORCE
- [x] Actor-critic (value baseline)
- [x] GAE
- [x] PPO, scoring on an empty goal (3 seeds, each 100% of 200 new games)
- [x] Soccer simulator: 2D physics in numpy, many games stepped at once, 60 discrete actions, scripted opponent
- [x] PPO beats a scripted player 1v1 (3 seeds: 93-97% of 1,000 kickoffs)
- [x] Self-play against the latest copy and past versions (not yet compared with latest-only)
- [x] 2v2: shared team reward vs individual reward (3 seeds each; both beat the scripted pair, neither learned to pass)
- [x] Aimed passing: a drill with a still teammate teaches it (3 seeds), but it doesn't carry over to games from kickoff
- [x] Outnumbered, 2 against 3 trained defenders, goals-only reward (3 seeds, plus 3 against 2 defenders): wins against three defenders from a training run they never met rose from 11-13% to 48-82%, by dribbling. No aimed passing, and the aiming from the drill was mostly forgotten
- [x] Touch limit: two kicks or bumps, then someone else must play the ball (3 seeds, plus 3 without the limit; goals-only reward). Still no aimed passing. Both groups win 90-93% against the scripted pair; with the limit, about 90% of kicks are hard ones and most goals come from winning the ball off an opponent and shooting
- [x] Can passing win? A team that plans ahead in the simulator, with passing allowed and forbidden (`experiments/passing_value.py`; 200 games per setting: two trained opponents, 2 or 3 defenders, and three rule sets). Forbidding passes costs it 10-35 points of win rate in all 12 settings; taking away as many plans at random costs it nothing clear. Under the normal rules, the best dribbling agents still win more than this passing team. With a touch limit and goals counting only from within 3 units, the passing team wins more than every trained agent in 2v2 (62% and 50%, against at most 43% and 20%), though those agents weren't trained with both rules
- [ ] Teamwork metrics, exploiters and held-out evaluation
- [ ] Replay viewer and write-up

## Quick start

Uses [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the dependencies.

```bash
uv sync                                         # create .venv
uv run pytest                                   # all tests
uv run pytest -m "not slow"                     # skip the slower behavior tests
uv run python -m experiments.bandit_testbed     # Sutton & Barto figure 2.2
uv run python -m experiments.short_corridor     # Sutton & Barto figure 13.1
uv run python -m experiments.sim_speed          # soccer sim steps per second
uv run python -m envs.soccer_render             # GIF and PNG replay of a scripted episode
uv run python -m experiments.replay_3d          # 3D replay page of five recorded games
```

Each experiment writes a plot and a `summary.json` with its settings, seed and git
commit to `results/` (not tracked by git).

## Layout

```
rl/            learning algorithms: epsilon-greedy bandit, REINFORCE
envs/          environments: k-armed Gaussian bandit, short corridor, soccer, scripted player
experiments/   one script per experiment
viewer/        3D replay page (three.js); experiments.replay_3d fills it with games
tests/         unit and behavior tests
LOG.md         predictions before each run, results after
```

## Reproducibility

Every environment and agent owns a random generator built from its seed, so a run
can be repeated exactly. When two settings are compared they face the same seeds.
