"""Tests for REINFORCE with a baseline (REINFORCEBaselineAgent in rl/reinforce.py).

    uv run pytest tests/test_baseline.py -x
    uv run pytest tests/test_baseline.py -x -m "not slow"     # skip the learning run

The idea: grade each move against what usually happens. delta = G - v, where v is the
critic's guess of the usual G. Better than usual pushes the move up, worse pushes it down.
"""
import numpy as np
import pytest

from envs.corridor import LEFT, OPTIMAL_P_RIGHT, RIGHT, corridor_value
from experiments.short_corridor import train_runs
from rl.reinforce import REINFORCEAgent, REINFORCEBaselineAgent

# ---------------------------------------------------------------- 1. setting up the critic


def test_starts_with_a_critic_and_keeps_the_policy():
    agent = REINFORCEBaselineAgent(n_obs=3, n_actions=2, step_size=0.1, baseline_step_size=0.5, seed=0)
    assert isinstance(agent, REINFORCEAgent), "it should build on REINFORCEAgent, not start over"
    assert agent.v.shape == (3,) and np.issubdtype(agent.v.dtype, np.floating)
    np.testing.assert_allclose(agent.v, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(agent.probs(1), [0.5, 0.5])
    assert agent.theta.shape == (3, 2)
    agent = REINFORCEBaselineAgent(2, 2, 0.1, 0.5, init_value=-4.0, seed=0)
    np.testing.assert_allclose(agent.v, [-4.0, -4.0])


# ---------------------------------------------------------------- 2. the update, by hand


def test_one_step_update_exact():
    """G = -1 and v = 0, so delta = -1. theta: 0.5 x (-1) x [-0.5, +0.5] = [+0.25, -0.25].
    Critic: v = 0 + 0.5 x (-1 - 0) = -0.5."""
    agent = REINFORCEBaselineAgent(1, 2, step_size=0.5, baseline_step_size=0.5, seed=0)
    agent.update([(0, RIGHT, -1.0)])
    np.testing.assert_allclose(agent.theta, [[0.25, -0.25]], err_msg=f"theta {agent.theta}")
    np.testing.assert_allclose(agent.v, [-0.5], err_msg=f"v {agent.v}")


def test_better_than_usual_pushes_the_move_up():
    """The usual G is -5 and this game got -1: better than usual, so RIGHT goes UP.
    Plain REINFORCE sees a negative G and pushes the same move DOWN."""
    with_baseline = REINFORCEBaselineAgent(1, 2, 0.1, 0.1, init_value=-5.0, seed=0)
    with_baseline.update([(0, RIGHT, -1.0)])
    plain = REINFORCEAgent(1, 2, 0.1, seed=0)
    plain.update([(0, RIGHT, -1.0)])
    assert with_baseline.probs(0)[RIGHT] > 0.5 > plain.probs(0)[RIGHT], (
        f"P(right): with baseline {with_baseline.probs(0)[RIGHT]:.3f}, plain {plain.probs(0)[RIGHT]:.3f}")


def test_multi_step_update_exact():
    """Three steps, reward -1 each: G = [-3, -2, -1]. v starts at -1.5, so
    delta = [-1.5, -0.5, +0.5], all with the critic as it was before the update.
    theta: [+0.075, -0.075] + [-0.025, +0.025] + [-0.025, +0.025] = [+0.025, -0.025].
    Critic, one step at a time: -1.5 -> -2.25 -> -2.125 -> -1.5625."""
    agent = REINFORCEBaselineAgent(1, 2, step_size=0.1, baseline_step_size=0.5, init_value=-1.5, seed=0)
    agent.update([(0, RIGHT, -1.0), (0, LEFT, -1.0), (0, RIGHT, -1.0)])
    np.testing.assert_allclose(agent.theta, [[0.025, -0.025]], atol=1e-12, err_msg=f"theta {agent.theta}")
    np.testing.assert_allclose(agent.v, [-1.5625], atol=1e-12, err_msg=f"v {agent.v}")


def test_critic_only_learns_where_the_agent_was():
    """Both steps happen at obs 1, so v[0] must not move. G = [-2, -1]:
    v[1]: 0 -> 0 + 0.5 x (-2) = -1 -> -1 + 0.5 x (-1 - (-1)) = -1."""
    agent = REINFORCEBaselineAgent(n_obs=2, n_actions=2, step_size=0.1, baseline_step_size=0.5, seed=0)
    agent.update([(1, LEFT, -1.0), (1, RIGHT, -1.0)])
    np.testing.assert_allclose(agent.v, [0.0, -1.0], err_msg=f"v {agent.v}")


# ---------------------------------------------------------------- 3. why a baseline adds no bias


def test_average_update_does_not_depend_on_the_baseline():
    """One-step games: LEFT gets -2, RIGHT gets -1. Average the update over both actions,
    weighted by how often each is picked. A baseline changes each single update, but not
    the average, because the average push is zero (test_expected_grad_log_prob_is_zero)."""
    reward = {LEFT: -2.0, RIGHT: -1.0}

    def updates(baseline):
        changes, p = {}, None
        for a in (LEFT, RIGHT):
            agent = REINFORCEBaselineAgent(1, 2, step_size=0.1, baseline_step_size=0.0, init_value=baseline, seed=0)
            agent.theta[0] = [0.3, -0.2]
            p = agent.probs(0)
            before = agent.theta.copy()
            agent.update([(0, a, reward[a])])
            changes[a] = agent.theta - before
        return changes, p[LEFT] * changes[LEFT] + p[RIGHT] * changes[RIGHT]

    single_0, average_0 = updates(0.0)
    single_7, average_7 = updates(-7.0)
    assert not np.allclose(single_0[RIGHT], single_7[RIGHT]), "the baseline should change a single update"
    np.testing.assert_allclose(average_0, average_7, atol=1e-12,
                               err_msg="the baseline changed the average update, so it would add bias")


# ---------------------------------------------------------------- 4. learning on the short corridor


@pytest.mark.slow
def test_baseline_learns_faster_than_plain_reinforce():
    """S&B figure 13.2: with a baseline the step size can be much bigger without the runs
    blowing up. Same start as before (P(right) = 0.05), 20 runs of 300 episodes, median run."""
    returns_base, p_base = train_runs(2 ** -9, n_episodes=300, n_runs=20, init_p_right=0.05, seed=0,
                                      max_steps=200, baseline_step_size=2 ** -6)
    _, p_plain = train_runs(2 ** -12, n_episodes=300, n_runs=20, init_p_right=0.05, seed=0, max_steps=200)
    final_base, final_plain = np.median(p_base[:, -1]), np.median(p_plain[:, -1])
    late = np.median(returns_base[:, -50:].mean(axis=1))
    msg = (f"median final P(right): baseline {final_base:.3f}, plain {final_plain:.3f}; "
           f"baseline last-50 return {late:.2f} (best {OPTIMAL_P_RIGHT:.3f}, worth {corridor_value(OPTIMAL_P_RIGHT):.2f})")
    assert 0.45 < final_base < 0.72, msg
    assert final_base > final_plain + 0.05, msg
    assert late > -14.0, msg
