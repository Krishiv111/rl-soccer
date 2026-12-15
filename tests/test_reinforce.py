"""Tests for REINFORCE (rl/reinforce.py).

    uv run pytest tests/test_reinforce.py -x
    uv run pytest tests/test_reinforce.py -x -m "not slow"     # skip the learning run

Sections build on each other: softmax, returns, the policy, the log-probability
gradient, the update, and finally learning on the short corridor.
"""
import math

import numpy as np
import pytest

from envs.corridor import LEFT, OPTIMAL_P_RIGHT, RIGHT, ShortCorridor, corridor_value
from experiments.short_corridor import prefs_for, run_episode, train_runs
from rl.reinforce import REINFORCEAgent, discounted_returns, softmax

# ---------------------------------------------------------------- 1. softmax (S&B eq. 13.2)


def test_softmax_known_values():
    np.testing.assert_allclose(softmax(np.array([0.0, 0.0])), [0.5, 0.5])
    np.testing.assert_allclose(softmax(np.array([0.0, math.log(3.0)])), [0.25, 0.75])
    p = softmax(np.array([1.0, 2.0, 3.0]))
    assert p.sum() == pytest.approx(1.0) and (p > 0).all() and p[2] > p[1] > p[0]


def test_softmax_ignores_a_shared_shift():
    prefs = np.array([0.3, -1.2, 2.0])
    np.testing.assert_allclose(softmax(prefs), softmax(prefs + 50.0))


def test_softmax_survives_huge_preferences():
    with np.errstate(over="raise", invalid="raise"):
        p = softmax(np.array([1000.0, 1001.0]))
    np.testing.assert_allclose(p, [1 / (1 + math.e), math.e / (1 + math.e)])


# ---------------------------------------------------------------- 2. returns (S&B 3.3)


def test_returns_without_discounting():
    np.testing.assert_allclose(discounted_returns([1.0, 1.0, 1.0], 1.0), [3.0, 2.0, 1.0])
    np.testing.assert_allclose(discounted_returns([-1.0] * 4, 1.0), [-4.0, -3.0, -2.0, -1.0])


def test_returns_with_discounting():
    np.testing.assert_allclose(discounted_returns([1.0, 1.0, 1.0], 0.5), [1.75, 1.5, 1.0])
    np.testing.assert_allclose(discounted_returns([0.0, 0.0, 8.0], 0.5), [2.0, 4.0, 8.0])
    assert len(discounted_returns([], 0.9)) == 0


# ---------------------------------------------------------------- 3. the policy


def test_starts_uniform_or_from_init_prefs():
    agent = REINFORCEAgent(n_obs=3, n_actions=2, step_size=0.1, seed=0)
    assert agent.theta.shape == (3, 2) and np.issubdtype(agent.theta.dtype, np.floating)
    np.testing.assert_allclose(agent.probs(2), [0.5, 0.5])
    agent = REINFORCEAgent(n_obs=2, n_actions=2, step_size=0.1, init_prefs=prefs_for(0.05), seed=0)
    np.testing.assert_allclose(agent.probs(0), [0.95, 0.05])
    np.testing.assert_allclose(agent.probs(1), [0.95, 0.05])


def test_select_action_samples_from_the_policy():
    agent = REINFORCEAgent(n_obs=1, n_actions=2, step_size=0.1, init_prefs=[0.0, math.log(3.0)], seed=0)
    freq = np.bincount([agent.select_action(0) for _ in range(20_000)], minlength=2) / 20_000
    np.testing.assert_allclose(freq, [0.25, 0.75], atol=0.015, err_msg=f"action frequencies {freq}")


def test_seeds_give_the_same_choices_and_agents_do_not_share_randomness():
    a1 = REINFORCEAgent(1, 2, 0.1, seed=7)
    a2 = REINFORCEAgent(1, 2, 0.1, seed=7)
    s1, s2 = [], []
    for _ in range(300):  # interleaved calls
        s1.append(a1.select_action(0))
        s2.append(a2.select_action(0))
    assert s1 == s2, "two agents with seed 7 chose differently when called in turns"
    a3 = REINFORCEAgent(1, 2, 0.1, seed=8)
    assert [a3.select_action(0) for _ in range(300)] != s1


# ---------------------------------------------------------------- 4. grad ln pi (S&B 13.3, eq. 13.9)


def numerical_grad_log_prob(agent, obs, action, h=1e-6):
    """Finite differences: nudge each preference a little and watch ln pi move."""
    grad = np.zeros_like(agent.theta)
    for idx in np.ndindex(agent.theta.shape):
        old = agent.theta[idx]
        agent.theta[idx] = old + h
        up = math.log(agent.probs(obs)[action])
        agent.theta[idx] = old - h
        down = math.log(agent.probs(obs)[action])
        agent.theta[idx] = old
        grad[idx] = (up - down) / (2 * h)
    return grad


def test_grad_log_prob_matches_finite_differences():
    agent = REINFORCEAgent(n_obs=3, n_actions=4, step_size=0.1, seed=0)
    agent.theta[:] = np.random.default_rng(1).normal(size=(3, 4))
    for obs, action in [(0, 0), (1, 2), (2, 3)]:
        got = agent.grad_log_prob(obs, action)
        assert got.shape == agent.theta.shape
        np.testing.assert_allclose(got, numerical_grad_log_prob(agent, obs, action), atol=1e-6,
                                   err_msg=f"obs {obs}, action {action}")


def test_grad_log_prob_only_touches_the_row_for_this_observation():
    agent = REINFORCEAgent(n_obs=3, n_actions=2, step_size=0.1, seed=0)
    agent.theta[:] = [[0.2, -0.1], [1.0, 0.0], [-0.5, 0.5]]
    grad = agent.grad_log_prob(1, 0)
    assert np.all(grad[[0, 2]] == 0.0), f"gradient {grad}"


def test_expected_grad_log_prob_is_zero():
    """Average grad ln pi(a) over the actions, weighted by how often each is picked.
    Keep this result in mind for Wednesday's baseline."""
    agent = REINFORCEAgent(n_obs=1, n_actions=3, step_size=0.1, seed=0)
    agent.theta[0] = [0.4, -1.0, 1.3]
    p = agent.probs(0)
    expected = sum(p[a] * agent.grad_log_prob(0, a) for a in range(3))
    np.testing.assert_allclose(expected, 0.0, atol=1e-12)


# ---------------------------------------------------------------- 5. the update (S&B 13.3, boxed)


def test_one_step_update_exact():
    agent = REINFORCEAgent(n_obs=1, n_actions=2, step_size=0.5, seed=0)
    agent.update([(0, RIGHT, 2.0)])
    np.testing.assert_allclose(agent.theta, [[-0.5, 0.5]], err_msg=f"theta after update {agent.theta}")


def test_good_return_makes_the_action_more_likely_and_bad_less():
    up = REINFORCEAgent(1, 2, 0.1, seed=0)
    up.update([(0, RIGHT, 1.0)])
    down = REINFORCEAgent(1, 2, 0.1, seed=0)
    down.update([(0, RIGHT, -1.0)])
    assert up.probs(0)[RIGHT] > 0.5 > down.probs(0)[RIGHT]


def test_multi_step_update_exact():
    """Three steps, reward -1 each: G = [-3, -2, -1]. Every term uses the policy that
    played the episode, not one already changed partway through the update."""
    agent = REINFORCEAgent(n_obs=1, n_actions=2, step_size=0.1, seed=0)
    agent.update([(0, RIGHT, -1.0), (0, LEFT, -1.0), (0, RIGHT, -1.0)])
    np.testing.assert_allclose(agent.theta, [[0.1, -0.1]], atol=1e-12,
                               err_msg=f"theta after update {agent.theta}")


def test_update_uses_the_return_from_each_step_onward():
    """Reward only at the very end. Every step gets credit for it, since it comes after all of them."""
    agent = REINFORCEAgent(n_obs=2, n_actions=2, step_size=1.0, seed=0)
    agent.update([(0, LEFT, 0.0), (1, RIGHT, 4.0)])
    np.testing.assert_allclose(agent.theta, [[2.0, -2.0], [-2.0, 2.0]], err_msg=f"theta {agent.theta}")


# ---------------------------------------------------------------- 6. learning on the short corridor


@pytest.mark.slow
def test_learns_to_be_random_on_the_short_corridor():
    """Start almost always going LEFT (P(right) = 0.05, average return about -82).
    The best policy is random. Does REINFORCE find it? 20 runs of 1000 episodes (~6 s);
    judged on the median run, because REINFORCE is noisy and one run can blow up."""
    returns, p_right = train_runs(2 ** -12, n_episodes=1000, n_runs=20, init_p_right=0.05, seed=0, max_steps=200)
    first = np.median(returns[:, :20].mean(axis=1))
    late = np.median(returns[:, -100:].mean(axis=1))
    final_p = np.median(p_right[:, -1])
    msg = (f"median run: first-20 return {first:.1f}, last-100 return {late:.2f}, "
           f"final P(right) {final_p:.3f} (best {OPTIMAL_P_RIGHT:.3f}, worth {corridor_value(OPTIMAL_P_RIGHT):.2f})")
    assert first < -40, msg
    assert 0.45 < final_p < 0.70, msg
    assert late > -13.5, msg


def test_run_episode_records_every_step():
    agent = REINFORCEAgent(1, 2, 0.1, init_prefs=prefs_for(0.5), seed=3)
    episode, terminated = run_episode(agent, ShortCorridor(max_steps=10_000))
    assert terminated and len(episode) >= 3
    assert all(obs == 0 and reward == -1.0 for obs, _, reward in episode)
