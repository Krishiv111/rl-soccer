"""Failing tests for YOUR epsilon-greedy agent (rl/bandit.py).

    python -m pytest tests/test_bandit.py -x
    python -m pytest tests/test_bandit.py -x -m "not slow"     # skip the ~10 s testbed run

They are in order. Get section 1 green, then 2, and so on. Section 5 is the payoff:
it checks the agent actually learns, and it answers today's question, why explore?

Numbers in parentheses like (S&B 2.4) point at Sutton & Barto, chapter 2.
"""
import numpy as np
import pytest

from envs.testbed import GaussianBandit
from experiments.bandit_testbed import AgentConfig, run_episode, run_testbed
from rl.bandit import EpsilonGreedyAgent


def picks(agent, n):
    """How often select_action chose each arm in n calls (as counts)."""
    return np.bincount([agent.select_action() for _ in range(n)], minlength=len(agent.q))


# ---------------------------------------------------------------- 1. starting state


def test_starts_at_zero_with_no_counts():
    agent = EpsilonGreedyAgent(n_arms=5, epsilon=0.1, seed=0)
    assert isinstance(agent.q, np.ndarray) and agent.q.shape == (5,)
    assert np.issubdtype(agent.q.dtype, np.floating), f"q has dtype {agent.q.dtype}"
    np.testing.assert_array_equal(agent.q, np.zeros(5))
    np.testing.assert_array_equal(agent.counts, np.zeros(5))


def test_initial_value_sets_every_estimate():
    agent = EpsilonGreedyAgent(n_arms=3, epsilon=0.0, initial_value=5.0, seed=0)
    np.testing.assert_array_equal(agent.q, [5.0, 5.0, 5.0])


# ---------------------------------------------------------------- 2. update (S&B 2.4, 2.5)


def test_sample_average_of_a_few_rewards():
    agent = EpsilonGreedyAgent(n_arms=3, epsilon=0.1, seed=0)
    for r in [1.0, 2.0, 6.0]:
        agent.update(1, r)
    assert agent.q[1] == pytest.approx(3.0), "mean of 1, 2, 6 is 3"
    assert agent.counts[1] == 3
    # arms that were never updated stay where they started
    assert agent.q[0] == 0.0 and agent.q[2] == 0.0
    assert agent.counts[0] == 0 and agent.counts[2] == 0


def test_sample_average_forgets_the_initial_value_after_one_reward():
    """With sample averages, Q1 is a guess that the first real reward replaces (S&B 2.6)."""
    agent = EpsilonGreedyAgent(n_arms=2, epsilon=0.1, initial_value=5.0, seed=0)
    agent.update(0, 1.0)
    assert agent.q[0] == pytest.approx(1.0), f"after one reward of 1.0, q[0] = {agent.q[0]}"


def test_sample_average_matches_the_mean_over_many_rewards():
    rewards = np.random.default_rng(1).normal(3.0, 2.0, size=1000)
    agent = EpsilonGreedyAgent(n_arms=1, epsilon=0.0, seed=0)
    for r in rewards:
        agent.update(0, float(r))
    assert agent.q[0] == pytest.approx(rewards.mean(), abs=1e-9)
    assert agent.counts[0] == 1000


def test_constant_step_size():
    agent = EpsilonGreedyAgent(n_arms=2, epsilon=0.1, step_size=0.5, seed=0)
    agent.update(0, 4.0)
    assert agent.q[0] == pytest.approx(2.0), f"alpha=0.5, q 0 -> reward 4: got {agent.q[0]}"
    agent.update(0, 0.0)
    assert agent.q[0] == pytest.approx(1.0), f"alpha=0.5, q 2 -> reward 0: got {agent.q[0]}"
    assert agent.counts[0] == 2


def test_constant_step_size_follows_a_change_the_sample_average_misses():
    """An arm pays 0 for 200 pulls, then 10. A constant step size tracks the change;
    the sample average is still anchored to the old rewards. Remember this one in
    week 2: in self-play your opponent keeps changing, so old evidence goes stale."""
    averager = EpsilonGreedyAgent(n_arms=1, epsilon=0.0, seed=0)
    tracker = EpsilonGreedyAgent(n_arms=1, epsilon=0.0, step_size=0.1, seed=0)
    for r in [0.0] * 200 + [10.0] * 50:
        averager.update(0, r)
        tracker.update(0, r)
    assert averager.q[0] == pytest.approx(2.0)  # 500 / 250
    assert tracker.q[0] > 9.9, f"alpha=0.1 estimate after 50 pulls at 10: {tracker.q[0]:.3f}"


# ---------------------------------------------------------------- 3. select_action (S&B 2.2)


def test_greedy_picks_the_highest_estimate():
    agent = EpsilonGreedyAgent(n_arms=4, epsilon=0.0, seed=0)
    agent.q[:] = [0.1, 0.7, -0.3, 0.2]
    counts = picks(agent, 200)
    assert counts[1] == 200, f"picks per arm {counts}, expected all 200 on arm 1"


def test_actions_are_valid_and_selection_changes_nothing():
    agent = EpsilonGreedyAgent(n_arms=4, epsilon=0.5, seed=0)
    agent.q[:] = [0.1, 0.7, -0.3, 0.2]
    q_before, counts_before = agent.q.copy(), agent.counts.copy()
    for _ in range(500):
        a = agent.select_action()
        assert isinstance(a, (int, np.integer)), f"got {type(a).__name__}"
        assert 0 <= a < 4
    np.testing.assert_array_equal(agent.q, q_before)
    np.testing.assert_array_equal(agent.counts, counts_before)


def test_greedy_breaks_ties_at_random():
    """All estimates equal, as they are at step 1. Which arm should a greedy agent pick?"""
    agent = EpsilonGreedyAgent(n_arms=4, epsilon=0.0, seed=0)
    counts = picks(agent, 2000)
    assert (counts > 400).all(), f"picks per arm {counts}, expected about 500 each"


def test_ties_are_only_among_the_best_arms():
    agent = EpsilonGreedyAgent(n_arms=4, epsilon=0.0, seed=0)
    agent.q[:] = [1.0, 0.0, 1.0, 0.0]
    counts = picks(agent, 2000)
    assert counts[1] == 0 and counts[3] == 0, f"picks per arm {counts}"
    assert counts[0] > 900 and counts[2] > 900, f"picks per arm {counts}, expected about 1000 on arms 0 and 2"


def test_epsilon_one_is_uniform():
    agent = EpsilonGreedyAgent(n_arms=5, epsilon=1.0, seed=0)
    agent.q[:] = [0.0, 0.0, 10.0, 0.0, 0.0]
    freq = picks(agent, 10_000) / 10_000
    np.testing.assert_allclose(freq, 0.2, atol=0.02, err_msg=f"pick frequencies {freq}")


def test_how_often_the_greedy_arm_is_picked():
    """S&B Exercise 2.1. Work out the expected frequencies on paper before you read the
    numbers below. With k=4 and epsilon=0.4, how often should arm 2 be picked?"""
    k, eps, n = 4, 0.4, 20_000
    agent = EpsilonGreedyAgent(n_arms=k, epsilon=eps, seed=0)
    agent.q[:] = [0.0, 0.0, 1.0, 0.0]
    freq = picks(agent, n) / n
    assert freq[2] == pytest.approx(0.7, abs=0.015), f"pick frequencies {freq}"
    np.testing.assert_allclose(freq[[0, 1, 3]], 0.1, atol=0.015, err_msg=f"pick frequencies {freq}")


# ---------------------------------------------------------------- 4. randomness and seeds


def test_same_seed_same_choices():
    def actions(seed):
        env = GaussianBandit(10, seed=123)
        agent = EpsilonGreedyAgent(n_arms=10, epsilon=0.1, seed=seed)
        return run_episode(agent, env, 500)[1].tolist()

    assert actions(7) == actions(7), "same seed, same bandit, different choices"
    assert actions(7) != actions(8), "different seeds made identical choices for 500 steps"


def test_agents_do_not_share_randomness():
    """Later you'll run many agents side by side. Each must own its randomness."""
    a1 = EpsilonGreedyAgent(n_arms=4, epsilon=0.5, seed=7)
    a2 = EpsilonGreedyAgent(n_arms=4, epsilon=0.5, seed=7)
    s1, s2 = [], []
    for _ in range(300):  # interleaved calls
        s1.append(a1.select_action())
        s2.append(a2.select_action())
    assert s1 == s2, "two agents with seed 7 chose differently when called in turns"


# ---------------------------------------------------------------- 5. why explore at all?


def test_greedy_can_lock_onto_the_worse_arm_forever():
    """Two arms that always pay 1 and 2. Run greedy and 10%-explore agents 20 times each."""
    stuck = 0
    for seed in range(20):
        env = GaussianBandit(means=[1.0, 2.0], reward_std=0.0, seed=seed)
        greedy = EpsilonGreedyAgent(n_arms=2, epsilon=0.0, seed=seed)
        _, actions = run_episode(greedy, env, 100)
        stuck += int((actions == 0).all())

        explorer = EpsilonGreedyAgent(n_arms=2, epsilon=0.1, seed=seed)
        _, actions = run_episode(explorer, env, 500)
        assert np.argmax(explorer.q) == 1, f"seed {seed}: explorer ended with q = {explorer.q}"
        assert (actions[-100:] == 1).mean() > 0.85, f"seed {seed}: explorer still on arm 0 at the end"

    assert stuck > 0, "greedy never got stuck on arm 0 in 20 runs; is it really greedy?"


@pytest.mark.slow
def test_testbed_explore_a_little_beats_never_and_always():
    """S&B figure 2.2, smaller: 200 problems x 600 steps (~10 s). Compares the last 100
    steps of never exploring, exploring 10% of the time, and always exploring."""
    results = {}
    for eps, n_runs in ((0.0, 200), (0.1, 200), (1.0, 50)):
        reward, optimal = run_testbed(AgentConfig(eps), n_runs=n_runs, n_steps=600, seed=0)
        results[eps] = (reward[-100:].mean(), optimal[-100:].mean())
    table = "  ".join(f"eps={e:g}: reward {r:.2f}, optimal {100 * o:.0f}%" for e, (r, o) in results.items())

    greedy, some, always = results[0.0], results[0.1], results[1.0]
    assert some[1] > greedy[1] + 0.2, table
    assert some[0] > greedy[0] + 0.1, table
    assert some[0] > always[0] + 0.5, table
    assert always[1] == pytest.approx(0.1, abs=0.03), table  # random over 10 arms


def test_optimistic_start_makes_greedy_try_every_arm():
    """Q1 = 5 is far above any real reward here (S&B 2.6). What does greedy do first?"""
    env = GaussianBandit(means=np.linspace(-1.0, 1.0, 10), seed=3)  # rewards stay far below 5
    agent = EpsilonGreedyAgent(n_arms=10, epsilon=0.0, initial_value=5.0, step_size=0.1, seed=0)
    _, actions = run_episode(agent, env, 10)
    assert sorted(actions.tolist()) == list(range(10)), f"first 10 actions: {actions.tolist()}"
