"""Tests for the testbed environment (AI-written). These should already pass."""
import numpy as np
import pytest

from envs.testbed import GaussianBandit


def test_means_drawn_from_standard_normal_and_reproducible():
    a = GaussianBandit(10, seed=5)
    b = GaussianBandit(10, seed=5)
    assert a.means.shape == (10,)
    np.testing.assert_array_equal(a.means, b.means)
    assert [a.pull(3) for _ in range(5)] == [b.pull(3) for _ in range(5)]


def test_rewards_center_on_the_arm_mean():
    env = GaussianBandit(means=[0.0, 2.0, -1.0], seed=0)
    rewards = np.array([env.pull(1) for _ in range(20_000)])
    assert rewards.mean() == pytest.approx(2.0, abs=0.05)
    assert rewards.std() == pytest.approx(1.0, abs=0.05)


def test_zero_noise_is_deterministic():
    env = GaussianBandit(means=[1.0, 2.0], reward_std=0.0, seed=0)
    assert {env.pull(0) for _ in range(10)} == {1.0}
    assert {env.pull(1) for _ in range(10)} == {2.0}


def test_optimal_arm_and_bad_input():
    env = GaussianBandit(means=[0.5, -0.2, 1.5, 0.1])
    assert env.optimal_arm == 2
    assert env.n_arms == 4
    with pytest.raises(IndexError):
        env.pull(4)
    with pytest.raises(ValueError):
        GaussianBandit(reward_std=-1.0)
