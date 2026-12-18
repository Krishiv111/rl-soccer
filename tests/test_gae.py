"""Tests for generalized advantage estimation (rl/gae.py).

    uv run pytest tests/test_gae.py -x

Every number here can be worked out by hand. The two ends of the lambda dial come first:
lam = 1 is the baseline's G - V, lam = 0 is one real step plus the critic's guess.
"""
import numpy as np

from rl.gae import gae
from rl.reinforce import discounted_returns

REWARDS = [-1.0, -1.0, -1.0]
VALUES = [-2.0, -1.5, -1.0]  # the critic's guesses for the three spots

# ---------------------------------------------------------------- 1. the two ends of the dial


def test_lambda_one_is_the_baselines_check():
    """G = [-3, -2, -1], so G - V = [-3 + 2, -2 + 1.5, -1 + 1] = [-1, -0.5, 0]."""
    np.testing.assert_allclose(gae(REWARDS, VALUES, gamma=1.0, lam=1.0), [-1.0, -0.5, 0.0])


def test_lambda_zero_is_one_real_step_plus_a_guess():
    """delta_t = r_t + V(next spot) - V(this spot):
    -1 + (-1.5) - (-2) = -0.5,   -1 + (-1) - (-1.5) = -0.5,   -1 + 0 - (-1) = 0  (nothing after the end)."""
    np.testing.assert_allclose(gae(REWARDS, VALUES, gamma=1.0, lam=0.0), [-0.5, -0.5, 0.0])


# ---------------------------------------------------------------- 2. in between, by hand


def test_hand_worked_example():
    """gamma 0.9, lam 0.5, so each step looks back with gamma x lam = 0.45.
    delta: 1 + 0.9 x 1.0 - 0.5 = 1.4,   0 + 0.9 x 1.5 - 1.0 = 0.35,   2 + 0.9 x 0 - 1.5 = 0.5
    walk backwards: A2 = 0.5,   A1 = 0.35 + 0.45 x 0.5 = 0.575,   A0 = 1.4 + 0.45 x 0.575 = 1.65875"""
    got = gae([1.0, 0.0, 2.0], [0.5, 1.0, 1.5], gamma=0.9, lam=0.5)
    np.testing.assert_allclose(got, [1.65875, 0.575, 0.5], err_msg=f"advantages {got}")


def test_cut_off_game_uses_the_last_guess():
    """The game was stopped early, and the critic guesses -5 for the spot it stopped in.
    delta: -1 + 0 - 0 = -1,   -1 + (-5) - 0 = -6.   A1 = -6,   A0 = -1 + (-6) = -7."""
    got = gae([-1.0, -1.0], [0.0, 0.0], gamma=1.0, lam=1.0, last_value=-5.0)
    np.testing.assert_allclose(got, [-7.0, -6.0], err_msg=f"advantages {got}")


# ---------------------------------------------------------------- 3. links to what you already wrote


def test_no_critic_and_lambda_one_gives_plain_returns():
    """With every guess at 0 and lam = 1, the advantage is just G: discounted_returns."""
    rewards = np.random.default_rng(4).normal(size=6)
    np.testing.assert_allclose(gae(rewards, np.zeros(6), gamma=0.9, lam=1.0), discounted_returns(rewards, 0.9))


def test_lambda_one_is_always_g_minus_v():
    rng = np.random.default_rng(5)
    rewards, values = rng.normal(size=8), rng.normal(size=8)
    np.testing.assert_allclose(gae(rewards, values, gamma=0.95, lam=1.0),
                               discounted_returns(rewards, 0.95) - values)


def test_shape_and_empty_episode():
    got = gae([0.0, 1.0], [0.0, 0.0], gamma=0.99, lam=0.95)
    assert isinstance(got, np.ndarray) and got.shape == (2,) and np.issubdtype(got.dtype, np.floating)
    assert gae([], [], gamma=0.99, lam=0.95).shape == (0,)
