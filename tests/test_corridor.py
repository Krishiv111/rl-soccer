"""Tests for the short-corridor environment."""
import math

import numpy as np
import pytest

from envs.corridor import LEFT, OPTIMAL_P_RIGHT, OPTIMAL_VALUE, RIGHT, ShortCorridor, corridor_value


def walk(env, actions):
    env.reset()
    states, outs = [], []
    for a in actions:
        outs.append(env.step(a))
        states.append(env.state)
    return states, outs


def test_moves_and_the_swapped_square():
    env = ShortCorridor()
    states, _ = walk(env, [LEFT, RIGHT, RIGHT])
    assert states == [0, 1, 0]  # wall at the left; square 1 sends RIGHT back to 0
    states, outs = walk(env, [RIGHT, LEFT, RIGHT])
    assert states == [1, 2, 3]  # LEFT in square 1 moves right; RIGHT in square 2 reaches the goal
    assert outs[-1] == (0, -1.0, True, False)
    assert all(o[:3] == (0, -1.0, False) for o in outs[:-1])


def test_truncates_and_refuses_steps_after_the_end():
    env = ShortCorridor(max_steps=5)
    _, outs = walk(env, [LEFT] * 5)
    assert outs[-1] == (0, -1.0, False, True)
    with pytest.raises(RuntimeError):
        env.step(LEFT)
    env.reset()
    with pytest.raises(ValueError):
        env.step(2)


def test_always_right_never_finishes():
    env = ShortCorridor(max_steps=200)
    _, outs = walk(env, [RIGHT] * 200)
    assert not any(o[2] for o in outs) and outs[-1][3]


def test_exact_value_matches_simulation():
    rng = np.random.default_rng(0)
    env = ShortCorridor()
    returns = []
    for _ in range(4000):
        env.reset()
        total, done = 0.0, False
        while not done:
            _, r, term, trunc = env.step(RIGHT if rng.random() < 0.5 else LEFT)
            total += r
            done = term or trunc
        returns.append(total)
    assert np.mean(returns) == pytest.approx(corridor_value(0.5), abs=0.3)
    assert corridor_value(0.5) == pytest.approx(-12.0)


def test_best_policy_is_random():
    assert OPTIMAL_P_RIGHT == pytest.approx(0.5858, abs=1e-4)
    assert OPTIMAL_VALUE == pytest.approx(-11.657, abs=1e-3)
    grid = np.linspace(0.01, 0.99, 99)
    assert max(corridor_value(p) for p in grid) <= OPTIMAL_VALUE + 1e-9
    assert corridor_value(0.0) == -math.inf and corridor_value(1.0) == -math.inf
