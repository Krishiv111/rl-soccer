"""Tests for PPO (rl/ppo.py).

    uv run pytest tests/test_ppo.py -x

Section 1 is the paper's Figure 1, case by case. Every taken action had chance 0.4 when
the game was played; the policy being updated now gives it 0.6 (ratio 1.5), 0.4 (ratio 1),
or 0.2 (ratio 0.5). clip_eps is 0.2, so ratios get squeezed into [0.8, 1.2].
"""
import math

import pytest
import torch

from rl.ppo import clipped_policy_loss

OLD_P = 0.4


def logp(p):
    return torch.tensor([math.log(p)], dtype=torch.float64)


def loss_for(new_p, advantage, clip_eps=0.2):
    return clipped_policy_loss(logp(new_p), logp(OLD_P), torch.tensor([advantage], dtype=torch.float64), clip_eps)


# ---------------------------------------------------------------- 1. Figure 1, case by case


def test_unchanged_policy_is_just_minus_the_average_grade():
    """Ratio 1 everywhere, so nothing is clipped: loss = -(1 + (-2)) / 2 = 0.5."""
    same = torch.log(torch.tensor([0.4, 0.7], dtype=torch.float64))
    loss = clipped_policy_loss(same, same.clone(), torch.tensor([1.0, -2.0], dtype=torch.float64))
    assert loss.dim() == 0, "the loss should be a single number"
    assert loss.item() == pytest.approx(0.5)


def test_good_grade_stops_paying_past_1_plus_eps():
    """Good grade (+1), ratio 1.5: unclipped 1.5, clipped 1.2, the smaller is 1.2. Loss -1.2."""
    assert loss_for(0.6, +1.0).item() == pytest.approx(-1.2)


def test_good_grade_below_1_is_not_clipped():
    """Good grade, ratio 0.5: unclipped 0.5, clipped 0.8, the smaller is 0.5. Loss -0.5."""
    assert loss_for(0.2, +1.0).item() == pytest.approx(-0.5)


def test_bad_grade_stops_paying_below_1_minus_eps():
    """Bad grade (-1), ratio 0.5: unclipped -0.5, clipped -0.8, the smaller is -0.8. Loss 0.8."""
    assert loss_for(0.2, -1.0).item() == pytest.approx(0.8)


def test_bad_grade_above_1_is_not_clipped():
    """Bad grade, ratio 1.5: the action got MORE likely after a bad grade. Unclipped -1.5,
    clipped -1.2, the smaller is -1.5: the full penalty stays. Loss 1.5."""
    assert loss_for(0.6, -1.0).item() == pytest.approx(1.5)


def test_clip_eps_sets_the_cap():
    """With clip_eps 0.1 the cap is 1.1: good grade, ratio 1.5 gives loss -1.1."""
    assert loss_for(0.6, +1.0, clip_eps=0.1).item() == pytest.approx(-1.1)


def test_averages_over_steps():
    """The four cases above together: (-1.2 - 0.5 + 0.8 + 1.5) / 4 = 0.15."""
    new = torch.log(torch.tensor([0.6, 0.2, 0.2, 0.6], dtype=torch.float64))
    old = torch.log(torch.full((4,), OLD_P, dtype=torch.float64))
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
    assert clipped_policy_loss(new, old, adv).item() == pytest.approx(0.15)


# ---------------------------------------------------------------- 2. the push switches off


def push_on(new_p, advantage):
    """d loss / d new_logp: how hard the update pushes on this action's log-chance."""
    new = logp(new_p).requires_grad_(True)
    clipped_policy_loss(new, logp(OLD_P), torch.tensor([advantage], dtype=torch.float64)).backward()
    return new.grad.item()


def test_no_push_once_a_good_action_is_up_20_percent():
    assert push_on(0.6, +1.0) == pytest.approx(0.0), "clipped: the push should switch off"


def test_no_push_once_a_bad_action_is_down_20_percent():
    assert push_on(0.2, -1.0) == pytest.approx(0.0), "clipped: the push should switch off"


def test_full_push_inside_the_cap():
    """Ratio 1, good grade +1: loss = -ratio x 1, and d ratio / d new_logp = ratio = 1, so the
    gradient is -1. Going downhill on the loss raises the action's chance."""
    assert push_on(0.4, +1.0) == pytest.approx(-1.0)


def test_bad_action_that_got_likelier_keeps_its_push():
    """Ratio 1.5, bad grade -1: not clipped, so the gradient is -ratio x (-1) = +1.5.
    Going downhill lowers the action's chance, and harder than usual."""
    assert push_on(0.6, -1.0) == pytest.approx(1.5)
