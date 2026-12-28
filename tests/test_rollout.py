"""Tests for the networks, the update step and grading a batch of games."""
import numpy as np
import pytest
import torch

from envs.soccer import N_ACTIONS, make_env
from rl.gae import gae
from rl.networks import Actor, Critic
from rl.ppo import ppo_update
from rl.rollout import collect, grade_games


def test_credit_does_not_leak_into_the_next_game():
    """A goal at step 1 ends the first game. Steps 2-3 are a new game worth nothing."""
    rewards = np.array([[0.0], [1.0], [0.0], [0.0]])
    zero = np.zeros((4, 1))
    ends = np.array([[False], [True], [False], [False]])
    got = grade_games(rewards, zero, ends, zero, np.zeros(1), gamma=1.0, lam=1.0)
    np.testing.assert_allclose(got[:, 0], [1.0, 1.0, 0.0, 0.0])


def test_time_running_out_and_batch_end_use_the_coachs_guess():
    rewards, values = np.zeros((2, 1)), np.zeros((2, 1))
    ends = np.array([[True], [False]])
    end_values = np.array([[5.0], [0.0]])
    got = grade_games(rewards, values, ends, end_values, np.array([3.0]), gamma=1.0, lam=1.0)
    np.testing.assert_allclose(got[:, 0], [5.0, 3.0])


def test_one_game_is_the_same_as_gae():
    rng = np.random.default_rng(0)
    r, v = rng.normal(size=(6, 2)), rng.normal(size=(6, 2))
    ends = np.zeros((6, 2), dtype=bool)
    last = rng.normal(size=2)
    got = grade_games(r, v, ends, np.zeros((6, 2)), last, gamma=0.9, lam=0.8)
    for b in range(2):
        np.testing.assert_allclose(got[:, b], gae(r[:, b], v[:, b], 0.9, 0.8, last_value=last[b]))


def test_collect_and_update_run_on_the_sim():
    torch.manual_seed(0)
    env = make_env("empty_goal", 4, seed=0, max_steps=20)
    actor, critic = Actor(env.obs_dim, N_ACTIONS), Critic(env.obs_dim)
    batch, obs, stats = collect(env, env.reset(), actor, critic, n_steps=32)
    assert batch["states"].shape == (128, env.obs_dim) and obs.shape == (4, 1, env.obs_dim)
    assert stats["games"] >= 4
    assert torch.isfinite(batch["advantages"]).all() and torch.isfinite(batch["returns"]).all()
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=1e-3)
    losses = ppo_update(actor, critic, opt, **batch, minibatch_size=32)
    assert losses["entropy"] == pytest.approx(np.log(N_ACTIONS), abs=0.2)


def test_update_makes_good_moves_likelier():
    torch.manual_seed(0)
    actor, critic = Actor(5, 4), Critic(5)
    x = torch.randn(512, 5)
    a = torch.randint(0, 4, (512,))
    old = actor(x).log_prob(a).detach()
    adv = torch.where(a == 0, 1.0, -1.0)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=1e-2)
    ppo_update(actor, critic, opt, x, a, old, adv, torch.zeros(512), minibatch_size=128)
    assert (actor(x).log_prob(a) - old)[a == 0].mean() > 0


def test_start_boxes_go_from_close_to_the_real_kickoff():
    from envs.soccer import STAGES
    from experiments.train_ppo import EASY, start_boxes

    close, real = start_boxes("empty_goal", 0.0), start_boxes("empty_goal", 1.0)
    for name in EASY:
        np.testing.assert_allclose(close[name], EASY[name])
        if name in STAGES["empty_goal"]:
            np.testing.assert_allclose(real[name], STAGES["empty_goal"][name])
    assert close["ball_spawn_x"][0] > start_boxes("empty_goal", 0.5)["ball_spawn_x"][0] > real["ball_spawn_x"][0]
