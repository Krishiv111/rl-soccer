"""Tests for 2v2: rewards, starts, grading two teammates, and pass counting."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from envs.scenarios import ZONES, ScenarioEnv, individual_reward, team_reward
from envs.scripted import ScriptedPlayer
from envs.soccer import N_ACTIONS
from experiments.passing import count_passes
from rl.networks import Actor, Critic
from rl.rollout import collect

ENV = SimpleNamespace(team=np.array([0, 0, 1, 1]), n_players=4)


def info(team, toucher):
    return {"scoring_team": np.array([team]), "last_touch": np.array([toucher])}


def test_team_reward_is_shared_and_individual_goes_to_the_scorer():
    assert team_reward(ENV, info(0, 1)).tolist() == [[1, 1, -1, -1]]
    assert individual_reward(ENV, info(0, 1)).tolist() == [[0, 1, -1, -1]]
    assert individual_reward(ENV, info(0, 3)).tolist() == [[0, 0, -1, -1]], "own goal: nobody gets +1"
    assert individual_reward(ENV, info(-1, 1)).tolist() == [[0, 0, 0, 0]]


@pytest.mark.parametrize("zone", ZONES)
def test_2v2_starts_have_no_overlaps(zone):
    env = ScenarioEnv(200, seed=0, mix={zone: 1.0}, team_size=2, opponent=ScriptedPlayer())
    obs = env.reset()
    assert obs.shape == (200, 2, 30)
    gaps = np.linalg.norm(env.pos[:, :, None] - env.pos[:, None], axis=-1)[:, *np.triu_indices(4, 1)]
    assert gaps.min() >= 0.7


def test_both_teammates_are_collected_with_their_own_rewards():
    torch.manual_seed(0)
    env = ScenarioEnv(6, seed=0, mix={"their_box": 1.0}, team_size=2, opponent=ScriptedPlayer(),
                      reward_fn=lambda env, info: np.tile([1.0, 2.0, 0.0, 0.0], (env.n_envs, 1)))
    actor, critic = Actor(env.obs_dim, N_ACTIONS), Critic(env.obs_dim)
    batch, obs, _ = collect(env, env.reset(), actor, critic, n_steps=5, gamma=0.0, lam=0.0)
    assert batch["states"].shape == (5 * 6 * 2, 30) and obs.shape == (6, 2, 30)
    np.testing.assert_allclose(batch["returns"].reshape(5, 6, 2)[..., 0], 1.0, atol=1e-5)
    np.testing.assert_allclose(batch["returns"].reshape(5, 6, 2)[..., 1], 2.0, atol=1e-5)


def test_pass_counting_on_real_games():
    r = count_passes(ScriptedPlayer(), ScriptedPlayer(), n_games=100)
    assert 0 <= r["completed"] <= 1 and r["passes_per_game"] >= 0 and 0 < r["scored"] < 1


def test_aim_check_tells_a_real_passer_from_players_who_ignore_their_teammate():
    from envs.opponents import RandomPlayer
    from experiments.passing import Passer, aim_check

    passer = aim_check(Passer(), ScriptedPlayer(), n_moments=1000)
    assert passer["gap"] > 0.5, passer
    for ignores_mate in (ScriptedPlayer(), RandomPlayer(0)):
        r = aim_check(ignores_mate, ScriptedPlayer(), n_moments=1000)
        assert abs(r["gap"]) < r["error"] + 0.03, r


def test_is_shot():
    from experiments.passing import is_shot

    env = ScenarioEnv(3, seed=0, team_size=2, opponent=ScriptedPlayer())
    ball = np.zeros((3, 2))
    straight, backwards, wide = [1.0, 0.0], [-1.0, 0.0], [1.0, 1.0]
    assert is_shot(env, ball, np.array([straight, backwards, wide])).tolist() == [True, False, False]
