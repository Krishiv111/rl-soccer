"""Tests for zone starts and the opponents used in 1v1 training."""
import numpy as np
import pytest
import torch

from envs.opponents import Keeper, MixedOpponent, NetPlayer, RandomPlayer
from envs.scenarios import ZONES, ScenarioEnv
from envs.scripted import ScriptedPlayer
from envs.soccer import N_ACTIONS
from rl.networks import Actor


@pytest.mark.parametrize("zone,low,high", [("our_box", -4.8, -2.8), ("midfield", -1.5, 1.5), ("their_box", 2.8, 4.8)])
def test_each_zone_puts_the_ball_in_the_right_place(zone, low, high):
    env = ScenarioEnv(200, seed=0, mix={zone: 1.0}, opponent=ScriptedPlayer())
    env.reset()
    assert (env.ball_pos[:, 0] >= low).all() and (env.ball_pos[:, 0] <= high).all()
    assert (env.zone == ZONES.index(zone)).all()


@pytest.mark.parametrize("zone,attacker", [("our_box", 1), ("their_box", 0)])
def test_the_attacker_has_the_ball_in_about_half_the_box_starts(zone, attacker):
    env = ScenarioEnv(600, seed=1, mix={zone: 1.0}, opponent=ScriptedPlayer())
    env.reset()
    gap = np.linalg.norm(env.pos[:, attacker] - env.ball_pos, axis=1)
    assert 0.42 < np.isclose(gap, 0.6).mean() < 0.58


def test_same_seed_gives_the_same_starts_and_the_mix_is_followed():
    a, b = (ScenarioEnv(1000, seed=3, opponent=ScriptedPlayer()) for _ in range(2))
    a.reset(), b.reset()
    np.testing.assert_array_equal(a.pos, b.pos)
    np.testing.assert_allclose(np.bincount(a.zone, minlength=5) / 1000, [0.3, 0.3, 0.2, 0.2, 0.0], atol=0.05)


def test_mixed_opponent_sends_each_game_to_its_own_opponent():
    class Always:
        def __init__(self, a):
            self.a = a

        def act(self, env, players):
            return np.full((env.n_envs, len(players)), self.a)

    env = ScenarioEnv(4, seed=0, opponent=ScriptedPlayer())
    env.reset()
    got = MixedOpponent([Always(3), Always(7)], [0, 1, 1, 0]).act(env, [1])
    assert got[:, 0].tolist() == [3, 7, 7, 3]


@pytest.mark.parametrize("opponent", [Keeper(), RandomPlayer(), NetPlayer(Actor(20, N_ACTIONS))])
def test_opponents_play_full_games(opponent):
    torch.manual_seed(0)
    env = ScenarioEnv(8, seed=0, opponent=opponent)
    env.reset()
    for _ in range(60):
        obs, *_ = env.step(np.random.default_rng(0).integers(0, N_ACTIONS, 8))
    assert np.isfinite(obs).all()


def test_keeper_stops_more_shots_than_an_empty_net():
    """A scripted attacker scores less against the keeper than its near-certain empty-goal rate."""
    env = ScenarioEnv(200, seed=5, mix={"kickoff": 1.0}, controlled=(0,), opponent=Keeper())
    env.reset()
    bot, first = ScriptedPlayer(), np.full(200, 9)
    for _ in range(400):
        *_, term, trunc, info = env.step(bot.act(env, [0]))
        done = (term | trunc) & (first == 9)
        first[done] = info["scoring_team"][done]
    assert (first == 0).mean() < 0.9
