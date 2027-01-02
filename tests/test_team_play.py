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


@pytest.mark.parametrize("zone", ZONES)  # includes pass_on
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
    from envs.passes import is_shot

    env = ScenarioEnv(3, seed=0, team_size=2, opponent=ScriptedPlayer())
    ball = np.zeros((3, 2))
    straight, backwards, wide = [1.0, 0.0], [-1.0, 0.0], [1.0, 1.0]
    assert is_shot(env, ball, np.array([straight, backwards, wide])).tolist() == [True, False, False]


def drive(reward_fn, script):
    """Feed hand-written touches through a reward on one fake 2v2 game. Each step is
    (kicker or None, toucher or None, ball x before the step, scoring team). Headings face sideways."""
    env = SimpleNamespace(n_envs=1, n_players=4, team=ENV.team, team_sign=np.array([1.0, 1.0, -1.0, -1.0]),
                          t=np.array([0]), heading=np.full((1, 4), np.pi / 2), _hl=6.0, _ghw=1.25,
                          cfg=SimpleNamespace(shot_range=None))
    last, out = -1, []
    for kicker, toucher, x, scored in script:
        env.t = env.t + 1
        last = last if toucher is None else toucher
        info = {"touched": np.array([[toucher == p for p in range(4)]]), "kicked": np.array([[kicker == p for p in range(4)]]),
                "last_touch": np.array([last]), "prev_ball_pos": np.array([[x, 0.0]]),
                "wall_bounce": np.array([False]), "scoring_team": np.array([scored])}
        out.append(reward_fn(env, info)[0].tolist())
    return out


def test_pass_rewards_by_hand():
    from envs.passes import PassReward

    good = [(0, 0, 0.0, -1), (None, None, 1.0, -1), (1, 1, 2.0, -1), (None, None, 3.0, 0)]
    bump = [(0, 0, 0.0, -1), (1, 1, 0.5, -1), (None, None, 3.0, 0)]
    broken = [(0, 0, 0.0, -1), (1, 1, 2.0, -1), (None, 2, 3.0, -1), (None, None, 3.0, 0)]
    assert drive(PassReward(solo=0.25), good)[-1] == [1, 1, -1, -1]
    assert drive(PassReward(solo=0.25), bump)[-1] == [0.25, 0.25, -1, -1]
    assert drive(PassReward(solo=0.25), broken)[-1] == [0.25, 0.25, -1, -1], "an opponent touch ends the move"
    twice = [(0, 0, 0.0, -1), (1, 1, 2.0, -1), (0, 0, 4.0, -1)]
    assert [r[0] for r in drive(PassReward(bonus=0.3), twice)] == [0, 0.3, 0], "only the first pass pays"


def test_replay_check_tells_a_real_passer_from_players_who_ignore_their_teammate():
    from experiments.passing import Passer, replay_check

    passer = replay_check(Passer(), ScriptedPlayer(), n_passes=100)
    assert passer["gap"] > 0.4 and passer["follow"] > 0.15, passer
    ignores = replay_check(ScriptedPlayer(), ScriptedPlayer(), n_passes=100)
    assert ignores["passes"] < 20 or abs(ignores["gap"]) < ignores["error"] + 0.03, ignores


def test_a_grown_network_plays_the_same_and_works_against_three():
    from envs.opponents import NetPlayer, grow_input
    from envs.soccer import N_ACTIONS
    from rl.networks import Actor

    small = Actor(30, N_ACTIONS, 16)
    torch.nn.init.normal_(small.net[4].weight)
    env = ScenarioEnv(8, 0, mix={"kickoff": 0.5, "pass_on": 0.5}, team_size=2, n_opponents=3,
                      opponent=NetPlayer(small))
    obs = env.reset()
    assert obs.shape == (8, 2, 40)
    big = Actor(40, N_ACTIONS, 16)
    big.load_state_dict(grow_input(small.state_dict(), 30, 40))
    layout = env.obs_layout
    cols = np.r_[0:15, layout["mate0"], layout["opp0"], layout["opp1"]]
    assert torch.allclose(big(torch.from_numpy(obs)).logits, small(torch.from_numpy(obs[..., cols])).logits)
    obs[..., layout["opp2"]] += 1  # the new defender doesn't change anything yet
    assert torch.allclose(big(torch.from_numpy(obs)).logits, small(torch.from_numpy(obs[..., cols])).logits)
    for _ in range(30):
        env.step(NetPlayer(small).act(env, [0, 1]))
    two = ScenarioEnv(8, 0, team_size=2, opponent=NetPlayer(small))  # and the big one can play normal 2v2
    two.reset()
    torch.manual_seed(0)
    a = NetPlayer(big).act(two, [0, 1])
    torch.manual_seed(0)
    assert (a == NetPlayer(small).act(two, [0, 1])).all()


def test_planner_passing_ban_and_relay_tracker():
    from envs.planner import Planner, RelayTracker

    def relays(passing):
        team = Planner(passing, plans=16, horizon=20)
        seen = []
        env = ScenarioEnv(12, 3, mix={"pass_on": 1.0}, team_size=2, max_touches=2, shot_range=3.0,
                          opponent=ScriptedPlayer(), auto_reset=False,
                          reward_fn=lambda e, i: seen.append(team.saw(e, i)) or np.zeros((12, 4)))
        env.reset()
        before = env._rngs[0].bit_generator.state
        for _ in range(30):
            env.step(team.act(env, [0, 1]))
            env._over[:] = False
        assert env._rngs[0].bit_generator.state == before  # imagining doesn't touch the real game
        return int((np.array(seen) == 0).sum())

    assert relays("no") < relays("yes")

    tracker, team = RelayTracker(1), np.array([0, 0, 1, 1])
    def event(who, kick, ball):
        one = np.arange(4)[None] == who
        return tracker.update(team, {"last_touch": np.array([who]), "touched": one, "kicked": one & kick,
                                     "prev_ball_pos": np.array([[ball, 0.0]])})[0]
    assert event(0, True, 0.0) == -1 and event(1, False, 2.0) == 0    # kicked to the teammate
    assert event(0, True, 0.0) == -1 and event(1, False, 0.5) == -1   # too short: a bump
    assert event(0, True, 0.0) == -1 and event(2, False, 2.0) == -1 and event(1, True, 4.0) == -1  # stolen first
