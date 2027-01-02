"""Tests for the soccer simulator and the scripted player."""
import math

import numpy as np
import pytest

from envs.scripted import ScriptedPlayer
from envs.soccer import (BACK, FORWARD, HARD, MEDIUM, N_ACTIONS, NO_KICK, OBS_FIXED, SOFT, STAY,
                         TURN_LEFT, TURN_NONE, SoccerConfig, SoccerEnv, decode_action, encode_action,
                         game_seeds, make_env)

STAY_STILL = encode_action(STAY, TURN_NONE, NO_KICK)


def placed(stage="1v1", **kw):
    """A 1-game env, reset, with every player and the ball still. Tests then place them."""
    env = make_env(stage, n_envs=1, seed=0, **kw)
    env.reset()
    env.vel[:] = 0.0
    env.ball_vel[:] = 0.0
    return env


def put(env, player, x, y, heading=0.0):
    env.pos[0, player] = (x, y)
    env.heading[0, player] = heading


def run(env, actions, steps):
    """Step with a fixed action for every controlled player; returns the list of outputs."""
    a = np.full((env.n_envs, len(env.controlled)), actions)
    return [env.step(a) for _ in range(steps)]


class StandStill:
    def act(self, env, players):
        return np.full((env.n_envs, len(players)), STAY_STILL)


def rollout(env, steps, seed):
    """Random actions for `steps`; returns stacked obs, rewards, terminated, truncated."""
    rng = np.random.default_rng(seed)
    obs = [env.reset()]
    rew, term, trunc = [], [], []
    for _ in range(steps):
        o, r, te, tr, _ = env.step(rng.integers(0, N_ACTIONS, (env.n_envs, len(env.controlled))))
        obs.append(o), rew.append(r), term.append(te), trunc.append(tr)
    return np.array(obs), np.array(rew), np.array(term), np.array(trunc)


# ------------------------------------------------------------------------- actions
def test_encode_decode_round_trip_over_all_60_actions():
    seen = set()
    for a in range(N_ACTIONS):
        m, t, k = decode_action(a)
        assert encode_action(m, t, k) == a
        seen.add((m, t, k))
    assert len(seen) == N_ACTIONS == 60
    m, t, k = decode_action(np.arange(N_ACTIONS))  # vectorized too
    np.testing.assert_array_equal(encode_action(m, t, k), np.arange(N_ACTIONS))
    assert decode_action(encode_action(BACK, TURN_LEFT, HARD)) == (BACK, TURN_LEFT, HARD)


def test_bad_actions_are_refused():
    with pytest.raises(ValueError):
        decode_action(60)
    with pytest.raises(ValueError):
        encode_action(5, 0, 0)
    env = make_env("1v1", n_envs=2, seed=0)
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.array([[0], [60]]))
    with pytest.raises(ValueError):
        env.step(np.zeros((3, 1), dtype=int))


# ----------------------------------------------------------------------- physics
def test_moves_are_body_relative_and_turns_change_heading():
    env = placed("empty_goal")
    put(env, 0, -3.0, 0.0, heading=math.pi / 2)  # facing +y
    env.ball_pos[0] = (4.0, 3.0)
    run(env, encode_action(FORWARD, TURN_NONE, NO_KICK), 10)
    assert env.pos[0, 0, 1] > 1.0 and abs(env.pos[0, 0, 0] + 3.0) < 1e-9  # forward = +y here
    h0 = env.heading[0, 0]
    run(env, encode_action(STAY, TURN_LEFT, NO_KICK), 3)
    assert env.heading[0, 0] - h0 == pytest.approx(3 * env.cfg.turn_rate)


def test_kick_only_works_within_reach_and_in_front():
    reach = 0.35 + 0.15 + 0.25
    kick = encode_action(STAY, TURN_NONE, HARD)
    for gap, heading, works in [(reach - 0.05, 0.0, True), (reach + 0.05, 0.0, False),
                                (reach - 0.05, math.pi, False)]:  # in reach but behind
        env = placed("empty_goal")
        put(env, 0, 0.0, 0.0, heading)
        env.ball_pos[0] = (gap, 0.0)
        _, _, _, _, info = env.step(np.array([[kick]]))
        assert bool(info["kicked"][0, 0]) == works
        assert bool(info["kick_missed"][0, 0]) == (not works)
        if works:  # sent along the heading at the hard speed (less one step of friction)
            assert env.ball_vel[0, 0] == pytest.approx(8.0, rel=0.1)
            assert abs(env.ball_vel[0, 1]) < 1e-9
        else:
            assert np.abs(env.ball_vel[0]).max() == 0.0


def test_kick_strengths_are_ordered():
    speeds = []
    for k in (SOFT, MEDIUM, HARD):
        env = placed("empty_goal")
        put(env, 0, 0.0, 0.0, 0.0)
        env.ball_pos[0] = (0.6, 0.0)
        env.step(np.array([[encode_action(STAY, TURN_NONE, k)]]))
        speeds.append(env.ball_vel[0, 0])
    assert 0 < speeds[0] < speeds[1] < speeds[2]


def test_friction_slows_the_ball_until_it_stops():
    env = placed("empty_goal", max_steps=1000)
    put(env, 0, -5.0, -3.0)
    env.ball_pos[0] = (-3.0, 0.0)
    env.ball_vel[0] = (3.0, 0.0)
    speeds = []
    for _ in range(80):
        env.step(np.array([[STAY_STILL]]))
        speeds.append(np.linalg.norm(env.ball_vel[0]))
    assert all(b < a for a, b in zip(speeds, speeds[1:]) if a > 0)
    assert speeds[-1] == 0.0
    assert 1.0 < env.ball_pos[0, 0] + 3.0 < 4.0  # rolled a few units, then stopped


def test_ball_bounces_off_the_side_wall():
    env = placed("empty_goal")
    put(env, 0, -5.0, 0.0)
    env.ball_pos[0] = (0.0, 3.5)
    env.ball_vel[0] = (0.0, 6.0)
    bounced = False
    for _ in range(5):
        _, _, _, _, info = env.step(np.array([[STAY_STILL]]))
        bounced |= bool(info["wall_bounce"][0])
    assert bounced and env.ball_vel[0, 1] < 0
    assert abs(env.ball_pos[0, 1]) <= 4.0 - 0.15


def test_end_wall_outside_the_goal_bounces_without_a_goal():
    env = placed("empty_goal")
    put(env, 0, -5.0, 0.0)
    env.ball_pos[0] = (5.0, 2.5)  # beside the goal (half-width 1.25)
    env.ball_vel[0] = (6.0, 0.0)
    for _ in range(5):
        _, _, term, _, info = env.step(np.array([[STAY_STILL]]))
        assert not term[0]
    assert env.ball_vel[0, 0] < 0 and env.ball_pos[0, 0] < 6.0


def test_walls_keep_players_and_ball_inside():
    env = make_env("1v1", n_envs=16, seed=3)
    cfg = env.cfg
    rng = np.random.default_rng(0)
    env.reset()
    hl, hw = cfg.field_length / 2, cfg.field_width / 2
    for _ in range(500):
        env.step(rng.integers(0, N_ACTIONS, (16, 1)))
        p, b = env.pos, env.ball_pos
        assert (np.abs(p[..., 0]) <= hl - cfg.player_radius + 1e-9).all()
        assert (np.abs(p[..., 1]) <= hw - cfg.player_radius + 1e-9).all()
        assert (np.abs(p).sum(-1) <= hl + hw - cfg.corner_cut - cfg.player_radius * math.sqrt(2) + 1e-9).all()
        assert (np.abs(b[:, 1]) <= hw - cfg.ball_radius + 1e-9).all()
        assert (np.abs(b[:, 0]) <= hl).all()  # past the goal line only means a goal
        beyond_wall = np.abs(b[:, 0]) > hl - cfg.ball_radius
        assert (np.abs(b[beyond_wall, 1]) < cfg.goal_width / 2).all()  # only in a goal mouth


def test_players_do_not_overlap_for_long():
    env = placed("1v1", opponent=StandStill())
    put(env, 0, -1.0, 0.0, 0.0)
    put(env, 1, 0.0, 0.0, math.pi)
    env.ball_pos[0] = (0.0, 3.0)
    for _ in range(20):  # player 0 runs into player 1
        run(env, encode_action(FORWARD, TURN_NONE, NO_KICK), 1)
        assert np.linalg.norm(env.pos[0, 0] - env.pos[0, 1]) >= 2 * 0.35 - 0.05
    assert env.pos[0, 0, 0] < env.pos[0, 1, 0]  # pushed it along instead of passing through


# ------------------------------------------------------------------ goals, episodes
@pytest.mark.parametrize("direction, scorer", [(+1, 0), (-1, 1)])
def test_goal_terminates_with_the_right_scorer_and_reward(direction, scorer):
    env = placed("1v1", opponent=StandStill())
    put(env, 0, 0.0, 3.0)
    put(env, 1, 0.0, -3.0)
    env.ball_pos[0] = (direction * 5.5, 0.3)
    env.ball_vel[0] = (direction * 6.0, 0.0)
    _, reward, term, trunc, info = env.step(np.array([[STAY_STILL]]))
    assert term[0] and not trunc[0]
    assert info["goal"][0] and info["scoring_team"][0] == scorer
    assert reward[0, 0] == (1.0 if scorer == 0 else -1.0)  # we control team 0
    assert info["episode_steps"][0] == 1
    assert env.t[0] == 0  # auto-reset started a new episode


def test_no_goal_means_zero_reward_and_truncation_at_max_steps():
    env = placed("1v1", opponent=StandStill(), max_steps=30)
    outs = run(env, STAY_STILL, 30)
    assert all(o[1][0, 0] == 0.0 and not o[2][0] for o in outs)
    assert [bool(o[3][0]) for o in outs] == [False] * 29 + [True]


def test_without_auto_reset_stepping_a_finished_game_raises():
    env = placed("1v1", opponent=StandStill(), max_steps=3, auto_reset=False)
    run(env, STAY_STILL, 3)
    with pytest.raises(RuntimeError):
        env.step(np.array([[STAY_STILL]]))
    env.reset_games(np.array([True]))
    env.step(np.array([[STAY_STILL]]))


def test_final_obs_is_the_end_of_the_episode_before_reset():
    env = placed("1v1", opponent=StandStill())
    put(env, 0, 0.0, 3.0)
    env.ball_pos[0] = (5.5, 0.0)
    env.ball_vel[0] = (6.0, 0.0)
    obs, _, term, _, info = env.step(np.array([[STAY_STILL]]))
    assert term[0]
    ball = env.obs_layout["ball_pos"]
    assert not np.allclose(info["final_obs"][0, 0, ball], obs[0, 0, ball])
    # the final obs saw the ball in the goal: beyond the attacked goal's centre, from player 0
    att = env.obs_layout["attack_goal"]
    assert np.linalg.norm(info["final_obs"][0, 0, ball]) > np.linalg.norm(info["final_obs"][0, 0, att]) - 0.05


def test_custom_reward_hook_is_used():
    seen = []

    def reward_fn(env, info):
        seen.append(sorted(info))
        return np.full((env.n_envs, env.n_players), 0.5)

    env = make_env("1v1", n_envs=3, seed=0, reward_fn=reward_fn)
    env.reset()
    _, r, *_ = env.step(np.zeros((3, 1), dtype=int))
    np.testing.assert_array_equal(r, np.full((3, 1), 0.5))
    assert {"goal", "scoring_team", "kicked", "touched", "possession", "wall_bounce"} <= set(seen[0])


# --------------------------------------------------------------------- observations
@pytest.mark.parametrize("stage, teams, dim", [("empty_goal", (1, 0), 15), ("1v1", (1, 1), 20)])
def test_obs_shape_layout_and_finite(stage, teams, dim):
    env = make_env(stage, n_envs=8, seed=1)
    obs = env.reset()
    assert env.obs_dim == dim == OBS_FIXED + 5 * (teams[0] - 1 + teams[1])
    assert obs.shape == (8, 1, dim) and obs.dtype == np.float32
    assert sum(s.stop - s.start for s in env.obs_layout.values()) == dim
    o, *_ = rollout(env, 200, seed=2)
    assert np.isfinite(o).all()
    assert np.abs(o).max() < 3.0  # roughly normalized


def test_2v2_and_padded_obs_slots():
    cfg = SoccerConfig(n_team0=2, n_team1=2)
    env = SoccerEnv(cfg, n_envs=2, seed=0)
    assert env.reset().shape == (2, 4, 30)
    env = make_env("empty_goal", seed=0, obs_slots=(1, 1))  # pad: one teammate, one opponent slot
    obs = env.reset()
    assert obs.shape == (1, 1, 25)
    assert (obs[0, 0, OBS_FIXED:] == 0).all()  # empty slots are zeros, present flag 0


def test_obs_is_ego_centric_and_the_same_for_both_teams_in_a_mirrored_kickoff():
    env = make_env("1v1", n_envs=4, seed=5, controlled=[0, 1], symmetric_kickoff=True)
    obs = env.reset()
    np.testing.assert_allclose(obs[:, 0], obs[:, 1], atol=1e-6)


def test_obs_values_match_a_hand_placed_scene():
    env = placed("1v1", opponent=StandStill())
    put(env, 0, 0.0, 0.0, heading=math.pi / 2)  # facing +y: world +x is to the agent's right
    put(env, 1, 0.0, 2.0)
    env.ball_pos[0] = (1.2, 0.0)
    o = env.observe()[0, 0]
    lay = env.obs_layout
    L = env.cfg.field_length
    np.testing.assert_allclose(o[lay["ball_pos"]], [0.0, -1.2 / L], atol=1e-6)
    np.testing.assert_allclose(o[lay["own_heading"]], [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(o[lay["attack_goal"]], [0.0, -6.0 / L], atol=1e-6)
    np.testing.assert_allclose(o[lay["opp0"]], [1.0, 2.0 / L, 0.0, 0.0, 0.0], atol=1e-6)
    assert o[lay["can_kick"]][0] == 0.0  # 1.2 away is out of reach


# ---------------------------------------------------------- determinism, batching
def test_same_seed_same_trajectory():
    a = rollout(make_env("1v1", n_envs=4, seed=11), 300, seed=1)
    b = rollout(make_env("1v1", n_envs=4, seed=11), 300, seed=1)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    c = rollout(make_env("1v1", n_envs=4, seed=12), 300, seed=1)
    assert not np.array_equal(a[0], c[0])


def test_reset_seed_restarts_the_kickoffs():
    env = make_env("1v1", n_envs=3, seed=0)
    first = env.reset(seed=4)
    env.reset()
    np.testing.assert_array_equal(env.reset(seed=4), first)


def check_batched_matches_single(make, n, steps, seed):
    batched = make(n, seed)
    acts = np.random.default_rng(0).integers(0, N_ACTIONS, (steps, n, len(batched.controlled)))
    out_b = [batched.reset()]
    for a in acts:
        out_b.append(batched.step(a))
    for i, s in enumerate(game_seeds(seed, n)):
        single = make(1, [s])
        np.testing.assert_array_equal(single.reset(), out_b[0][i:i + 1])
        for t, a in enumerate(acts):
            o, r, te, tr, _ = single.step(a[i:i + 1])
            ob, rb, teb, trb, _ = out_b[t + 1]
            np.testing.assert_array_equal(o, ob[i:i + 1])
            np.testing.assert_array_equal(r, rb[i:i + 1])
            assert te[0] == teb[i] and tr[0] == trb[i]


def test_batched_step_matches_one_game_at_a_time():
    check_batched_matches_single(lambda n, s: make_env("1v1", n_envs=n, seed=s), 5, 300, 21)


@pytest.mark.slow
def test_batched_2v2_self_play_matches_one_game_at_a_time():
    cfg = SoccerConfig(n_team0=2, n_team1=2, max_steps=150)
    check_batched_matches_single(lambda n, s: SoccerEnv(cfg, n_envs=n, seed=s), 6, 1000, 8)


# ------------------------------------------------------------------ scripted player
def scripted_outcomes(n, limit, seed, **overrides):
    """First-episode outcome of n empty-goal games played by the scripted player."""
    env = make_env("empty_goal", n_envs=n, seed=seed, auto_reset=False, **overrides)
    bot = ScriptedPlayer()
    env.reset()
    outcome = np.full(n, -2)  # -2 still playing, -1 timed out, else scoring team
    for _ in range(limit):
        _, _, term, trunc, info = env.step(bot.act(env, env.controlled))
        new = (term | trunc) & (outcome == -2)
        outcome[new] = np.where(term[new], info["scoring_team"][new], -1)
        if (outcome != -2).all():
            break
        env.reset_games(term | trunc)
    return outcome


def test_scripted_player_scores_on_an_empty_goal():
    outcome = scripted_outcomes(100, 200, seed=7)
    assert (outcome == 0).mean() >= 0.95


@pytest.mark.slow
def test_scripted_player_scores_from_anywhere_on_the_field():
    anywhere = dict(ball_spawn_x=(-1, 1), ball_spawn_y=(-1, 1), player_spawn_x=(-1, 1),
                    player_spawn_y=(-1, 1), max_steps=400)
    outcome = scripted_outcomes(1000, 400, seed=9, **anywhere)
    assert (outcome == 0).mean() >= 0.9
    assert (outcome == 1).mean() <= 0.02  # own goals


def test_scripted_player_is_deterministic_and_beats_random_play():
    n = 32
    env = make_env("1v1", n_envs=n, seed=3)
    rng = np.random.default_rng(0)
    env.reset()
    goals_for, goals_against = 0, 0
    for _ in range(400):
        _, r, *_ = env.step(rng.integers(0, N_ACTIONS, (n, 1)))
        goals_for += int((r > 0).sum())
        goals_against += int((r < 0).sum())
    assert goals_against > 5 * max(goals_for, 1)
    bot = ScriptedPlayer()
    np.testing.assert_array_equal(bot.act(env, [1]), ScriptedPlayer().act(env, [1]))


# ------------------------------------------------------------------------- replays
@pytest.mark.slow
def test_replay_records_one_game_and_draws_it(tmp_path):
    from envs.soccer_render import record_episode, save_gif, save_strip

    env = make_env("empty_goal", n_envs=3, seed=0)
    bot = ScriptedPlayer()
    ep = record_episode(env, lambda obs: bot.act(env, env.controlled), game=1)
    assert ep["scoring_team"] == 0 and ep["frames"][-1]["goal"]
    assert [f["t"] for f in ep["frames"]] == list(range(len(ep["frames"])))
    assert env.auto_reset  # restored
    save_strip(ep, tmp_path / "strip.png", n=4)
    save_gif(ep, tmp_path / "replay.gif", every=4)
    assert (tmp_path / "strip.png").stat().st_size > 1000
    assert (tmp_path / "replay.gif").stat().st_size > 1000


def test_3d_page_holds_the_recorded_games(tmp_path):
    import json
    import re

    from envs.soccer_render import record_episode, save_3d

    bot = ScriptedPlayer()
    games = []
    for stage, seed in (("empty_goal", 0), ("1v1", 1)):
        env = make_env(stage, n_envs=1, seed=seed)
        games.append({"name": f"{stage} </script>", "blurb": "b",
                      "episode": record_episode(env, lambda obs, env=env: bot.act(env, env.controlled))})
    save_3d(games, tmp_path / "index.html")
    page = (tmp_path / "index.html").read_text()
    assert "</script>\",\"blurb" not in page  # names can't end the inline script early
    data = json.loads(re.search(r"const DATA = (.*?);\nconst C =", page, re.S).group(1))
    assert [e["name"] for e in data["episodes"]] == [g["name"] for g in games]
    for e, g in zip(data["episodes"], games):
        ep = g["episode"]
        assert len(e["frames"]) == len(ep["frames"]) and e["scoring"] == ep["scoring_team"]
        n = len(ep["team"])
        assert all(len(row) == 2 + 3 * n + 1 for row in e["frames"])
        last = ep["frames"][-1]
        np.testing.assert_allclose(e["frames"][-1][:2], last["ball"], atol=1e-3)
        np.testing.assert_allclose(e["frames"][-1][2:4], last["pos"][0], atol=1e-3)
    kicks = [row[-1] for row in data["episodes"][0]["frames"]]
    assert any(k & 1 for k in kicks)  # the scripted player's shot is marked
    with pytest.raises(ValueError):  # games on different fields can't share a page
        other = make_env("empty_goal", n_envs=1, seed=0, field_length=14.0)
        save_3d(games + [{"name": "x", "episode": record_episode(other)}], tmp_path / "bad.html")


def test_touch_limit_by_hand():
    from envs.soccer import SoccerConfig, SoccerEnv, encode_action
    env = SoccerEnv(SoccerConfig(n_team0=2, n_team1=1, max_touches=2), 1, 0)
    env.reset()
    idle, kick = encode_action(0, 1, 0), encode_action(0, 1, 1)

    def put(who, gap=0.55):  # ball in front of this player, everyone else far away
        env.pos[0] = [[-4, 2], [-4, -2], [4, 0]]
        env.vel[0], env.heading[0] = 0, 0
        env.ball_pos[0], env.ball_vel[0] = env.pos[0, who] + [gap, 0], 0
        return env.observe()[0, who, 10]

    def do(who, action=kick):
        acts = np.full((1, 3), idle)
        acts[0, who] = action
        return env.step(acts)[-1]

    bump = lambda who: put(who, 0.4) is not None and do(who, idle)["touched"][0, who]
    assert put(0) == 1.0 and do(0)["kicked"][0, 0]
    assert put(0) == 0.5 and bump(0)                    # a bump costs a touch too
    assert put(0) == 0.0 and not do(0)["kicked"][0, 0]  # used up: no kick,
    assert not bump(0)                                  # and the ball rolls through
    assert bump(2) and put(0) == 0.0                    # an opponent's bump gives nothing back
    put(2), do(2)
    assert put(0) == 1.0                                # its kick does
    do(0), put(0), do(0)
    assert put(0) == 0.0 and bump(1) and put(0) == 1.0  # and so does any touch by a teammate
    do(0), env.reset()
    assert put(0) == 1.0                                # a new game starts fresh


def test_shot_range_by_hand():
    from envs.soccer import SoccerConfig, SoccerEnv, encode_action
    idle, hard = encode_action(0, 1, 0), encode_action(0, 1, 3)

    def shoot(ball_x, heading, who=0, shot_range=3.0, steps=25, defender=(-5.0, 3.0)):
        """Player `who` kicks hard from ball_x. Returns the scoring team, -1 if no goal."""
        env = SoccerEnv(SoccerConfig(n_team0=1, n_team1=1, shot_range=shot_range), 1, 0, auto_reset=False)
        env.reset()
        env.pos[0] = [[-5.0, -3.0], defender]
        env.pos[0, who] = [ball_x - 0.55 * np.cos(heading), 0]
        env.vel[0], env.heading[0], env.heading[0, who] = 0, 0, heading
        env.ball_pos[0], env.ball_vel[0] = [ball_x, 0], 0
        for k in range(steps):
            acts = np.full((1, 2), idle)
            acts[0, who] = hard if k == 0 else idle
            *_, done, _, info = env.step(acts)
            if done[0]:
                return info["scoring_team"][0]
        assert abs(env.ball_pos[0, 0]) < env._hl  # it came back off the goal line
        return -1

    assert shoot(3.5, 0.0) == 0                       # close enough
    assert shoot(1.5, 0.0) == -1                      # too far: the goal line is a wall
    assert shoot(1.5, 0.0, shot_range=None) == 0      # no rule: fine from anywhere
    assert shoot(1.5, 0.0, who=1, defender=(0, 0)) == 0  # an own goal counts from anywhere
