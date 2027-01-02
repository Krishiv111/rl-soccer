"""Top-down 2D soccer for self-play RL: numpy only, many games stepped at once.

Field
-----
The field is a rectangle centred on the origin: x in [-L/2, L/2] along its length, y in
[-W/2, W/2] across it. Each short side has a goal opening of width `goal_width` centred
on y = 0. Each corner is cut off by a 45-degree wall (`corner_cut`), so the ball can't
get stuck in a corner where nobody can kick it out. Team 0 attacks the goal at x = +L/2,
team 1 the goal at x = -L/2. Players are numbered team 0 first: in 2v2, players 0 and 1
are team 0, players 2 and 3 team 1.

Each step (dt seconds of game time)
-----------------------------------
1. Every player turns by `turn_rate` to the left or right, or not at all.
2. Its velocity moves toward the commanded body-relative velocity (stay, forward, back,
   strafe left, strafe right), with time constant `player_accel_time`, and it moves.
   Players overlapping each other are pushed apart, and they are held inside the field:
   the goal lines are walls for players.
3. Kicks: a player that kicks while the ball is within reach (centre distance at most
   player_radius + ball_radius + kick_reach) and within `kick_cone` of its heading sets
   the ball's velocity to the kick speed along its new heading. If several players
   kick at once, the one closest to the ball wins. A kick out of reach does nothing.
   With `max_touches` set, a player that has used that many touches (every step it kicks
   or bumps the ball is one) can't kick, and the ball rolls through it, until a teammate
   touches the ball or an opponent kicks it. An opponent's bump isn't enough, or players
   would bounce the ball off defenders to get their touches back.
4. Friction slows the ball (exponential drag plus a constant rolling friction), then it
   moves. It bounces off players' bodies and off the walls. When its centre crosses a
   goal line inside the opening, the attacking team of that goal scores and the
   episode ends. With `shot_range` set, the goal counts only if that team's last touch
   was within shot_range of the goal's centre, or the other team kicked the ball in
   itself; otherwise the goal line acts as a wall. A deflection off a defender doesn't
   make a long shot count.

The physics is deterministic. Randomness enters only at kickoff, from one random
generator per game, so game i of a batch plays exactly like a single game seeded with
`game_seeds(seed, n)[i]`.

State (B = number of parallel games, P = number of players)
-----------------------------------------------------------
pos (B, P, 2), vel (B, P, 2), heading (B, P) in radians, ball_pos (B, 2),
ball_vel (B, 2), t (B,) steps in the current episode, last_touch (B,) player or -1.

Actions
-------
60 discrete actions = move 5 x turn 3 x kick 4, with
    action = (move * 3 + turn) * 4 + kick
    move: 0 stay, 1 forward, 2 back, 3 strafe left, 4 strafe right (body-relative)
    turn: 0 left (counter-clockwise), 1 none, 2 right
    kick: 0 none, 1 soft, 2 medium, 3 hard (along the heading, only within reach)
Use encode_action / decode_action. Physics reads the actions only through the tables
built by _action_tables, so changing the action set means changing those two places.

Observations (per agent, float32, ego-centric)
----------------------------------------------
"Ego frame": rotated so +x is the agent's heading and +y is its left. "Team frame": the
world as seen by the agent's team, rotated 180 degrees for team 1, so both teams see
themselves attacking +x and the same policy can play either side.

    index  name          meaning                                              scale
    0-1    own_vel       own velocity, ego frame                              / player_speed
    2-3    own_heading   sin, cos of the heading, team frame                  already in [-1, 1]
    4-5    own_pos       own position, team frame                             / (L/2, W/2)
    6-7    ball_pos      ball position relative to self, ego frame            / L
    8-9    ball_vel      ball velocity minus own velocity, ego frame          / hardest kick speed
    10     can_kick      1 if a kick now would touch the ball, else 0*
    11-12  attack_goal   centre of the goal this agent attacks, relative, ego / L
    13-14  defend_goal   centre of the goal this agent defends, relative, ego / L
    * with max_touches set: the share of its touches still left, when in reach.
    then 5 floats per teammate slot, then 5 per opponent slot, in player order:
           present (1 or 0), relative position (ego, / L), velocity relative to
           self (ego, / player_speed). Empty slots are all zeros.

The number of slots is the team sizes by default (1v1: 0 teammates, 1 opponent, so 20
floats; empty goal: 15; 2v2: 30). Set `obs_slots` to pad, so that for example an
empty-goal policy has the same input size as a 1v1 one. `env.obs_layout` maps each
name to its slice. Relative velocities can reach about 2 in size; nothing is clipped.

Rewards and events
------------------
`step` returns (obs, reward, terminated, truncated, info). The reward comes from a
pluggable hook, reward_fn(env, info) -> (B, P) array for all players; the env returns
the columns of the players the caller controls. It is called after the physics and
before any auto-reset, so env state is the end of the step. The default,
`sparse_goal_reward`, gives +1 to the scoring team and -1 to the conceding team.

info holds (B,) or (B, P) arrays describing this step:
    goal, scoring_team (-1 if none), kicked, kick_missed (tried out of reach), touched
    (kicked or bumped the ball), last_touch (player, -1 if nobody yet this episode),
    possession (team of the closest player within reach, -1 if nobody is),
    wall_bounce, prev_pos and prev_ball_pos (positions at the start of the step),
    episode_steps (steps taken in the episode, before any reset), and final_obs (the
    observation after this step, before any auto-reset; equal to obs where no game
    ended). The ball cannot go out: walls keep it in.

Episodes
--------
reset(seed) places the ball and players at random in the stage's spawn boxes (no
overlaps) with random headings. A goal terminates the episode; reaching max_steps
truncates it. With auto_reset (default), finished games restart inside step().
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Sequence

import numpy as np

# ------------------------------------------------------------------------- actions
MOVES = ("stay", "forward", "back", "left", "right")
TURNS = ("left", "none", "right")
KICKS = ("none", "soft", "medium", "hard")
N_MOVES, N_TURNS, N_KICKS = len(MOVES), len(TURNS), len(KICKS)
N_ACTIONS = N_MOVES * N_TURNS * N_KICKS  # 60

STAY, FORWARD, BACK, LEFT, RIGHT = range(N_MOVES)
TURN_LEFT, TURN_NONE, TURN_RIGHT = range(N_TURNS)
NO_KICK, SOFT, MEDIUM, HARD = range(N_KICKS)


def encode_action(move, turn, kick):
    """(move, turn, kick) -> action id in [0, 60). Works elementwise on arrays."""
    m, t, k = np.asarray(move), np.asarray(turn), np.asarray(kick)
    for name, x, n in (("move", m, N_MOVES), ("turn", t, N_TURNS), ("kick", k, N_KICKS)):
        if np.any((x < 0) | (x >= n)):
            raise ValueError(f"{name} must be in [0, {n}), got {x}")
    a = (m * N_TURNS + t) * N_KICKS + k
    return int(a) if a.ndim == 0 else a


def decode_action(action):
    """action id -> (move, turn, kick). Works elementwise on arrays."""
    a = np.asarray(action)
    if np.any((a < 0) | (a >= N_ACTIONS)):
        raise ValueError(f"action must be in [0, {N_ACTIONS}), got {action}")
    rest, kick = np.divmod(a, N_KICKS)
    move, turn = np.divmod(rest, N_TURNS)
    if a.ndim == 0:
        return int(move), int(turn), int(kick)
    return move, turn, kick


def _action_tables(cfg: "SoccerConfig"):
    """Per action id: commanded body-frame velocity (60, 2), turn angle (60,), kick speed (60,)."""
    move, turn, kick = decode_action(np.arange(N_ACTIONS))
    body = np.array([
        [0.0, 0.0],                       # stay
        [1.0, 0.0],                       # forward
        [-cfg.back_speed_frac, 0.0],      # back
        [0.0, cfg.strafe_speed_frac],     # strafe left
        [0.0, -cfg.strafe_speed_frac],    # strafe right
    ]) * cfg.player_speed
    turn_angle = np.array([1.0, 0.0, -1.0]) * cfg.turn_rate  # left is counter-clockwise
    kick_speed = np.array([0.0, *cfg.kick_speeds])
    return body[move], turn_angle[turn], kick_speed[kick]


# -------------------------------------------------------------------------- config
@dataclass(frozen=True)
class SoccerConfig:
    """Physics constants and episode settings. Lengths in field units, time in seconds."""

    n_team0: int = 1
    n_team1: int = 1
    # field
    field_length: float = 12.0
    field_width: float = 8.0
    goal_width: float = 2.5
    corner_cut: float = 1.0              # each corner is cut by a 45-degree wall this far along both sides
    player_radius: float = 0.35
    ball_radius: float = 0.15
    dt: float = 0.1
    # players
    player_speed: float = 2.0            # top speed moving forward
    back_speed_frac: float = 0.6         # backing up is slower ...
    strafe_speed_frac: float = 0.75      # ... and so is strafing
    player_accel_time: float = 0.2       # time constant to reach the commanded velocity
    turn_rate: float = math.pi / 12      # radians per step (15 degrees)
    # ball
    kick_speeds: tuple = (2.5, 5.0, 8.0)  # soft, medium, hard
    kick_reach: float = 0.25             # max gap between player and ball edges for a kick
    kick_cone: float = math.pi / 2       # max angle between heading and the ball for a kick
    ball_drag: float = 0.8               # exponential slowdown, 1/s
    ball_rolling_friction: float = 0.3   # constant slowdown, units/s^2
    wall_restitution: float = 0.6        # ball speed kept off a wall (normal part)
    player_restitution: float = 0.4      # ball bouncing off a player's body
    max_touches: int | None = None       # kicks and bumps a player gets before someone else must play; None = no limit
    shot_range: float | None = None      # goals count only from this close to the goal; None = from anywhere
    # episodes; spawn boxes are fractions of (L/2, W/2) in world coordinates, and
    # team 1 uses team 0's box mirrored through the centre
    max_steps: int = 400
    ball_spawn_x: tuple = (-0.1, 0.1)
    ball_spawn_y: tuple = (-0.3, 0.3)
    player_spawn_x: tuple = (-0.8, -0.2)
    player_spawn_y: tuple = (-0.8, 0.8)
    symmetric_kickoff: bool = False      # ball at the centre, team 1 a mirror of team 0
    obs_slots: tuple | None = None       # (teammate slots, opponent slots); None = team sizes

    def __post_init__(self):
        if self.n_team0 < 1 or self.n_team1 < 0:
            raise ValueError("need n_team0 >= 1 and n_team1 >= 0")
        if not 0 < self.goal_width < self.field_width:
            raise ValueError("goal_width must be between 0 and field_width")
        if not 0 <= self.corner_cut <= (self.field_width - self.goal_width) / 2:
            raise ValueError("corner_cut must be between 0 and the wall beside each goal")
        if min(self.player_radius, self.ball_radius, self.dt, self.player_speed, self.turn_rate) <= 0:
            raise ValueError("radii, dt, player_speed and turn_rate must be positive")
        if len(self.kick_speeds) != N_KICKS - 1 or min(self.kick_speeds) <= 0:
            raise ValueError(f"kick_speeds needs {N_KICKS - 1} positive speeds")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.max_touches is not None and self.max_touches < 1:
            raise ValueError("max_touches must be >= 1, or None for no limit")
        if self.shot_range is not None and self.shot_range <= 0:
            raise ValueError("shot_range must be positive, or None for no limit")
        if self.symmetric_kickoff and self.n_team0 != self.n_team1:
            raise ValueError("symmetric_kickoff needs teams of equal size")


# Each stage is a set of SoccerConfig overrides. The caller controls team 0; any other
# players are driven by the opponent policy (the scripted player by default).
STAGES = {
    "empty_goal": dict(n_team0=1, n_team1=0, max_steps=200,
                       ball_spawn_x=(-0.2, 0.6), ball_spawn_y=(-0.6, 0.6),
                       player_spawn_x=(-0.8, 0.2)),
    "1v1": dict(n_team0=1, n_team1=1, max_steps=400),
}


def make_env(stage: str = "1v1", n_envs: int = 1, seed=0, *, controlled=None, opponent=None,
             reward_fn=None, auto_reset: bool = True, **overrides) -> "SoccerEnv":
    """Build a SoccerEnv for a stage ("empty_goal" or "1v1"); extra keyword arguments
    override SoccerConfig fields. By default the caller controls team 0 and team 1 is
    played by ScriptedPlayer. For self-play pass controlled=[0, 1] (every player)."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; choose from {sorted(STAGES)}")
    cfg = replace(SoccerConfig(), **{**STAGES[stage], **overrides})
    if controlled is None:
        controlled = list(range(cfg.n_team0))
    if opponent is None and len(controlled) < cfg.n_team0 + cfg.n_team1:
        from envs.scripted import ScriptedPlayer  # imported here: scripted imports this module
        opponent = ScriptedPlayer()
    return SoccerEnv(cfg, n_envs, seed, controlled=controlled, opponent=opponent,
                     reward_fn=reward_fn, auto_reset=auto_reset)


# ------------------------------------------------------------------- rewards, seeds
def sparse_goal_reward(env: "SoccerEnv", info: dict) -> np.ndarray:
    """+1 for every player on the scoring team, -1 for the other team, else 0. (B, P)."""
    st = info["scoring_team"][:, None]
    return np.where(st >= 0, np.where(env.team[None, :] == st, 1.0, -1.0), 0.0)


def game_seeds(seed, n: int) -> list:
    """The per-game seeds that a batch of n games uses for an integer seed."""
    return np.random.SeedSequence(seed).spawn(n)


def _game_rngs(seed, n: int) -> list:
    if isinstance(seed, (list, tuple)):
        if len(seed) != n:
            raise ValueError(f"need one seed per game ({n}), got {len(seed)}")
        return [np.random.default_rng(s) for s in seed]
    return [np.random.default_rng(s) for s in game_seeds(seed, n)]


def obs_layout(mate_slots: int, opp_slots: int) -> dict:
    """Name -> slice of the observation vector (see the module docstring)."""
    fields = [("own_vel", 2), ("own_heading", 2), ("own_pos", 2), ("ball_pos", 2),
              ("ball_vel", 2), ("can_kick", 1), ("attack_goal", 2), ("defend_goal", 2)]
    fields += [(f"mate{k}", 5) for k in range(mate_slots)]
    fields += [(f"opp{k}", 5) for k in range(opp_slots)]
    layout, i = {}, 0
    for name, size in fields:
        layout[name] = slice(i, i + size)
        i += size
    return layout


OBS_FIXED = 15  # floats before the teammate and opponent slots


def _wrap(angle):
    """Angle(s) into [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _corner_excess(x, y, limit):
    """How far points are past the cut corners (|x| + |y| <= limit), and the corner signs."""
    return np.abs(x) + np.abs(y) - limit, np.sign(x), np.sign(y)


# ----------------------------------------------------------------------------- env
class SoccerEnv:
    """N parallel soccer games. See the module docstring for the rules and layouts.

    Args:
        config: a SoccerConfig.
        n_envs: number of parallel games B.
        seed: an int (or None for fresh entropy), or one seed per game.
        controlled: indices of the players the caller acts for (default: all). Actions
            and observations come in this order.
        opponent: drives every other player; needs act(env, players) -> (B, len(players))
            action ids. Required when `controlled` leaves players out.
        reward_fn: reward_fn(env, info) -> (B, P). Default: sparse_goal_reward.
        auto_reset: restart finished games inside step(). If False, stepping while
            any game is over raises; call reset() or reset_games().
    """

    def __init__(self, config: SoccerConfig | None = None, n_envs: int = 1, seed=0, *,
                 controlled: Sequence[int] | None = None, opponent=None,
                 reward_fn: Callable | None = None, auto_reset: bool = True) -> None:
        cfg = config if config is not None else SoccerConfig()
        if n_envs < 1:
            raise ValueError(f"n_envs must be >= 1, got {n_envs}")
        self.cfg = cfg
        self.n_envs = B = int(n_envs)
        self.n_players = P = cfg.n_team0 + cfg.n_team1
        self.team = np.array([0] * cfg.n_team0 + [1] * cfg.n_team1)
        self.team_sign = 1.0 - 2.0 * self.team  # +1 for team 0, -1 for team 1
        ctrl = np.arange(P) if controlled is None else np.asarray(controlled, dtype=np.intp)
        if ctrl.ndim != 1 or len(ctrl) == 0 or len(set(ctrl.tolist())) != len(ctrl) \
                or ctrl.min() < 0 or ctrl.max() >= P:
            raise ValueError(f"controlled must be distinct players in [0, {P}), got {controlled}")
        self.controlled = ctrl
        self.others = np.array([p for p in range(P) if p not in set(ctrl.tolist())], dtype=np.intp)
        if len(self.others) and opponent is None:
            raise ValueError(f"players {self.others.tolist()} are not controlled; pass an opponent")
        self.opponent = opponent
        self.reward_fn = reward_fn if reward_fn is not None else sparse_goal_reward
        self.auto_reset = auto_reset

        # derived constants
        self._hl, self._hw = cfg.field_length / 2, cfg.field_width / 2
        self._ghw = cfg.goal_width / 2
        # cut corners: a circle of radius r stays inside while |x| + |y| <= limit - r * sqrt(2)
        corner = self._hl + self._hw - cfg.corner_cut if cfg.corner_cut > 0 else np.inf
        self._pc = corner - cfg.player_radius * math.sqrt(2)
        self._bc = corner - cfg.ball_radius * math.sqrt(2)
        self._px, self._py = self._hl - cfg.player_radius, self._hw - cfg.player_radius
        self._bx, self._by = self._hl - cfg.ball_radius, self._hw - cfg.ball_radius
        self._accel = 1.0 - math.exp(-cfg.dt / cfg.player_accel_time)
        self._decay = math.exp(-cfg.ball_drag * cfg.dt)
        self._decel = cfg.ball_rolling_friction * cfg.dt
        self._reach = cfg.player_radius + cfg.ball_radius + cfg.kick_reach
        self._cos_cone = math.cos(cfg.kick_cone)
        self._move_of, self._turn_of, self._kick_of = _action_tables(cfg)
        self._pairs = [(i, j) for i in range(P) for j in range(i + 1, P)]
        if self._pairs:
            self._pair_i, self._pair_j = (np.array(x) for x in zip(*self._pairs))

        # observation slots: other players of the same team, then of the other team
        teams = [t for t, n in ((0, cfg.n_team0), (1, cfg.n_team1)) if n > 0]
        size = {0: cfg.n_team0, 1: cfg.n_team1}
        need = (max(size[t] - 1 for t in teams), max(size[1 - t] for t in teams))
        slots = tuple(cfg.obs_slots) if cfg.obs_slots is not None else need
        if slots[0] < need[0] or slots[1] < need[1]:
            raise ValueError(f"obs_slots {slots} too small for these teams; need at least {need}")
        self.obs_slots = slots
        self.obs_dim = OBS_FIXED + 5 * (slots[0] + slots[1])
        self.obs_layout = obs_layout(*slots)
        self._mate_idx = np.full((P, slots[0]), -1, dtype=np.intp)
        self._opp_idx = np.full((P, slots[1]), -1, dtype=np.intp)
        for p in range(P):
            mates = [q for q in range(P) if q != p and self.team[q] == self.team[p]]
            opps = [q for q in range(P) if self.team[q] != self.team[p]]
            self._mate_idx[p, :len(mates)] = mates
            self._opp_idx[p, :len(opps)] = opps

        # state
        self.pos = np.zeros((B, P, 2))
        self.vel = np.zeros((B, P, 2))
        self.heading = np.zeros((B, P))
        self.ball_pos = np.zeros((B, 2))
        self.ball_vel = np.zeros((B, 2))
        self.t = np.zeros(B, dtype=np.int64)
        self.last_touch = np.full(B, -1, dtype=np.int64)
        self.used = np.zeros((B, P), dtype=np.int64)  # touches used since someone else played the ball
        self.launch = np.zeros((B, 2, 2))  # where the ball was at each team's last touch
        self.kick_team = np.full(B, -1, dtype=np.int64)  # team of the last kick, -1 if none yet
        self._over = np.ones(B, dtype=bool)  # games that need a reset before stepping
        self._rngs = _game_rngs(seed, B)

    # ------------------------------------------------------------------ episodes
    def reset(self, seed=None) -> np.ndarray:
        """Kick off every game; returns obs (B, A, obs_dim). A seed (int, or one per game)
        restarts the random generators; otherwise they carry on."""
        if seed is not None:
            self._rngs = _game_rngs(seed, self.n_envs)
        self.reset_games(np.ones(self.n_envs, dtype=bool))
        return self.observe()

    def reset_games(self, mask) -> None:
        """Kick off the games where mask is True, each from its own random generator."""
        for g in np.flatnonzero(mask):
            self._kickoff(g)
        self.t[mask] = 0
        self.last_touch[mask] = -1
        self.used[mask] = 0
        self.launch[mask] = 0.0
        self.kick_team[mask] = -1
        self._over[mask] = False

    def _kickoff(self, g: int) -> None:
        cfg, rng = self.cfg, self._rngs[g]
        n0, P = cfg.n_team0, self.n_players
        scale = np.array([self._hl, self._hw])
        lim = np.array([self._px, self._py])
        lo = np.array([cfg.player_spawn_x[0], cfg.player_spawn_y[0]]) * scale
        hi = np.array([cfg.player_spawn_x[1], cfg.player_spawn_y[1]]) * scale
        min_pp = 2 * cfg.player_radius + 0.1
        min_pb = cfg.player_radius + cfg.ball_radius + 0.1
        for _ in range(1000):
            if cfg.symmetric_kickoff:
                ball = np.zeros(2)
                p0 = np.clip(rng.uniform(lo, hi, size=(n0, 2)), -lim, lim)
                pos = np.concatenate([p0, -p0])
                h0 = rng.uniform(-np.pi, np.pi, size=n0)
                head = np.concatenate([h0, _wrap(h0 + np.pi)])
            else:
                blo = np.array([cfg.ball_spawn_x[0], cfg.ball_spawn_y[0]]) * scale
                bhi = np.array([cfg.ball_spawn_x[1], cfg.ball_spawn_y[1]]) * scale
                ball = np.clip(rng.uniform(blo, bhi), -np.array([self._bx, self._by]),
                               np.array([self._bx, self._by]))
                pos = np.clip(rng.uniform(lo, hi, size=(P, 2)), -lim, lim)
                pos[n0:] *= -1.0  # team 1 spawns in the mirrored box
                head = rng.uniform(-np.pi, np.pi, size=P)
            gaps_b = np.linalg.norm(pos - ball, axis=1)
            gaps_p = [np.linalg.norm(pos[i] - pos[j]) for i, j in self._pairs]
            inside = (np.abs(pos).sum(1) <= self._pc).all() and np.abs(ball).sum() <= self._bc
            if inside and gaps_b.min() >= min_pb and (not gaps_p or min(gaps_p) >= min_pp):
                break
        else:
            raise RuntimeError("could not place the players without overlaps; widen the spawn boxes")
        self.pos[g], self.heading[g] = pos, head
        self.vel[g] = 0.0
        self.ball_pos[g], self.ball_vel[g] = ball, 0.0

    # ---------------------------------------------------------------------- step
    def step(self, actions):
        """Advance every game one step. actions: (B, A) action ids for the controlled
        players ((B,) is accepted when there is one). Returns (obs, reward,
        terminated, truncated, info): obs (B, A, obs_dim) float32, reward (B, A),
        terminated and truncated (B,) bools, info a dict of event arrays."""
        if self._over.any():
            raise RuntimeError("some games are over or not started; call reset() or reset_games()")
        B, A = self.n_envs, len(self.controlled)
        act = np.asarray(actions)
        if act.shape == (B,) and A == 1:
            act = act[:, None]
        if act.shape != (B, A) or not np.issubdtype(act.dtype, np.integer):
            raise ValueError(f"actions must be integers of shape ({B}, {A}), got {act.dtype} {act.shape}")
        if act.min() < 0 or act.max() >= N_ACTIONS:
            raise ValueError(f"actions must be in [0, {N_ACTIONS})")
        full = np.empty((B, self.n_players), dtype=np.intp)
        full[:, self.controlled] = act
        if len(self.others):
            full[:, self.others] = self.opponent.act(self, self.others)

        info = self._advance(full)
        reward = self.reward_fn(self, info)[:, self.controlled]
        terminated = info["goal"]
        truncated = (self.t >= self.cfg.max_steps) & ~terminated
        info["episode_steps"] = self.t.copy()
        obs = self.observe()
        info["final_obs"] = obs
        done = terminated | truncated
        if done.any():
            if self.auto_reset:
                self.reset_games(done)
                obs = self.observe()
            else:
                self._over |= done
        return obs, reward, terminated, truncated, info

    def _advance(self, act: np.ndarray) -> dict:
        """The physics of one step for all games; act is (B, P). Returns the event info."""
        cfg = self.cfg
        B, P = self.n_envs, self.n_players
        r_p, r_b = cfg.player_radius, cfg.ball_radius
        pos, vel, ball, bvel = self.pos, self.vel, self.ball_pos, self.ball_vel
        prev_pos, prev_ball = pos.copy(), ball.copy()

        # 1. turn
        head = _wrap(self.heading + self._turn_of[act])
        self.heading = head
        c, s = np.cos(head), np.sin(head)

        # 2. move toward the commanded velocity, then push apart and hold inside the field
        cmd = self._move_of[act]
        fx, fy = cmd[..., 0], cmd[..., 1]
        vel[..., 0] += (c * fx - s * fy - vel[..., 0]) * self._accel
        vel[..., 1] += (s * fx + c * fy - vel[..., 1]) * self._accel
        pos += vel * cfg.dt
        if self._pairs:
            d = pos[:, self._pair_j] - pos[:, self._pair_i]  # (B, pairs, 2)
            dist = np.sqrt((d * d).sum(-1))
            overlap = 2 * r_p - dist
            if (overlap > 0).any():
                safe = np.where(dist > 1e-9, dist, 1.0)
                n = d / safe[..., None]
                n[..., 0] = np.where(dist > 1e-9, n[..., 0], 1.0)  # same spot: push along x
                push = 0.5 * np.maximum(overlap, 0.0)[..., None] * n
                for k, (i, j) in enumerate(self._pairs):  # fixed order keeps games independent
                    pos[:, i] -= push[:, k]
                    pos[:, j] += push[:, k]
        for axis, lim in ((0, self._px), (1, self._py)):
            out = np.abs(pos[..., axis]) > lim
            if out.any():
                pos[..., axis] = np.clip(pos[..., axis], -lim, lim)
                vel[..., axis] = np.where(out, 0.0, vel[..., axis])
        excess, sx, sy = _corner_excess(pos[..., 0], pos[..., 1], self._pc)
        out = excess > 0
        if out.any():  # back onto the corner wall, and stop moving into it
            step_in = np.where(out, 0.5 * excess, 0.0)
            pos[..., 0] -= step_in * sx
            pos[..., 1] -= step_in * sy
            vn = np.where(out, np.maximum(0.5 * (vel[..., 0] * sx + vel[..., 1] * sy), 0.0), 0.0)
            vel[..., 0] -= vn * sx
            vel[..., 1] -= vn * sy

        # 3. kicks
        d = ball[:, None, :] - pos
        dist = np.sqrt((d * d).sum(-1))
        can = (dist <= self._reach) & (d[..., 0] * c + d[..., 1] * s >= self._cos_cone * dist)
        may_touch = self._touches_left() > 0
        can &= may_touch
        kspeed = self._kick_of[act]
        wants = kspeed > 0
        valid = wants & can
        kicked = np.zeros((B, P), dtype=bool)
        if valid.any():
            rows = np.flatnonzero(valid.any(1))
            who = np.argmin(np.where(valid, dist, np.inf), axis=1)[rows]
            kicked[rows, who] = True
            sp = kspeed[rows, who]
            bvel[rows, 0] = c[rows, who] * sp
            bvel[rows, 1] = s[rows, who] * sp
        kick_missed = wants & ~can

        # 4. friction, move, bounce off players
        speed = np.sqrt((bvel * bvel).sum(-1))
        slower = np.maximum(speed * self._decay - self._decel, 0.0)
        bvel *= (slower / np.where(speed > 0, speed, 1.0))[:, None]
        ball += bvel * cfg.dt
        d = ball[:, None, :] - pos
        dist = np.sqrt((d * d).sum(-1))
        overlap = r_p + r_b - dist
        contact = (overlap > 0) & may_touch
        if contact.any():
            safe = np.where(dist > 1e-9, dist, 1.0)
            n = d / safe[..., None]
            n[..., 0] = np.where(dist > 1e-9, n[..., 0], 1.0)
            ball += (np.where(contact, overlap, 0.0)[..., None] * n).sum(1)
            vn = ((bvel[:, None, :] - vel) * n).sum(-1)  # closing speed along the normal
            impulse = np.where(contact & (vn < 0), -(1.0 + cfg.player_restitution) * vn, 0.0)
            bvel += (impulse[..., None] * n).sum(1)
        touched = kicked | contact
        mates = self.team[:, None] == self.team[None]
        np.fill_diagonal(mates, False)
        fresh = (touched[:, :, None] & mates).any(1) | (kicked[:, :, None] & (self.team[:, None] != self.team)).any(1)
        self.used = np.where(fresh, 0, self.used) + touched

        for team in (0, 1):
            mine = self.team == team
            self.launch[:, team] = np.where(touched[:, mine].any(1)[:, None], prev_ball, self.launch[:, team])
            self.kick_team = np.where(kicked[:, mine].any(1), team, self.kick_team)

        # 5. walls and goals
        e = cfg.wall_restitution
        out = np.abs(ball[:, 1]) > self._by
        bounced = out
        if out.any():
            ball[:, 1] = np.where(out, np.sign(ball[:, 1]) * (2 * self._by - np.abs(ball[:, 1])), ball[:, 1])
            bvel[:, 1] = np.where(out, -e * bvel[:, 1], bvel[:, 1])
        goal = np.zeros(B, dtype=bool)
        scoring = np.full(B, -1, dtype=np.int64)
        ax = np.abs(ball[:, 0])
        past = ax > self._bx
        if past.any():
            crossed = ax > self._hl
            # where the centre crossed the goal line during this step
            dx = ball[:, 0] - prev_ball[:, 0]
            frac = (np.sign(ball[:, 0]) * self._hl - prev_ball[:, 0]) / np.where(dx != 0, dx, 1.0)
            y_cross = prev_ball[:, 1] + np.where(crossed, frac, 0.0) * (ball[:, 1] - prev_ball[:, 1])
            goal = crossed & (np.abs(y_cross) < self._ghw)
            if cfg.shot_range is not None:
                shooter = np.where(ball[:, 0] > 0, 0, 1)
                mouth = np.stack([np.sign(ball[:, 0]) * self._hl, np.zeros(B)], 1)
                shot_from = np.linalg.norm(self.launch[np.arange(B), shooter] - mouth, axis=1)
                goal &= (shot_from <= cfg.shot_range) | (self.kick_team == 1 - shooter)
            # bounce off the end wall unless it's a goal or the ball is still entering the mouth
            bounce = past & ~goal & (crossed | (np.abs(ball[:, 1]) >= self._ghw))
            ball[:, 0] = np.where(bounce, np.sign(ball[:, 0]) * (2 * self._bx - ax), ball[:, 0])
            bvel[:, 0] = np.where(bounce, -e * bvel[:, 0], bvel[:, 0])
            bounced = bounced | bounce
            scoring = np.where(goal, np.where(ball[:, 0] > 0, 0, 1), -1)
        excess, sx, sy = _corner_excess(ball[:, 0], ball[:, 1], self._bc)
        out = excess > 0
        if out.any():  # mirror across the corner wall
            ball[:, 0] -= np.where(out, excess, 0.0) * sx
            ball[:, 1] -= np.where(out, excess, 0.0) * sy
            vn = np.where(out, np.maximum(0.5 * (bvel[:, 0] * sx + bvel[:, 1] * sy), 0.0), 0.0)
            bvel[:, 0] -= (1.0 + e) * vn * sx
            bvel[:, 1] -= (1.0 + e) * vn * sy
            bounced = bounced | out

        # 6. bookkeeping
        self.t += 1
        d = ball[:, None, :] - pos
        dist = np.sqrt((d * d).sum(-1))
        if touched.any():
            who = np.argmin(np.where(touched, dist, np.inf), axis=1)
            self.last_touch = np.where(touched.any(1), who, self.last_touch)
        closest = np.argmin(dist, axis=1)
        possession = np.where(dist.min(1) <= self._reach, self.team[closest], -1)
        return {
            "goal": goal, "scoring_team": scoring, "kicked": kicked, "kick_missed": kick_missed,
            "touched": touched, "last_touch": self.last_touch.copy(), "possession": possession,
            "wall_bounce": bounced, "prev_pos": prev_pos, "prev_ball_pos": prev_ball,
        }

    def _touches_left(self) -> np.ndarray:
        """(B, P): the share of each player's touches still left; all 1 without a limit."""
        if self.cfg.max_touches is None:
            return np.ones((self.n_envs, self.n_players))
        return np.maximum(1 - self.used / self.cfg.max_touches, 0)

    # --------------------------------------------------------------- observations
    def observe(self, players=None) -> np.ndarray:
        """Ego-centric observations (B, len(players), obs_dim) float32 for the given
        players (default: the controlled ones). Layout in the module docstring."""
        cfg = self.cfg
        pl = self.controlled if players is None else np.asarray(players, dtype=np.intp)
        p, v, th = self.pos[:, pl], self.vel[:, pl], self.heading[:, pl]
        c, s = np.cos(th), np.sin(th)
        sign = self.team_sign[pl]
        B, A = th.shape
        inv_l = 1.0 / cfg.field_length
        out = np.empty((B, A, self.obs_dim), dtype=np.float32)

        def ego(i, dx, dy, scale):  # rotate world vectors into the agent's frame
            out[..., i] = (c * dx + s * dy) * scale
            out[..., i + 1] = (c * dy - s * dx) * scale

        px, py = p[..., 0], p[..., 1]
        ego(0, v[..., 0], v[..., 1], 1.0 / cfg.player_speed)
        out[..., 2] = sign * s
        out[..., 3] = sign * c
        out[..., 4] = sign * px / self._hl
        out[..., 5] = sign * py / self._hw
        bdx = self.ball_pos[:, None, 0] - px
        bdy = self.ball_pos[:, None, 1] - py
        ego(6, bdx, bdy, inv_l)
        ego(8, self.ball_vel[:, None, 0] - v[..., 0], self.ball_vel[:, None, 1] - v[..., 1],
            1.0 / max(cfg.kick_speeds))
        bd = np.sqrt(bdx * bdx + bdy * bdy)
        out[..., 10] = (bd <= self._reach) & (bdx * c + bdy * s >= self._cos_cone * bd)
        if cfg.max_touches is not None:
            out[..., 10] *= self._touches_left()[:, pl]
        gx = sign * self._hl
        ego(11, gx - px, -py, inv_l)
        ego(13, -gx - px, -py, inv_l)

        col = OBS_FIXED
        cc, ss = c[..., None], s[..., None]
        for table in (self._mate_idx, self._opp_idx):
            idx = table[pl]  # (A, slots), -1 where empty
            n = idx.shape[1]
            if n == 0:
                continue
            present = (idx >= 0).astype(float)
            j = np.where(idx >= 0, idx, 0)
            dx = self.pos[:, j, 0] - px[..., None]
            dy = self.pos[:, j, 1] - py[..., None]
            dvx = self.vel[:, j, 0] - v[..., 0, None]
            dvy = self.vel[:, j, 1] - v[..., 1, None]
            block = np.empty((B, A, n, 5))
            block[..., 0] = present
            block[..., 1] = (cc * dx + ss * dy) * inv_l * present
            block[..., 2] = (cc * dy - ss * dx) * inv_l * present
            block[..., 3] = (cc * dvx + ss * dvy) / cfg.player_speed * present
            block[..., 4] = (cc * dvy - ss * dvx) / cfg.player_speed * present
            out[..., col:col + 5 * n] = block.reshape(B, A, 5 * n)
            col += 5 * n
        return out
