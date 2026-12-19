"""A deterministic scripted soccer player: an opponent, and a check that scoring is possible.

Each step, for each player it drives:
1. Aim: the kick direction is the heading closest to "ball -> centre of the goal it
   attacks" that its fixed-size turns can reach (within half a turn of it).
2. Chase: go to the spot just behind the ball along that direction. If it is beside or
   in front of the ball, it first goes around the ball's side so it doesn't push the
   ball back toward its own goal.
3. Face: far from the ball it faces where it is going (forward is the fastest move);
   near the ball it turns to the kick direction, using back and strafe moves to adjust.
4. Kick: when the ball is in reach and in front, and it faces the kick direction.

It reads the game state directly, not observations, so it doesn't depend on the
observation layout. It has no randomness: the same state always gives the same action.
"""
from __future__ import annotations

import numpy as np

from envs.soccer import (BACK, FORWARD, HARD, LEFT, MEDIUM, NO_KICK, RIGHT, STAY, TURN_LEFT, TURN_NONE,
                         TURN_RIGHT, SoccerEnv, _wrap, encode_action)


def _inside(env: SoccerEnv, x, y):
    """Points pulled to where a player's centre can be: inside the walls and cut corners."""
    x, y = np.clip(x, -env._px, env._px), np.clip(y, -env._py, env._py)
    excess = np.maximum(np.abs(x) + np.abs(y) - env._pc, 0.0)
    return x - 0.5 * excess * np.sign(x), y - 0.5 * excess * np.sign(y)


class ScriptedPlayer:
    """Chase the ball, get behind it facing the goal, kick when in reach and aligned.

    Args:
        kick: kick strength used for shots (1 soft, 2 medium, 3 hard).
        near_ball: within this distance of the ball, face the kick direction instead of
            the direction of travel.
        detour: extra side clearance when going around the ball.
    """

    def __init__(self, kick: int = HARD, near_ball: float = 1.5, detour: float = 0.6) -> None:
        if kick not in (1, 2, 3):
            raise ValueError(f"kick must be 1, 2 or 3, got {kick}")
        self.kick = kick
        self.near_ball = near_ball
        self.detour = detour

    def act(self, env: SoccerEnv, players) -> np.ndarray:
        """Action ids (B, len(players)) for the given players of every game."""
        cfg = env.cfg
        players = np.asarray(players, dtype=np.intp)
        tr = cfg.turn_rate
        clear = cfg.player_radius + cfg.ball_radius
        p = env.pos[:, players]                    # (B, k, 2)
        th = env.heading[:, players]               # (B, k)
        bx = env.ball_pos[:, None, 0]              # (B, 1)
        by = env.ball_pos[:, None, 1]
        goal_x = env.team_sign[players] * env._hl  # (k,) centre of the goal each attacks

        # 1. aim: try every heading its turns can reach. Its kicking spot is just
        #    behind the ball, pulled inside the field; it must still leave the ball in
        #    reach, in front, and not overlapping the player. Score each heading by where the ball ends up going, after
        #    bouncing off any wall within a metre (so in a corner it banks the ball out),
        #    and never shoot at its own goal. Pick the best: the closest to ball -> goal.
        spot = clear + 0.05
        aim = np.arctan2(-by, goal_x - bx)
        n_dirs = int(round(2 * np.pi / tr))
        offsets = (np.arange(n_dirs) - n_dirs // 2) * tr
        cand = th[..., None] + offsets                       # (B, k, n_dirs)
        cx, cy = np.cos(cand), np.sin(cand)
        bxc, byc = bx[..., None], by[..., None]
        sx, sy = _inside(env, bxc - cx * spot, byc - cy * spot)
        gx, gy = bxc - sx, byc - sy                          # ball as seen from the spot
        gd = np.sqrt(gx * gx + gy * gy)
        fits = (gd >= clear - 0.05) & (gd <= env._reach - 0.05) & (gx * cx + gy * cy >= 0.3 * gd)
        wall_x = np.sign(cx) * env._bx
        y_wall = byc + (wall_x - bxc) / np.where(cx != 0, cx, 1.0) * cy
        mouth = np.abs(y_wall) < env._ghw
        at_own_goal = (cx * np.sign(goal_x)[:, None] < -1e-9) & (np.abs(y_wall) < env._ghw + 0.5)
        ex = np.where((np.abs(bxc + cx) > env._bx) & ~mouth, -cx, cx)
        ey = np.where(np.abs(byc + cy) > env._by, -cy, cy)
        nx, ny = np.sign(bxc + cx), np.sign(byc + cy)   # a cut corner it would hit
        en = np.where(np.abs(bxc + cx) + np.abs(byc + cy) > env._bc, 0.5 * (ex * nx + ey * ny), 0.0)
        ex, ey = ex - 2 * np.maximum(en, 0.0) * nx, ey - 2 * np.maximum(en, 0.0) * ny
        score = ex * np.cos(aim)[..., None] + ey * np.sin(aim)[..., None]
        score = np.where(fits & ~at_own_goal, score, -np.inf)
        best = np.argmax(score, axis=-1)[..., None]
        boxed_in = ~np.isfinite(np.take_along_axis(score, best, -1)[..., 0])
        kick_dir = np.where(boxed_in, th + np.round(_wrap(aim - th) / tr) * tr,
                            np.take_along_axis(cand, best, -1)[..., 0])
        hx, hy = np.cos(kick_dir), np.sin(kick_dir)

        # 2. where to go: the kicking spot, or around the ball's side first; if no
        #    heading works (ball wedged at its own goal line), just run at the ball
        rx, ry = p[..., 0] - bx, p[..., 1] - by
        along = rx * hx + ry * hy          # > 0: on the goal side of the ball
        lateral = ry * hx - rx * hy        # > 0: to the left of the kick line
        side = np.where(lateral >= 0, 1.0, -1.0)
        behind = along < -0.5 * clear
        go_around = clear + self.detour
        tx = np.where(behind, bx - hx * spot, bx - hy * side * go_around - hx * (clear + 0.2))
        ty = np.where(behind, by - hy * spot, by + hx * side * go_around - hy * (clear + 0.2))
        tx, ty = _inside(env, np.where(boxed_in, bx, tx), np.where(boxed_in, by, ty))
        # aim from where momentum will carry it, so it doesn't overshoot
        dx = tx - (p[..., 0] + env.vel[:, players, 0] * cfg.player_accel_time)
        dy = ty - (p[..., 1] + env.vel[:, players, 1] * cfg.player_accel_time)
        dist_t = np.sqrt(dx * dx + dy * dy)

        # 3. face the kick direction near the ball, else the way it is going
        near = np.sqrt(rx * rx + ry * ry) < self.near_ball
        want = np.where(near & behind, kick_dir, np.arctan2(dy, dx))
        err = _wrap(want - th)
        turn = np.where(err > tr / 2, TURN_LEFT, np.where(err < -tr / 2, TURN_RIGHT, TURN_NONE))
        th_new = th + np.where(turn == TURN_LEFT, tr, np.where(turn == TURN_RIGHT, -tr, 0.0))
        c, s = np.cos(th_new), np.sin(th_new)

        # move: the body-relative move whose world velocity best matches the way to go
        ux, uy = dx / np.maximum(dist_t, 1e-9), dy / np.maximum(dist_t, 1e-9)
        fwd = c * ux + s * uy                      # cos of the angle to the target
        left = c * uy - s * ux
        scores = np.stack([np.zeros_like(fwd), fwd, -cfg.back_speed_frac * fwd,
                           cfg.strafe_speed_frac * left, -cfg.strafe_speed_frac * left])
        move = np.array([STAY, FORWARD, BACK, LEFT, RIGHT])[np.argmax(scores, axis=0)]
        move = np.where(dist_t < 0.05, STAY, move)

        # 4. kick when the ball is in reach, in front, and the heading is the kick
        #    direction: a shot if that is toward the goal, else a medium clearance
        d_b = np.sqrt(rx * rx + ry * ry)
        can = (d_b <= env._reach) & (-rx * c - ry * s >= env._cos_cone * d_b)
        aligned = np.abs(_wrap(th_new - kick_dir)) <= tr / 2
        on_goal = np.abs(_wrap(th_new - aim)) <= tr / 2 + 1e-9
        kick = np.where(can & aligned & ~boxed_in, np.where(on_goal, self.kick, MEDIUM), NO_KICK)
        return encode_action(move, turn, kick)
