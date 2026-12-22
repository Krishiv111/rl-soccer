"""Replays of soccer episodes: an animated GIF or PNG strip with matplotlib, or a 3D page.

Not used in training. Record one game of an env, then draw it:

    episode = record_episode(env, policy)          # policy(obs) -> actions
    save_gif(episode, "replay.gif")
    save_strip(episode, "replay.png", n=8)
    save_3d([{"name": "My game", "blurb": "...", "episode": episode}], "index.html")

save_3d writes viewer/soccer_3d.html with the games inside it: a three.js page (loaded
from a CDN, so it needs internet) to play, scrub and orbit around the replays. The
physics stays 2D; the heights in that view are only for the picture.

From the command line, the scripted player on an empty goal, or scripted vs scripted:

    uv run python -m envs.soccer_render --stage empty_goal
    uv run python -m envs.soccer_render --stage 1v1 --seed 3
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon, Rectangle

from envs.soccer import N_ACTIONS, SoccerEnv, make_env

TEAM_COLORS = ("#2f6fdf", "#e0483e")  # team 0 blue, team 1 red
TRAIL = 15  # ball positions shown behind it
VIEWER_3D = Path(__file__).resolve().parents[1] / "viewer" / "soccer_3d.html"


def record_episode(env: SoccerEnv, policy=None, game: int = 0, seed=None) -> dict:
    """Play env until game `game` ends and record that game. policy(obs) -> actions
    (B, A); default random. Resets env (with `seed` if given). Returns a dict with the
    config, each player's team, the frames, and the scoring team (-1 if it timed out).
    Each frame: t, pos (P, 2), heading (P,), ball (2,), kicked (P,), goal."""
    rng = np.random.default_rng(0)
    if policy is None:
        policy = lambda obs: rng.integers(0, N_ACTIONS, obs.shape[:2])  # noqa: E731
    auto = env.auto_reset
    env.auto_reset = False  # keep the final state of the game instead of restarting it
    try:
        obs = env.reset(seed)
        frames = [_frame(env, game, np.zeros(env.n_players, bool), False)]
        while True:
            obs, _, term, trunc, info = env.step(policy(obs))
            frames.append(_frame(env, game, info["kicked"][game], bool(info["goal"][game])))
            if term[game] or trunc[game]:
                scoring = int(info["scoring_team"][game])
                break
            others = (term | trunc)
            if others.any():
                env.reset_games(others)
                obs = env.observe()
    finally:
        env.auto_reset = auto
    return {"cfg": env.cfg, "team": env.team.copy(), "frames": frames, "scoring_team": scoring}


def _frame(env, g, kicked, goal):
    return {"t": int(env.t[g]), "pos": env.pos[g].copy(), "heading": env.heading[g].copy(),
            "ball": env.ball_pos[g].copy(), "kicked": np.array(kicked, bool), "goal": goal}


def draw_frame(ax, episode: dict, i: int) -> None:
    """Draw frame i of an episode on a matplotlib Axes."""
    cfg, frames = episode["cfg"], episode["frames"]
    hl, hw, ghw, cut = cfg.field_length / 2, cfg.field_width / 2, cfg.goal_width / 2, cfg.corner_cut
    ax.clear()
    ax.set_xlim(-hl - 0.8, hl + 0.8)
    ax.set_ylim(-hw - 0.4, hw + 0.4)
    ax.set_aspect("equal")
    ax.axis("off")
    field = [(-hl + cut, -hw), (hl - cut, -hw), (hl, -hw + cut), (hl, hw - cut),
             (hl - cut, hw), (-hl + cut, hw), (-hl, hw - cut), (-hl, -hw + cut)]
    ax.add_patch(Polygon(field, closed=True, facecolor="#3f9b4a", edgecolor="white", lw=2))
    ax.plot([0, 0], [-hw, hw], color="white", lw=1, alpha=0.6)
    ax.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor="white", lw=1, alpha=0.6))
    for side, team in ((-1, 0), (1, 1)):  # each goal in the colour of the team defending it
        x0 = hl if side > 0 else -hl - 0.5
        ax.add_patch(Rectangle((x0, -ghw), 0.5, 2 * ghw, facecolor=TEAM_COLORS[team], alpha=0.35,
                               edgecolor="white", lw=2))

    f = frames[i]
    trail = np.array([fr["ball"] for fr in frames[max(0, i - TRAIL):i + 1]])
    ax.plot(trail[:, 0], trail[:, 1], color="white", lw=1.5, alpha=0.5)
    for p, (x, y) in enumerate(f["pos"]):
        color = TEAM_COLORS[episode["team"][p]]
        ax.add_patch(Circle((x, y), cfg.player_radius, facecolor=color,
                            edgecolor="yellow" if f["kicked"][p] else "black", lw=3 if f["kicked"][p] else 1))
        h = f["heading"][p]
        ax.plot([x, x + cfg.player_radius * 1.3 * math.cos(h)], [y, y + cfg.player_radius * 1.3 * math.sin(h)],
                color="black", lw=2)
    ax.add_patch(Circle(tuple(f["ball"]), cfg.ball_radius, facecolor="white", edgecolor="black", lw=1, zorder=5))
    title = f"t = {f['t']}"
    if f["goal"]:
        title += f"   GOAL: team {episode['scoring_team']}"
    elif i == len(frames) - 1 and episode["scoring_team"] < 0:
        title += "   time up"
    ax.set_title(title, fontsize=10)


def _render(episode, i, size=(6.0, 4.2), dpi=80) -> np.ndarray:
    fig = Figure(figsize=size, dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 0.93])
    draw_frame(ax, episode, i)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def save_gif(episode: dict, path, fps: float | None = None, every: int = 1) -> None:
    """Animated GIF of the episode, at real game speed by default (1 / dt frames per
    second). `every` keeps one frame in that many."""
    from PIL import Image  # matplotlib depends on Pillow

    fps = fps or 1.0 / episode["cfg"].dt / every
    idx = list(range(0, len(episode["frames"]), every))
    if idx[-1] != len(episode["frames"]) - 1:
        idx.append(len(episode["frames"]) - 1)
    images = [Image.fromarray(_render(episode, i)) for i in idx]
    images += [images[-1]] * int(fps)  # hold the last frame for a second
    images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0)


def save_strip(episode: dict, path, n: int = 8, cols: int = 4) -> None:
    """A PNG grid of n frames spread evenly over the episode, ending on the last one."""
    last = len(episode["frames"]) - 1
    idx = sorted(set(np.linspace(0, last, min(n, last + 1)).round().astype(int).tolist()))
    rows = math.ceil(len(idx) / cols)
    fig = Figure(figsize=(3.2 * cols, 2.4 * rows), dpi=100)
    FigureCanvasAgg(fig)
    for k, i in enumerate(idx):
        draw_frame(fig.add_subplot(rows, cols, k + 1), episode, i)
    fig.tight_layout()
    fig.savefig(path)


def episode_rows(episode: dict) -> list:
    """One compact row per frame for the 3D viewer: ball x, y, then x, y, heading of
    each player, then a bitmask of the players who kicked (bit p for player p)."""
    rows = []
    for f in episode["frames"]:
        row = [round(float(v), 3) for v in f["ball"]]
        for (x, y), h in zip(f["pos"], f["heading"]):
            row += [round(float(x), 3), round(float(y), 3), round(float(h), 3)]
        row.append(int(sum(1 << p for p, k in enumerate(f["kicked"]) if k)))
        rows.append(row)
    return rows


def save_3d(games: list, path) -> None:
    """Write the 3D replay page with these games in it. Each game is a dict with
    "name", "blurb" and "episode" (from record_episode); all must share one field."""
    if not games:
        raise ValueError("need at least one game")
    c = games[0]["episode"]["cfg"]
    field = (c.field_length, c.field_width, c.goal_width, c.corner_cut, c.player_radius, c.ball_radius, c.dt)
    data = {"cfg": {"L": c.field_length, "W": c.field_width, "goal": c.goal_width, "cut": c.corner_cut,
                    "rp": c.player_radius, "rb": c.ball_radius, "dt": c.dt}, "episodes": []}
    for i, g in enumerate(games):
        ep, gc = g["episode"], g["episode"]["cfg"]
        if (gc.field_length, gc.field_width, gc.goal_width, gc.corner_cut, gc.player_radius,
                gc.ball_radius, gc.dt) != field:
            raise ValueError(f"game {i} ({g['name']}) has a different field or timestep from game 0")
        data["episodes"].append({"key": f"game-{i}", "name": g["name"], "blurb": g.get("blurb", ""),
                                 "team": [int(t) for t in ep["team"]], "scoring": int(ep["scoring_team"]),
                                 "frames": episode_rows(ep)})
    page = VIEWER_3D.read_text()
    if page.count("/*DATA*/null") != 1:
        raise RuntimeError(f"{VIEWER_3D} has lost its /*DATA*/null placeholder")
    # "</" can't appear inside the inline script; names and blurbs are only ever shown as text
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    Path(path).write_text(page.replace("/*DATA*/null", blob))


def main() -> None:
    from envs.scripted import ScriptedPlayer
    from experiments.common import new_results_dir

    ap = argparse.ArgumentParser(description="Record and draw one scripted-player episode.")
    ap.add_argument("--stage", default="empty_goal", choices=["empty_goal", "1v1"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy", default="scripted", choices=["scripted", "random"],
                    help="who plays team 0 (team 1 is always the scripted player)")
    args = ap.parse_args()

    env = make_env(args.stage, n_envs=1, seed=args.seed)
    bot = ScriptedPlayer()
    policy = (lambda obs: bot.act(env, env.controlled)) if args.policy == "scripted" else None
    episode = record_episode(env, policy)
    out = new_results_dir("replays")
    save_gif(episode, out / "replay.gif")
    save_strip(episode, out / "replay.png")
    result = f"team {episode['scoring_team']} scored" if episode["scoring_team"] >= 0 else "time up"
    print(f"{args.stage}, seed {args.seed}: {result} after {episode['frames'][-1]['t']} steps")
    print(f"saved {out / 'replay.gif'} and {out / 'replay.png'}")


if __name__ == "__main__":
    main()
