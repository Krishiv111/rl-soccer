"""Play a batch of games and grade every move: chapters 2 and 3 of the PPO story."""
from __future__ import annotations

import numpy as np
import torch

from rl.gae import gae


def grade_games(rewards, values, ends, end_values, last_values, gamma: float, lam: float) -> np.ndarray:
    """Run gae separately on every game inside a batch, so credit never leaks into the next one.

    rewards, values: (T, B). ends: (T, B) bool, True on the last step of a game.
    end_values: (T, B), the coach's guess for where that game stopped (0 after a goal, the
    guess for the final spot if time ran out). last_values: (B,), the guess for games still
    running when the batch stops.
    """
    T, B = rewards.shape
    grades = np.zeros((T, B))
    for b in range(B):
        start = 0
        for t in range(T):
            if ends[t, b] or t == T - 1:
                last = end_values[t, b] if ends[t, b] else last_values[b]
                grades[start:t + 1, b] = gae(rewards[start:t + 1, b], values[start:t + 1, b],
                                             gamma, lam, last_value=last)
                start = t + 1
    return grades


@torch.no_grad()
def collect(env, obs: np.ndarray, actor, critic, n_steps: int, gamma: float = 0.99, lam: float = 0.95):
    """Play n_steps in every game of `env` (one controlled player), starting from `obs` (B, 1, D).

    Returns (batch, next_obs, stats). batch holds flat tensors for ppo_update.
    """
    B, D = env.n_envs, env.obs_dim
    states = np.zeros((n_steps, B, D), dtype=np.float32)
    actions = np.zeros((n_steps, B), dtype=np.int64)
    logps, values, rewards, end_values = (np.zeros((n_steps, B)) for _ in range(4))
    ends = np.zeros((n_steps, B), dtype=bool)
    goals = conceded = games = 0

    for t in range(n_steps):
        x = torch.from_numpy(obs[:, 0].copy())
        dist = actor(x)
        a = dist.sample()
        states[t], actions[t] = x.numpy(), a.numpy()
        logps[t] = dist.log_prob(a).numpy()
        values[t] = critic(x).squeeze(-1).numpy()

        obs, reward, terminated, truncated, info = env.step(a.numpy())
        rewards[t] = reward[:, 0]
        ends[t] = terminated | truncated
        if truncated.any():  # time ran out: the game could have gone on, so ask the coach
            final = torch.from_numpy(info["final_obs"][truncated, 0].copy())
            end_values[t, truncated] = critic(final).squeeze(-1).numpy()
        goals += int((info["scoring_team"] == 0).sum())
        conceded += int((info["scoring_team"] == 1).sum())
        games += int(ends[t].sum())

    last_values = critic(torch.from_numpy(obs[:, 0].copy())).squeeze(-1).numpy()
    grades = grade_games(rewards, values, ends, end_values, last_values, gamma, lam)

    def flat(x, dtype=torch.float32):
        return torch.as_tensor(x.reshape(n_steps * B, *x.shape[2:]), dtype=dtype)

    batch = {"states": flat(states), "actions": flat(actions, torch.int64), "old_log_probs": flat(logps),
             "advantages": flat(grades), "returns": flat(grades + values)}
    return batch, obs, {"goals": goals, "conceded": conceded, "games": games}
