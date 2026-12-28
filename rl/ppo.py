"""PPO: proximal policy optimization (Schulman et al. 2017, arXiv 1707.06347).

Tests: uv run pytest tests/test_ppo.py

PPO is the loop you know (play, grade with GAE, nudge the policy, repeat) plus one idea:
it learns from each batch of games several times, so it caps how far any action's chance
may move in one batch. That cap is the clip, and it lives in the loss below.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def clipped_policy_loss(new_logp: torch.Tensor, old_logp: torch.Tensor, advantages: torch.Tensor,
                        clip_eps: float = 0.2) -> torch.Tensor:
    """The paper's L^CLIP (section 3), turned into a loss to minimize.

    Args:
        new_logp: log of each taken action's chance under the policy being updated.
        old_logp: log of the same actions' chances under the policy that played the games
            (theta_old in the paper). Fixed numbers, not updated.
        advantages: the grade of each step (your gae output).
        clip_eps: epsilon, how far a chance may move: 0.2 means 20%.
    All three tensors have one entry per step.

    Steps:
        1. ratio = new chance / old chance. With logs, that's exp(new_logp - old_logp).
        2. unclipped = ratio * advantage
        3. clipped   = (ratio squeezed into [1 - clip_eps, 1 + clip_eps]) * advantage
        4. for each step take the SMALLER of the two (the paper's min)
        5. average over steps
        6. return MINUS that average: optimizers go downhill, and we want the objective up.

    Returns a single number (a 0-dimensional tensor) that torch can take the gradient of.
    """
    ratio = torch.exp(new_logp - old_logp)                    # how far each chance moved
    clipped_ratio = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
    unclipped = ratio * advantages
    clipped = clipped_ratio * advantages
    return -torch.min(unclipped, clipped).mean()


def ppo_update(actor, critic, optimizer, states, actions, old_log_probs, advantages, returns,
               epochs: int = 4, eps: float = 0.2) -> None:
    """Learn from one batch of games `epochs` times.

    actor(states) must return a torch Categorical over the actions; critic(states) one guess
    per state. old_log_probs, advantages and returns are fixed numbers from when the games
    were played.
    """
    for _ in range(epochs):
        dist = actor(states)
        new_log_probs = dist.log_prob(actions)
        new_values = critic(states).squeeze(-1)

        actor_loss = clipped_policy_loss(new_log_probs, old_log_probs, advantages, eps)
        critic_loss = F.mse_loss(new_values, returns)

        loss = actor_loss + 0.5 * critic_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
