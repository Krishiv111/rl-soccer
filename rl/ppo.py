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
               epochs: int = 4, eps: float = 0.2, minibatch_size: int = 512,
               entropy_coef: float = 0.01) -> dict:
    """Learn from one batch of games `epochs` times.

    actor(states) must return a torch Categorical over the actions; critic(states) one guess
    per state. old_log_probs, advantages and returns are fixed numbers from when the games
    were played. Returns the average of each loss part, for logging.
    """
    # grade scaling: average 0, spread 1, so the step size doesn't depend on the reward's size
    if len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    totals = {"actor": 0.0, "critic": 0.0, "entropy": 0.0}
    updates = 0
    for _ in range(epochs):
        order = torch.randperm(len(states))            # reshuffle every pass
        for start in range(0, len(states), minibatch_size):
            i = order[start:start + minibatch_size]    # one small chunk
            dist = actor(states[i])
            new_log_probs = dist.log_prob(actions[i])
            new_values = critic(states[i]).squeeze(-1)

            actor_loss = clipped_policy_loss(new_log_probs, old_log_probs[i], advantages[i], eps)
            critic_loss = F.mse_loss(new_values, returns[i])
            entropy = dist.entropy().mean()            # randomness bonus: subtracted, so rewarded

            loss = actor_loss + 0.5 * critic_loss - entropy_coef * entropy
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], 0.5)
            optimizer.step()

            totals["actor"] += actor_loss.item()
            totals["critic"] += critic_loss.item()
            totals["entropy"] += entropy.item()
            updates += 1
    return {k: v / updates for k, v in totals.items()}
