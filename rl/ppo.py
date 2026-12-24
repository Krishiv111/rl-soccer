"""PPO: proximal policy optimization (Schulman et al. 2017, arXiv 1707.06347).

Tests: uv run pytest tests/test_ppo.py

PPO is the loop you know (play, grade with GAE, nudge the policy, repeat) plus one idea:
it learns from each batch of games several times, so it caps how far any action's chance
may move in one batch. That cap is the clip, and it lives in the loss below.
"""
from __future__ import annotations

import torch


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
    raise NotImplementedError
