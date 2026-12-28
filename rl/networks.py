"""The two small neural networks PPO trains: the player (actor) and the coach (critic)."""
from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical


def _mlp(n_in: int, n_out: int, hidden: int, out_scale: float) -> nn.Sequential:
    """Two hidden layers. A small out_scale starts the outputs near zero."""
    net = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                        nn.Linear(hidden, n_out))
    for layer, gain in zip((net[0], net[2], net[4]), (2 ** 0.5, 2 ** 0.5, out_scale)):
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.zeros_(layer.bias)
    return net


class Actor(nn.Module):
    """What the player sees -> one preference per action -> softmax. The theta table, grown up."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = _mlp(obs_dim, n_actions, hidden, 0.01)  # starts close to a fair spinner

    def forward(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.net(obs))


class Critic(nn.Module):
    """What the player sees -> one guess of how it usually goes from here."""

    def __init__(self, obs_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = _mlp(obs_dim, 1, hidden, 1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)
