"""What PPO expects from a network, and two ready networks.

The contract (docs: ppo/README.md):

    logits, power, value = policy(actor_obs, critic_obs)

    actor_obs   float32[B, 960]          one row per player (the env's obs["actor"])
    critic_obs  float32[B, C] or None    extra input for the critic (e.g. the 2016-number match state)
    logits      {"move": [B,17], "speed": [B,3], "ball": [B,8], "defend": [B,5]}   raw scores, no softmax
    power       float32[B, 2] or None    Beta(a, b) numbers, both > 1 (softplus(x) + 1)
    value       float32[B]               the critic's guess

PPO applies the env's masks to the logits before the softmax; the network never
sees them. Any nn.Module with that forward works. A network that returns a
tuple instead (Bernard's KeeperNet: `(move, speed, ball, defend, power), value`)
is wrapped with TupleNet.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ppo.distributions import ActionDist

HEADS = ("move", "speed", "ball", "defend")
HEAD_SIZES = {"move": 17, "speed": 3, "ball": 8, "defend": 5}


def _layer(n_in: int, n_out: int, gain: float = np.sqrt(2)) -> nn.Linear:
    layer = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def _mlp(n_in: int, hidden: tuple[int, ...]) -> tuple[nn.Sequential, int]:
    layers, width = [], n_in
    for h in hidden:
        layers += [_layer(width, h), nn.Tanh()]
        width = h
    return nn.Sequential(*layers), width


class MLPActorCritic(nn.Module):
    """A plain actor and a separate critic.

    head_sizes: e.g. HEAD_SIZES for football, {"move": 2} for CartPole.
    power: add the kick-power slider.
    critic_dim: size of critic_obs. 0 = the critic reads actor_obs only. Otherwise it
        reads critic_obs concatenated with actor_obs (so each player's value is his own,
        while seeing the whole match: one guess per player, MAPPO style).
    """

    def __init__(self, obs_dim: int, head_sizes: dict[str, int] | None = None, power: bool = True,
                 critic_dim: int = 0, hidden: tuple[int, ...] = (256, 256),
                 critic_hidden: tuple[int, ...] | None = None):
        super().__init__()
        head_sizes = dict(HEAD_SIZES if head_sizes is None else head_sizes)
        self.head_sizes, self.critic_dim = head_sizes, critic_dim
        self.trunk, width = _mlp(obs_dim, hidden)
        # Small last layers: the first choices are close to uniform (PPO's usual start).
        self.heads = nn.ModuleDict({k: _layer(width, n, gain=0.01) for k, n in head_sizes.items()})
        self.power = _layer(width, 2, gain=0.01) if power else None
        self.critic_trunk, cw = _mlp(obs_dim + critic_dim, critic_hidden or hidden)
        self.value_head = _layer(cw, 1, gain=1.0)

    def forward(self, actor_obs: torch.Tensor, critic_obs: torch.Tensor | None = None):
        h = self.trunk(actor_obs)
        logits = {k: head(h) for k, head in self.heads.items()}
        power = None if self.power is None else F.softplus(self.power(h)) + 1.0
        c_in = actor_obs if self.critic_dim == 0 else torch.cat([critic_obs, actor_obs], dim=-1)
        value = self.value_head(self.critic_trunk(c_in)).squeeze(-1)
        return logits, power, value


class TupleNet(nn.Module):
    """Wraps a network whose forward is `(head_1, ..., head_k, [power]), value = net(actor_obs)`,
    like Bernard's KeeperNet: heads in HEADS order, power = 2 Beta numbers > 1, value [B] or [B, 1]."""

    def __init__(self, net: nn.Module, heads: tuple[str, ...] = HEADS, power: bool = True):
        super().__init__()
        self.net, self.head_names, self.has_power = net, tuple(heads), power

    def forward(self, actor_obs: torch.Tensor, critic_obs: torch.Tensor | None = None):
        outs, value = self.net(actor_obs)
        outs = list(outs)
        power = outs.pop() if self.has_power else None
        logits = dict(zip(self.head_names, outs))
        return logits, power, value.reshape(actor_obs.shape[0])


def _masks_tensor(masks, device):
    if masks is None:
        return None
    return {k: torch.as_tensor(v, device=device, dtype=torch.bool) for k, v in masks.items()}


@torch.no_grad()
def act(policy: nn.Module, actor_obs, critic_obs=None, masks=None, deterministic: bool = False,
        device: str | torch.device = "cpu"):
    """Choices for a batch of players. numpy in, numpy out:
    (actions {head: int64[B], "power": float32[B]}, logp float32[B], value float32[B])."""
    x = torch.as_tensor(actor_obs, dtype=torch.float32, device=device)
    c = None if critic_obs is None else torch.as_tensor(critic_obs, dtype=torch.float32, device=device)
    logits, power, value = policy(x, c)
    dist = ActionDist(logits, _masks_tensor(masks, device), power)
    actions = dist.mode() if deterministic else dist.sample()
    logp = dist.log_prob(actions)
    return ({k: v.cpu().numpy() for k, v in actions.items()}, logp.cpu().numpy(),
            value.cpu().numpy())


def evaluate(policy: nn.Module, actor_obs: torch.Tensor, critic_obs: torch.Tensor | None,
             masks: dict[str, torch.Tensor] | None, actions: dict[str, torch.Tensor]):
    """Torch in, torch out, with gradients: (log_prob [B], entropy [B], value [B])."""
    logits, power, value = policy(actor_obs, critic_obs)
    dist = ActionDist(logits, masks, power)
    return dist.log_prob(actions), dist.entropy(actions), value
