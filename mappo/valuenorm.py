"""Running mean / variance of value targets (paper §5.1, the reference code's ValueNorm).

Targets update the statistics first, then are normalised; the critic predicts
normalised values; GAE uses denormalised ones (bug C1).
"""

from __future__ import annotations

import torch
from torch import nn


class ValueNorm(nn.Module):
    def __init__(self, beta: float = 0.99999, epsilon: float = 1e-5, var_floor: float = 1e-2):
        super().__init__()
        self.beta, self.epsilon, self.var_floor = beta, epsilon, var_floor
        self.register_buffer("running_mean", torch.zeros(()))
        self.register_buffer("running_mean_sq", torch.zeros(()))
        self.register_buffer("debiasing_term", torch.zeros(()))

    def mean_var(self) -> tuple[torch.Tensor, torch.Tensor]:
        debias = self.debiasing_term.clamp(min=self.epsilon)
        mean = self.running_mean / debias
        mean_sq = self.running_mean_sq / debias
        return mean, (mean_sq - mean ** 2).clamp(min=self.var_floor)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.detach().reshape(-1).to(self.running_mean)
        if x.numel() == 0:
            return
        w = self.beta
        self.running_mean.mul_(w).add_(x.mean() * (1 - w))
        self.running_mean_sq.mul_(w).add_((x ** 2).mean() * (1 - w))
        self.debiasing_term.mul_(w).add_(1 - w)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean, var = self.mean_var()
        return (x - mean) / torch.sqrt(var)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        mean, var = self.mean_var()
        return x * torch.sqrt(var) + mean


class Identity(nn.Module):
    """value_norm off: same interface, no scaling."""

    def update(self, x) -> None:  # noqa: D401
        return None

    def normalize(self, x):
        return x

    def denormalize(self, x):
        return x
