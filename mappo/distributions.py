"""The joint action distribution: 4 masked categorical heads and a Beta kick power
(docs/mappo_plan.md §5.2).

    log pi(u | o) = sum_h w_h log pi_h(u_h | o) + k w_p log Beta(p)

k = 1 when the ball head chose a kick (1-7), else 0: power counts only when a
kick is pressed. w are the per-head "executed" weights (bug A1; all ones when
off). A head with a single legal choice has log-probability 0 and entropy 0.

Per-head log-probabilities are stored at rollout time *unweighted*; the update
applies the same stored weights to old and new, so the first ratio is exactly 1
(bug A2).
"""

from __future__ import annotations

import torch
from torch.distributions import Beta

HEADS = ("move", "speed", "ball", "defend")
SIZES = {"move": 17, "speed": 3, "ball": 8, "defend": 5}
ALL_HEADS = HEADS + ("power",)
POWER_EPS = 1e-4
NEG = -1e9


class ActionDist:
    def __init__(self, logits: dict[str, torch.Tensor], masks: dict[str, torch.Tensor],
                 alpha: torch.Tensor, beta: torch.Tensor):
        self.logp = {}
        for h in HEADS:
            m = masks[h].bool()
            # Always keep choice 0 legal so a fully masked row can't produce NaN.
            m = m.clone()
            m[..., 0] |= ~m.any(-1)
            self.logp[h] = torch.log_softmax(logits[h].masked_fill(~m, NEG), dim=-1)
        self.masks = masks
        self.power = Beta(alpha, beta)

    def sample(self) -> dict[str, torch.Tensor]:
        out = {h: torch.multinomial(self.logp[h].exp().reshape(-1, SIZES[h]), 1).reshape(
            self.logp[h].shape[:-1]) for h in HEADS}
        out["power"] = self.power.sample().clamp(POWER_EPS, 1 - POWER_EPS)
        return out

    def mode(self) -> dict[str, torch.Tensor]:
        out = {h: self.logp[h].argmax(-1) for h in HEADS}
        out["power"] = (self.power.concentration1 / (self.power.concentration1 + self.power.concentration0)
                        ).clamp(POWER_EPS, 1 - POWER_EPS)
        return out

    def head_log_probs(self, actions: dict[str, torch.Tensor]) -> torch.Tensor:
        """[..., 5] unweighted log-probabilities: move, speed, ball, defend, power."""
        cols = [self.logp[h].gather(-1, actions[h].long().unsqueeze(-1)).squeeze(-1) for h in HEADS]
        power = actions["power"].clamp(POWER_EPS, 1 - POWER_EPS)
        cols.append(self.power.log_prob(power))
        return torch.stack(cols, dim=-1)

    def head_entropies(self) -> torch.Tensor:
        """[..., 5] entropies: categorical heads over legal choices, then the Beta."""
        cols = [-(self.logp[h].exp() * self.logp[h]).sum(-1) for h in HEADS]
        cols.append(self.power.entropy())
        return torch.stack(cols, dim=-1)


def kl_heads(ref: ActionDist, new: ActionDist) -> torch.Tensor:
    """[..., 4] KL(ref || new) per categorical head over the legal choices (ppo.kl_ref)."""
    cols = []
    for h in HEADS:
        legal = ref.logp[h] > NEG / 2
        p = ref.logp[h].exp()
        cols.append(torch.where(legal, p * (ref.logp[h] - new.logp[h]), torch.zeros_like(p)).sum(-1))
    return torch.stack(cols, dim=-1)


def kick_indicator(ball_action: torch.Tensor) -> torch.Tensor:
    return ((ball_action >= 1) & (ball_action <= 7)).float()


def head_weights(ball_action: torch.Tensor, executed: torch.Tensor | None) -> torch.Tensor:
    """[..., 5] weights for the joint log-probability: executed flags (or ones),
    with the power column also multiplied by the kick indicator."""
    if executed is None:
        w = torch.ones(ball_action.shape + (5,), device=ball_action.device)
    else:
        w = executed.float().clone()
    w[..., 4] = w[..., 4] * kick_indicator(ball_action)
    return w


def joint(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (values * weights).sum(-1)
