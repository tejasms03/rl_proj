"""The choice maker: masked pick-one heads plus an optional kick-power slider.

A network gives raw scores (logits) per head and, optionally, two Beta numbers
for kick power. ActionDist applies the masks (a blocked option gets a score so
low its probability is exactly 0), samples, and scores choices for PPO:

    dist = ActionDist({"move": logits_move, "ball": logits_ball, ...},
                      masks={"move": bool_move, ...}, power=beta_ab)
    actions = dist.sample()            # {"move": LongTensor[B], ..., "power": FloatTensor[B]}
    logp = dist.log_prob(actions)      # FloatTensor[B], sum over heads
    ent = dist.entropy()               # FloatTensor[B]

Kick power only counts (in log_prob and entropy) on rows where the player
actually kicks: by default where the "ball" head is not 0 (none). A head with
no "ball" counts power on every row.
"""

from __future__ import annotations

import torch
from torch.distributions import Beta, Categorical

# A blocked option's score. Not -inf: -inf makes the entropy NaN (0 * -inf).
# exp(-1e8) is exactly 0 in float32, so a blocked option is never sampled.
BLOCKED = -1e8
POWER_EPS = 1e-4  # keep kick power inside (0, 1) so its log-probability stays finite


def kick_mask(actions: dict[str, torch.Tensor]) -> torch.Tensor | None:
    """True where the chosen ball action is a kick (ball head != 0)."""
    if "ball" not in actions:
        return None
    return actions["ball"] != 0


class ActionDist:
    def __init__(self, logits: dict[str, torch.Tensor], masks: dict[str, torch.Tensor] | None = None,
                 power: torch.Tensor | None = None):
        self.heads = list(logits)
        self.cats: dict[str, Categorical] = {}
        for name, scores in logits.items():
            if masks is not None and name in masks:
                allowed = masks[name].to(torch.bool)
                # A row with nothing allowed would have no valid choice: allow option 0 there
                # (the env sends 0 for anything it can't use).
                empty = ~allowed.any(dim=-1, keepdim=True)
                if empty.any():
                    allowed = allowed.clone()
                    allowed[..., :1] |= empty
                scores = scores.masked_fill(~allowed, BLOCKED)
            self.cats[name] = Categorical(logits=scores)
        self.beta = None if power is None else Beta(power[..., 0], power[..., 1])

    def sample(self) -> dict[str, torch.Tensor]:
        out = {name: c.sample() for name, c in self.cats.items()}
        if self.beta is not None:
            out["power"] = self.beta.sample().clamp(POWER_EPS, 1 - POWER_EPS)
        return out

    def mode(self) -> dict[str, torch.Tensor]:
        """Most likely choice per head (for evaluation and clips)."""
        out = {name: c.probs.argmax(dim=-1) for name, c in self.cats.items()}
        if self.beta is not None:
            a, b = self.beta.concentration1, self.beta.concentration0
            out["power"] = ((a - 1) / (a + b - 2)).clamp(POWER_EPS, 1 - POWER_EPS)  # a, b > 1
        return out

    def _power_weight(self, actions) -> torch.Tensor | None:
        kicks = kick_mask(actions)
        return None if kicks is None else kicks.to(torch.float32)

    def log_prob(self, actions: dict[str, torch.Tensor]) -> torch.Tensor:
        total = sum(c.log_prob(actions[name]) for name, c in self.cats.items())
        if self.beta is not None:
            lp = self.beta.log_prob(actions["power"].clamp(POWER_EPS, 1 - POWER_EPS))
            w = self._power_weight(actions)
            total = total + (lp if w is None else lp * w)
        return total

    def entropy(self, actions: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        """Sum of the heads' entropies. Kick power's entropy counts only where the
        given actions kick (or everywhere if no actions are given)."""
        total = sum(c.entropy() for c in self.cats.values())
        if self.beta is not None:
            ent = self.beta.entropy()
            w = None if actions is None else self._power_weight(actions)
            total = total + (ent if w is None else ent * w)
        return total
