"""The joint action distribution: 4 masked categorical heads and a Beta kick power
(docs/mappo_plan.md §5.2).

Power is one Beta (alpha, beta [...]) shared by every kick, or with model.power_per_kick one
Beta per kick type (alpha, beta [..., 7], pair k - 1 for ball choice k = 1..7, the order of
actions.BALL[1:]). The pair used is the one for the ball choice of that step: sampling and the
mode use the ball choice just drawn, log-probabilities and entropies the stored ball action.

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
SIZES = {"move": 17, "speed": 3, "ball": 8, "defend": 5, "defer": 2}
ALL_HEADS = HEADS + ("power",)
DEFER_HEADS = HEADS + ("defer",)   # model.defer_head (moment policies): 1 = the game's AI plays this step


def cat_heads(logits_or_masks: dict) -> tuple:
    """The categorical heads in play: HEADS, plus "defer" when the actor has it."""
    return DEFER_HEADS if "defer" in logits_or_masks else HEADS


def head_names(defer: bool) -> tuple:
    """Columns of per-head log-probabilities / entropies / executed flags: categorical heads, then power."""
    return (DEFER_HEADS if defer else HEADS) + ("power",)
KICKS = 7                    # ball choices 1..7 (actions.BALL[1:]): one power pair each when per kick
POWER_EPS = 1e-4
NEG = -1e9


class ActionDist:
    def __init__(self, logits: dict[str, torch.Tensor], masks: dict[str, torch.Tensor],
                 alpha: torch.Tensor, beta: torch.Tensor):
        self.logp = {}
        self.heads = cat_heads(logits)
        for h in self.heads:
            m = masks[h].bool()
            # Always keep choice 0 legal so a fully masked row can't produce NaN.
            m = m.clone()
            m[..., 0] |= ~m.any(-1)
            self.logp[h] = torch.log_softmax(logits[h].masked_fill(~m, NEG), dim=-1)
        self.masks = masks
        # One pair per kick type when alpha has the ball logits' rank ([..., 7] vs [...]).
        self.per_kick = alpha.dim() == logits["ball"].dim()
        if self.per_kick:
            assert alpha.shape[-1] == KICKS, alpha.shape
        self.alpha, self.beta = alpha, beta
        self.power = None if self.per_kick else Beta(alpha, beta)

    def power_dist(self, ball: torch.Tensor | None) -> Beta:
        """The Beta used with ball choice `ball` (ignored when power is shared). Ball "none"
        picks pair 0; its power never counts (kick indicator 0)."""
        if not self.per_kick:
            return self.power
        k = (ball.long() - 1).clamp(0, KICKS - 1).unsqueeze(-1)
        return Beta(self.alpha.gather(-1, k).squeeze(-1), self.beta.gather(-1, k).squeeze(-1))

    def power_means(self) -> torch.Tensor:
        """[..., 7] Beta means per kick type, or [..., 1] when shared."""
        m = self.alpha / (self.alpha + self.beta)
        return m if self.per_kick else m.unsqueeze(-1)

    def sample(self) -> dict[str, torch.Tensor]:
        out = {h: torch.multinomial(self.logp[h].exp().reshape(-1, SIZES[h]), 1).reshape(
            self.logp[h].shape[:-1]) for h in self.heads}
        out["power"] = self.power_dist(out["ball"]).sample().clamp(POWER_EPS, 1 - POWER_EPS)
        return out

    def mode(self) -> dict[str, torch.Tensor]:
        out = {h: self.logp[h].argmax(-1) for h in self.heads}
        p = self.power_dist(out["ball"])
        out["power"] = (p.concentration1 / (p.concentration1 + p.concentration0)).clamp(POWER_EPS, 1 - POWER_EPS)
        return out

    def head_log_probs(self, actions: dict[str, torch.Tensor]) -> torch.Tensor:
        """[..., 5] unweighted log-probabilities: move, speed, ball, defend, (defer,) power (the
        pair of the stored ball action). Power is always the last column."""
        cols = [self.logp[h].gather(-1, actions[h].long().unsqueeze(-1)).squeeze(-1) for h in self.heads]
        power = actions["power"].clamp(POWER_EPS, 1 - POWER_EPS)
        cols.append(self.power_dist(actions["ball"]).log_prob(power))
        return torch.stack(cols, dim=-1)

    def head_entropies(self, ball: torch.Tensor | None = None) -> torch.Tensor:
        """[..., 5] entropies: categorical heads over legal choices (and defer), then the Beta (per
        kick: the pair of `ball`, the stored ball action; without it, the mean over the 7 pairs)."""
        cols = [-(self.logp[h].exp() * self.logp[h]).sum(-1) for h in self.heads]
        if self.per_kick and ball is None:
            cols.append(Beta(self.alpha, self.beta).entropy().mean(-1))
        else:
            cols.append(self.power_dist(ball).entropy())
        return torch.stack(cols, dim=-1)


def kick_indicator(ball_action: torch.Tensor) -> torch.Tensor:
    return ((ball_action >= 1) & (ball_action <= 7)).float()


def head_weights(ball_action: torch.Tensor, executed: torch.Tensor | None, n: int = 5) -> torch.Tensor:
    """[..., n] weights for the joint log-probability: executed flags (or ones), with the power
    column (the last) also multiplied by the kick indicator. n = 6 with the defer head."""
    if executed is None:
        w = torch.ones(ball_action.shape + (n,), device=ball_action.device)
    else:
        w = executed.float().clone()
    w[..., -1] = w[..., -1] * kick_indicator(ball_action)
    return w


def joint(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (values * weights).sum(-1)
