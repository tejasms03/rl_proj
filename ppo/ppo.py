"""The PPO update.

    algo = PPO(policy, PPOConfig(lr=3e-4))
    buffer.compute(last_value, algo.cfg.gamma, algo.cfg.gae_lambda)
    stats = algo.update(buffer)

Per minibatch:
    ratio    = exp(new log-prob - old log-prob)            how much more likely the choice is now
    policy   = -mean(min(ratio * A, clip(ratio, 1 +- clip) * A))   the "only change a little" rule
    value    = 0.5 * mean((V - return)^2)                  (optionally clipped like the policy)
    entropy  = mean(entropy)                               keeps it trying new things
    loss     = policy + vf_coef * value - ent_coef * entropy

Steps marked invalid (the env overrode the choice) are left out of the policy and
entropy terms; absent slots are left out of everything.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
import torch.nn as nn

from ppo.policy import evaluate


@dataclasses.dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    epochs: int = 4
    minibatches: int = 4
    max_grad_norm: float = 0.5
    clip_value: bool = False
    target_kl: float | None = 0.03   # stop this update's epochs early if the policy moved more
    norm_adv: bool = True
    anneal_lr_updates: int | None = None  # linearly lower lr to 0 over this many updates
    device: str = "cpu"


def _wmean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (x * w).sum() / w.sum().clamp_min(1.0)


class PPO:
    def __init__(self, policy: nn.Module, cfg: PPOConfig | None = None):
        self.policy, self.cfg = policy, cfg or PPOConfig()
        self.policy.to(self.cfg.device)
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.lr, eps=1e-5)
        self.updates = 0

    def state_dict(self) -> dict:
        return {"opt": self.opt.state_dict(), "updates": self.updates,
                "cfg": dataclasses.asdict(self.cfg)}

    def load_state_dict(self, state: dict):
        self.opt.load_state_dict(state["opt"])
        self.updates = state["updates"]

    def update(self, buffer) -> dict[str, float]:
        cfg = self.cfg
        if cfg.anneal_lr_updates:
            frac = max(0.0, 1.0 - self.updates / cfg.anneal_lr_updates)
            for g in self.opt.param_groups:
                g["lr"] = cfg.lr * frac
        d = buffer.tensors(cfg.device)
        valid = d["valid"].float() * d["value_valid"].float()
        vvalid = d["value_valid"].float()
        adv = d["advantages"]
        if cfg.norm_adv:
            m = _wmean(adv, valid)
            s = torch.sqrt(_wmean((adv - m) ** 2, valid)).clamp_min(1e-8)
            adv = (adv - m) / s

        n = adv.shape[0]
        mb = max(1, n // cfg.minibatches)
        stats = {"pg_loss": [], "v_loss": [], "entropy": [], "approx_kl": [], "clipfrac": []}
        stopped_early = False
        for _ in range(cfg.epochs):
            perm = torch.randperm(n, device=cfg.device)
            for start in range(0, n, mb):
                idx = perm[start:start + mb]
                w, vw = valid[idx], vvalid[idx]
                if w.sum() == 0 and vw.sum() == 0:
                    continue
                actions = {k: v[idx] for k, v in d["actions"].items()}
                masks = {k: v[idx] for k, v in d["masks"].items()}
                critic = None if d["critic"] is None else d["critic"][idx]
                logp, ent, value = evaluate(self.policy, d["actor"][idx], critic, masks, actions)

                logratio = logp - d["logp"][idx]
                ratio = logratio.exp()
                a = adv[idx]
                pg = -_wmean(torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a), w)

                ret = d["returns"][idx]
                if cfg.clip_value:
                    old = d["value"][idx]
                    v_clip = old + (value - old).clamp(-cfg.clip, cfg.clip)
                    v_loss = 0.5 * _wmean(torch.max((value - ret) ** 2, (v_clip - ret) ** 2), vw)
                else:
                    v_loss = 0.5 * _wmean((value - ret) ** 2, vw)
                entropy = _wmean(ent, w)
                loss = pg + cfg.vf_coef * v_loss - cfg.ent_coef * entropy

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.opt.step()

                with torch.no_grad():
                    kl = _wmean((ratio - 1) - logratio, w)
                    clipfrac = _wmean(((ratio - 1).abs() > cfg.clip).float(), w)
                for k, v in (("pg_loss", pg), ("v_loss", v_loss), ("entropy", entropy),
                             ("approx_kl", kl), ("clipfrac", clipfrac)):
                    stats[k].append(float(v.detach()))
            if cfg.target_kl is not None and stats["approx_kl"] and \
                    np.mean(stats["approx_kl"][-cfg.minibatches:]) > cfg.target_kl:
                stopped_early = True
                break

        self.updates += 1
        out = {k: float(np.mean(v)) if v else float("nan") for k, v in stats.items()}
        T = buffer.t
        y, pred = buffer.returns.reshape(-1), buffer.value[:T].reshape(-1)
        keep = buffer.value_valid[:T].reshape(-1)
        var = np.var(y[keep]) if keep.any() else 0.0
        out["explained_variance"] = float(1 - np.var(y[keep] - pred[keep]) / var) if var > 0 else float("nan")
        out["valid_frac"] = float(buffer.valid[:T].mean())
        out["lr"] = float(self.opt.param_groups[0]["lr"])
        out["stopped_early"] = float(stopped_early)
        return out
