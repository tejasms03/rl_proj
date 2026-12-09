"""The MAPPO update (docs/mappo_plan.md §5.5).

    L_actor  = -mean_M min(rho A, clip(rho, 1-eps, 1+eps) A) - c_H mean_M H
    L_critic =  mean_MV max(l(V - R), l(clip(V, V_old - eps, V_old + eps) - R))

M = actor-loss rows (present, trained, not overridden, alive); M_V = critic
rows (present, trained). rho uses the joint log-probability with the stored
per-head "executed" weights and the kick indicator (bugs A1, A2). Advantages
are normalised over M only (bug C2). Value targets update ValueNorm first, then
are normalised; old values are re-normalised with the current statistics (C1).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from mappo.distributions import HEADS, ActionDist, head_weights, joint

HEAD_NAMES = HEADS + ("power",)   # without the defer head; buf.head_names is what a run uses


def to_t(x, device, dtype=None):
    t = torch.from_numpy(np.ascontiguousarray(x)).to(device)
    return t if dtype is None else t.to(dtype)


def huber(x: torch.Tensor, delta: float) -> torch.Tensor:
    a = x.abs()
    return torch.where(a <= delta, 0.5 * x ** 2, delta * (a - 0.5 * delta))


def explained_variance(pred: np.ndarray, target: np.ndarray) -> float:
    var = np.var(target)
    return float("nan") if var < 1e-12 else float(1.0 - np.var(target - pred) / var)


class PPO:
    def __init__(self, actor: nn.Module, critic: nn.Module, value_norm, cfg, device):
        self.actor, self.critic, self.vn, self.cfg, self.device = actor, critic, value_norm, cfg, device
        self.opt_actor = torch.optim.Adam(actor.parameters(), lr=cfg.lr_actor, eps=cfg.adam_eps)
        self.opt_critic = torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic, eps=cfg.adam_eps)
        self.entropy_ball = cfg.entropy_ball   # current coefficient (the runner fades it)

    def set_entropy_ball_fraction(self, frac: float) -> None:
        self.entropy_ball = self.cfg.entropy_ball * max(0.0, frac)

    def set_lr_fraction(self, frac: float) -> None:
        for opt, lr in ((self.opt_actor, self.cfg.lr_actor), (self.opt_critic, self.cfg.lr_critic)):
            for g in opt.param_groups:
                g["lr"] = lr * frac

    def _batch(self, buf, idx, rows):
        """Tensors for flat rows idx (into the [T, E, 11] grid)."""
        t, e, i = rows[0][idx], rows[1][idx], rows[2][idx]
        d = self.device
        out = {
            "actor": to_t(buf.actor[t, e, i], d),
            "state": to_t(buf.state[t, e], d),
            "slot": to_t(i, d),
            "masks": {h: to_t(buf.masks[h][t, e, i], d) for h in buf.heads},
            "actions": {h: to_t(buf.actions[h][t, e, i], d) for h in buf.head_names},
            "logp_old": to_t(buf.logp[t, e, i], d),
            "executed": to_t(buf.executed[t, e, i], d) if self.cfg.use_executed else None,
            "alive": to_t(buf.alive[t, e, i], d),
        }
        return out

    def update(self, buf, adv: np.ndarray, returns: np.ndarray) -> dict:
        cfg, d = self.cfg, self.device
        critic_rows = buf.present & buf.trained
        actor_rows = critic_rows & ~buf.overridden & buf.alive
        rows = np.nonzero(critic_rows)
        in_actor = actor_rows[rows]
        A = adv[rows].astype(np.float32)
        if cfg.adv_norm and in_actor.any():
            mu, sd = A[in_actor].mean(), A[in_actor].std()
            A = (A - mu) / (sd + 1e-8)
        R = torch.from_numpy(returns[rows].astype(np.float32)).to(d)
        self.vn.update(R)
        R_norm = self.vn.normalize(R)
        V_old = self.vn.normalize(torch.from_numpy(buf.values[rows].astype(np.float32)).to(d))
        A_t = torch.from_numpy(A).to(d)
        actor_mask = torch.from_numpy(in_actor).to(d)

        n = len(A)
        stats = {k: [] for k in ("actor_loss", "critic_loss", "approx_kl", "clip_frac",
                                 "grad_actor", "grad_critic")}
        names = buf.head_names
        ent = {h: [] for h in names}
        ent_kicks: list[float] = []   # ball head where a kick is allowed (entropy_ball's term)
        first = None
        for epoch in range(cfg.epochs):
            perm = np.random.permutation(n)
            for chunk in np.array_split(perm, max(1, cfg.minibatches)):
                if len(chunk) == 0:
                    continue
                b = self._batch(buf, chunk, rows)
                ci = torch.from_numpy(chunk).to(d)
                am = actor_mask[ci]
                logits, alpha, beta = self.actor(b["actor"])
                dist = ActionDist(logits, b["masks"], alpha, beta)
                w = head_weights(b["actions"]["ball"], b["executed"], len(names))
                logp_new = dist.head_log_probs(b["actions"])
                logratio = joint(logp_new - b["logp_old"], w)
                ratio = torch.exp(logratio)
                adv_b = A_t[ci]
                s1, s2 = ratio * adv_b, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv_b
                H_raw = dist.head_entropies(b["actions"]["ball"])   # power: the stored kick's pair
                H = H_raw * w
                m = am.float()
                denom = m.sum().clamp(min=1.0)
                pg = -(torch.min(s1, s2) * m).sum() / denom
                ent_cat = (H[..., :-1].sum(-1) * m).sum() / denom
                ent_pow = (H[..., -1] * m).sum() / denom
                actor_loss = pg - cfg.entropy * ent_cat - cfg.power_entropy * ent_pow
                # Ball-head bonus where a kick is allowed. Summed over those rows but divided by
                # all rows (like pg): dividing by the kick rows alone made 0.05 act like ~0.24
                # (they are ~20% of rows) and drove the ball head to uniform (run 20261202_222231).
                kick_ok = (b["masks"]["ball"].sum(-1) > 1).float() * m
                ent_kick = (H[..., 2] * kick_ok).sum() / kick_ok.sum().clamp(min=1.0)  # logged
                if self.entropy_ball:
                    actor_loss = actor_loss - self.entropy_ball * (H[..., 2] * kick_ok).sum() / denom
                if am.any():
                    self.opt_actor.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    ga = nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
                    self.opt_actor.step()
                    stats["grad_actor"].append(float(ga))

                v = self.critic(b["state"], b["actor"][:, -960:], b["slot"], b["alive"])
                target, v_old = R_norm[ci], V_old[ci]
                loss_fn = (lambda x: huber(x, cfg.huber_delta)) if cfg.huber else (lambda x: 0.5 * x ** 2)
                vl = loss_fn(v - target)
                if cfg.value_clip:
                    v_clip = v_old + torch.clamp(v - v_old, -cfg.clip, cfg.clip)
                    vl = torch.max(vl, loss_fn(v_clip - target))
                critic_loss = vl.mean()
                self.opt_critic.zero_grad(set_to_none=True)
                critic_loss.backward()
                gc = nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                self.opt_critic.step()

                with torch.no_grad():
                    lr_m = logratio[am]
                    kl = float(((torch.exp(lr_m) - 1) - lr_m).mean()) if lr_m.numel() else 0.0
                    cf = float(((ratio[am] - 1).abs() > cfg.clip).float().mean()) if lr_m.numel() else 0.0
                    if first is None:
                        first = {"first_ratio_dev": float((ratio[am] - 1).abs().max()) if lr_m.numel() else 0.0,
                                 "first_kl": kl}
                    for k_, h in enumerate(names):
                        ent[h].append(float((H_raw[..., k_] * m).sum() / denom))
                    if kick_ok.any():
                        ent_kicks.append(float(ent_kick))
                stats["actor_loss"].append(float(actor_loss.detach()))
                stats["critic_loss"].append(float(critic_loss.detach()))
                stats["approx_kl"].append(kl)
                stats["clip_frac"].append(cf)
                stats["grad_critic"].append(float(gc))

        with torch.no_grad():
            pred = self.vn.denormalize(V_old).cpu().numpy()
        out = {k: float(np.mean(v)) if v else float("nan") for k, v in stats.items()}
        out.update({f"entropy_{h}": float(np.mean(v)) if v else float("nan") for h, v in ent.items()})
        out["entropy_ball_kickable"] = float(np.mean(ent_kicks)) if ent_kicks else float("nan")
        out["entropy_ball_coef"] = float(self.entropy_ball)
        out.update(first or {})
        out["explained_variance"] = explained_variance(pred, returns[rows])
        mean, var = self.vn.mean_var() if hasattr(self.vn, "mean_var") else (torch.zeros(()), torch.ones(()))
        out["value_norm_mean"], out["value_norm_std"] = float(mean), float(var.sqrt())
        out["actor_rows"], out["critic_rows"] = int(in_actor.sum()), int(n)
        out["executed_share"] = {h: float(buf.executed[..., k][actor_rows].mean()) if actor_rows.any() else float("nan")
                                 for k, h in enumerate(names)}
        return out
