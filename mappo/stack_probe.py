"""Offline probe: is the copy's input the bottleneck? Retrain on saved beta = 1 rows with more input.

    python -m mappo.stack_probe --data runs/dagger/11v11_thr_s0/data/iter0.npz \\
        --variants k1 k1p k4 k4p --epochs 10 --out runs/dagger/stack_probe

Every outfield row of a beta = 1 match is saved with (match, slot, step), so the input the
actor would have had with `stack_frames` k, and the player's own previous action, can be
rebuilt without playing:
  kN   the last N actor rows, oldest first (runner.FrameStack order); where an earlier step
       is missing (match start, set pieces) the oldest one there is repeated, as at a reset;
  ...p plus the previous step's labels (move, speed, ball, defend one-hot where valid, and a
       'there was a previous step' bit) fed into the own-player encoder. At beta = 1 that is
       the AI's own previous command; at play time it would be the student's own action.
Each variant is a fresh actor (run 2's sizes), trained with dagger.py's loss (kick labels
x --kick-weight), split by match id % 8 as there (6 calibration: epoch choice; 7 test).
Reported on the test matches: move top-1 (and within one sector) overall, near their ball
carrier (dagger.near_carrier on the newest row) and on rows where the AI's move label
changed from the previous step, plus the 'repeat the previous label' predictor on the
same rows. The engine and the running training are not touched.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mappo import config as C
from mappo import dagger as dg
from mappo.distributions import ActionDist
from mappo.model import OWN_SIZE, ROW, Actor, mlp, split_actor

HEADS = dg.HEADS
SIZES = {"move": 17, "speed": 3, "ball": 8, "defend": 5}
P_DIM = 1 + sum(SIZES.values())                     # 34


def prev_index(match, slot, step) -> np.ndarray:
    """Row of the same player one step earlier, or -1."""
    key = (match.astype(np.int64) * 16 + slot) * 4096 + step
    o = np.argsort(key, kind="stable")
    ks = key[o]
    pos = np.minimum(np.searchsorted(ks, key - 1), len(ks) - 1)
    return np.where(ks[pos] == key - 1, o[pos], -1)


def prev_action(d: dict, prev: np.ndarray, idx: np.ndarray) -> np.ndarray:
    j = prev[idx]
    out = np.zeros((len(idx), P_DIM), np.float32)
    has = j >= 0
    out[has, 0] = 1.0
    off = 1
    for h_i, h in enumerate(HEADS):
        ok = has.copy()
        ok[has] &= d["valid"][j[has], h_i]
        out[np.flatnonzero(ok), off + d["label"][j[ok], h_i].astype(np.int64)] = 1.0
        off += SIZES[h]
    return out


def build_x(d: dict, prev: np.ndarray, idx: np.ndarray, k: int, with_prev: bool) -> np.ndarray:
    frames = [idx]
    cur = idx
    for _ in range(k - 1):
        p = prev[cur]
        cur = np.where(p >= 0, p, cur)
        frames.append(cur)
    x = np.concatenate([d["x"][f] for f in reversed(frames)], axis=1).astype(np.float32)
    if with_prev:
        x = np.concatenate([x, prev_action(d, prev, idx)], axis=1)
    return x


class ProbeActor(Actor):
    """Actor with p extra inputs (the previous action) appended to the own-player block."""

    def __init__(self, mcfg, p: int):
        super().__init__(mcfg)
        self.p = p
        if p:
            n = self.k * OWN_SIZE + p
            self.own = nn.Sequential(nn.LayerNorm(n), *mlp([n, mcfg.own_hidden]))

    def forward(self, x):
        pa = None
        if self.p:
            x, pa = x[:, :-self.p], x[:, -self.p:]
        own, mates, mate_mask, opps, opp_mask = split_actor(x, self.k)
        if pa is not None:
            own = torch.cat([own, pa], dim=-1)
        e = self.own(own)
        z = torch.cat([e, self.mates(mates, mate_mask, e), self.opps(opps, opp_mask, e)], dim=-1)
        h = self.trunk(z)
        logits = {name: head(h) for name, head in self.heads.items()}
        ab = 1.0 + nn.functional.softplus(self.power(h))
        return logits, ab[..., 0], ab[..., 1]


def batch(d, prev, idx, k, with_prev, dev):
    x = torch.from_numpy(build_x(d, prev, idx, k, with_prev)).to(dev)
    masks = {h: torch.from_numpy(d[f"mask_{h}"][idx]).to(dev) for h in HEADS}
    lab = torch.from_numpy(d["label"][idx].astype(np.int64)).to(dev)
    val = torch.from_numpy(d["valid"][idx]).to(dev)
    return x, masks, lab, val


def within_one(p: np.ndarray, l: np.ndarray) -> np.ndarray:
    dd = (p - l) % 16
    return np.where((p == 0) | (l == 0), p == l, (dd == 0) | (dd == 1) | (dd == 15))


@torch.no_grad()
def evaluate(actor, d, prev, idx, k, with_prev, dev, kick_weight, groups: dict, bs=8192) -> dict:
    actor.eval()
    loss = {h: [0.0, 0.0] for h in HEADS}
    right = {h: [0, 0] for h in HEADS}
    pred_move = np.empty(len(idx), np.int64)
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        x, masks, lab, val = batch(d, prev, b, k, with_prev, dev)
        logits, a, bb = actor(x)
        logp = ActionDist(logits, masks, a, bb).logp
        hl = dg.head_losses(logp, lab, val, masks, kick_weight)
        for j, h in enumerate(HEADS):
            v = val[:, j]
            w = float(v.sum()) if h != "ball" else float(
                (v.float() * dg.ball_weights(lab[:, j], masks["ball"], kick_weight)).sum())
            loss[h][0] += float(hl[h]) * w
            loss[h][1] += w
            right[h][0] += int(((logp[h].argmax(-1) == lab[:, j]) & v).sum())
            right[h][1] += int(v.sum())
        pred_move[s:s + len(b)] = logp["move"].argmax(-1).cpu().numpy()
    lab_move = d["label"][idx, 0].astype(np.int64)
    out = {"loss": sum(a / max(b, 1.0) for a, b in loss.values()),
           "accuracy": {h: r / max(n, 1) for h, (r, n) in right.items()}}
    top1 = pred_move == lab_move
    near = within_one(pred_move, lab_move)
    for name, g in groups.items():
        gm = g[idx]
        out[name] = {"rows": int(gm.sum()), "move": float(top1[gm].mean()) if gm.any() else None,
                     "move_within_1": float(near[gm].mean()) if gm.any() else None}
    return out


def repeat_baseline(d, prev, idx, groups) -> dict:
    j = prev[idx]
    has = (j >= 0)
    p = np.where(has, d["label"][np.maximum(j, 0), 0], -1).astype(np.int64)
    l = d["label"][idx, 0].astype(np.int64)
    top1, near = p == l, within_one(p, l) & has
    return {name: {"rows": int(g[idx].sum()), "move": float(top1[g[idx]].mean()),
                   "move_within_1": float(near[g[idx]].mean())} for name, g in groups.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("runs/dagger/11v11_thr_s0/data/iter0.npz"))
    p.add_argument("--init", default="runs/3v2_attack/20261201_215850_s1/checkpoint.pt",
                   help="only its model sizes are used; every variant starts fresh")
    p.add_argument("--variants", nargs="+", default=["k1", "k1p", "k4", "k4p"])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--kick-weight", type=float, default=100.0)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    out = a.out or Path("runs/dagger") / f"stack_probe_{dt.datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)

    with np.load(a.data) as z:
        d = {k: z[k] for k in z.files}
    assert (d["iteration"] == d["iteration"][0]).all() and not d["set_piece"].any()
    prev = prev_index(d["match"], d["slot"], d["step"])
    carr = np.concatenate([dg.near_carrier(d["x"][s:s + 65536]) for s in range(0, len(d["x"]), 65536)])
    pm = np.where(prev >= 0, d["label"][np.maximum(prev, 0), 0], -1)
    changed = (prev >= 0) & (pm != d["label"][:, 0])
    groups = {"all": np.ones(len(prev), bool), "near_carrier": carr, "changed": changed,
              "near_carrier_changed": carr & changed}
    tr, cal, te = (np.flatnonzero(m) for m in dg.split_matches(d["match"]))
    mcfg = C.from_dict(torch.load(a.init, map_location="cpu", weights_only=False)["config"]).model
    info = {"data": str(a.data), "rows": len(prev), "train": len(tr), "calibration": len(cal),
            "test": len(te), "prev_exists": float((prev >= 0).mean()),
            "near_carrier_rows": int(carr.sum()), "changed_rows": int(changed.sum()),
            "repeat_previous_label_test": repeat_baseline(d, prev, te, groups), "args": vars(a)}
    print(json.dumps({k: v for k, v in info.items() if k != "args"}, default=str), flush=True)
    results = {"info": info, "variants": {}}

    for name in a.variants:
        k, with_prev = int(name[1:].rstrip("p")), name.endswith("p")
        torch.manual_seed(a.seed)
        rng = np.random.default_rng(a.seed)
        cfg_k = copy.deepcopy(mcfg)
        cfg_k.stack_frames = k
        actor = ProbeActor(cfg_k, P_DIM if with_prev else 0).to(dev)
        opt = torch.optim.Adam(actor.parameters(), lr=a.lr, eps=1e-5)
        best, best_state, hist = None, None, []
        for ep in range(a.epochs):
            t0 = time.time()
            actor.train()
            perm, losses = rng.permutation(tr), []
            for s in range(0, len(perm), a.batch):
                x, masks, lab, val = batch(d, prev, perm[s:s + a.batch], k, with_prev, dev)
                logits, aa, bb = actor(x)
                loss = sum(dg.head_losses(ActionDist(logits, masks, aa, bb).logp, lab, val, masks,
                                          a.kick_weight).values())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
                opt.step()
                losses.append(loss.item())
            m = evaluate(actor, d, prev, cal, k, with_prev, dev, a.kick_weight, groups)
            hist.append({"epoch": ep + 1, "train_loss": float(np.mean(losses)), "calibration": m,
                         "seconds": time.time() - t0})
            print(f"{name} epoch {ep + 1}: train {np.mean(losses):.3f}  cal loss {m['loss']:.3f}  move "
                  f"{m['all']['move']:.3f}  near carrier {m['near_carrier']['move']:.3f}  changed "
                  f"{m['changed']['move']:.3f}  {time.time() - t0:.0f}s", flush=True)
            if best is None or m["loss"] < best:
                best, best_state = m["loss"], copy.deepcopy(actor.state_dict())
                best_ep = ep + 1
        actor.load_state_dict(best_state)
        test = evaluate(actor, d, prev, te, k, with_prev, dev, a.kick_weight, groups)
        results["variants"][name] = {"k": k, "prev_action": with_prev, "best_epoch": best_ep,
                                     "history": hist, "test": test}
        torch.save(best_state, out / f"actor_{name}.pt")
        print(f"{name} TEST (epoch {best_ep}): move {test['all']['move']:.3f} (±1 "
              f"{test['all']['move_within_1']:.3f})  near carrier {test['near_carrier']['move']:.3f} (±1 "
              f"{test['near_carrier']['move_within_1']:.3f})  changed {test['changed']['move']:.3f}  "
              f"near carrier changed {test['near_carrier_changed']['move']:.3f}  speed "
              f"{test['accuracy']['speed']:.3f}", flush=True)
        (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"wrote {out / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
