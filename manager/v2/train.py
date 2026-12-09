"""Train the v2 manager (copy of v1 by Aniketh; changes: gegen2, crosser habit, random strength) with PPO (brief §2.2).

    PYTHONPATH=ops/local/engine_mv1:upstream:. nice -n 19 $PY -m manager.v2.train --run v1a --updates 34
    ... --run v1a_shuffled --shuffle            # control: observation from another match

One whole match per process (spawn pool, maxtasksperchild=1), <= 6 processes. One update = 30
matches = every (habit, gap) twice. Match i uses seed 15001 + i % 799 and combo i % 15 (training
seeds 15001-15799 only). Reward: match points at full time only. Decisions are event-triggered and
windows differ in length (brief §3.7b), so the return of a decision taken at step s is
gamma ** (end_step - s) * points with gamma per env step (the sum of gamma ** dt over the windows
that follow); advantage = return - V(obs). Checkpoint every update; restarting the same command
resumes from runs/manager_v2/<run>/latest.pt.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from manager.v2.env import CHOICES, GAPS, HABITS, OBS_SIZE, TRIGGERS

COMBOS = [(h, "random") for h in HABITS]     # v2: random strength every training match, 6 habits
SEED0, NSEEDS = 15001, 799
ROOT = Path("runs/manager_v2")


def mlp(out, hidden=(64, 64)):
    layers, d = [], OBS_SIZE
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Tanh()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


def np_weights(net):
    return [(m.weight.detach().numpy().astype(np.float64), m.bias.detach().numpy().astype(np.float64))
            for m in net if isinstance(m, nn.Linear)]


def _job(j):
    from manager.v2.play import play_match
    return play_match(j)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--updates", type=int, default=34, help="total updates (30 matches each)")
    p.add_argument("--per-update", type=int, default=30)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--reward", choices=("dense", "points"), default="dense",
                   help="v2: dense = goals + net xG per window (Tejas, 2026-12-09); points = v1")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--gamma", type=float, default=0.9997,
                   help="per env step (0.9997 ** 3000 = 0.41 over a whole match)")
    p.add_argument("--shuffle", action="store_true", help="control: obs from another match")
    a = p.parse_args()
    assert a.jobs <= 6
    out = ROOT / a.run
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    pi, vf = mlp(len(CHOICES)), mlp(1)
    opt = torch.optim.Adam(list(pi.parameters()) + list(vf.parameters()), lr=a.lr)
    update, match_i, bank = 0, 0, []
    if (out / "latest.pt").exists():
        ck = torch.load(out / "latest.pt", weights_only=False)
        pi.load_state_dict(ck["pi"]); vf.load_state_dict(ck["vf"]); opt.load_state_dict(ck["opt"])
        update, match_i, bank = ck["update"], ck["match_i"], ck.get("bank", [])
        assert ck["shuffle"] == a.shuffle, "resume with the same --shuffle setting"
        print(f"resumed at update {update + 1} (match {match_i})", flush=True)
    rng = np.random.default_rng([update, 4242])
    ctx = multiprocessing.get_context("spawn")
    while update < a.updates:
        t0 = time.time()
        w = np_weights(pi)
        jobs = []
        for k in range(a.per_update):
            i = match_i + k
            h, g = COMBOS[i % len(COMBOS)]
            j = {"seed": SEED0 + i % NSEEDS, "theirs": h, "gap": g, "arm": "net", "weights": w,
                 "rng": update}
            if a.shuffle:
                j["fake_obs"] = (bank[int(rng.integers(len(bank)))] if bank
                                 else np.zeros((60, OBS_SIZE), np.float32))
            jobs.append(j)
        rows = []
        with ctx.Pool(a.jobs, maxtasksperchild=1) as pool:
            for n, r in enumerate(pool.imap_unordered(_job, jobs), 1):
                rows.append(r)
                print(f"  update {update + 1}: {n} of {len(jobs)} matches done", end="\r", flush=True)
        match_i += a.per_update
        if a.shuffle:   # this update's real-match observations become the next update's bank
            bank = [r["real_obs"] if "real_obs" in r else r["obs"] for r in rows]
        # --- PPO update (one sample per decision; returns = final points) ---
        O = torch.tensor(np.concatenate([r["obs"] for r in rows]), dtype=torch.float32)
        A = torch.tensor(np.concatenate([r["styles"] for r in rows]), dtype=torch.long)
        L = torch.tensor(np.concatenate([r["logp"] for r in rows]), dtype=torch.float32)
        if a.reward == "points":
            R = torch.tensor(np.concatenate([[r["points"] * a.gamma ** (r["end_step"] - st[1]) for st in r["states"]]
                                             for r in rows]), dtype=torch.float32)
        else:  # v2 dense: return of decision k = sum over windows j >= k of gamma ** (end_j - s_k) * (goals + net xG in j)
            R = torch.tensor(np.concatenate([[sum(rj * a.gamma ** (ej - st[1]) for rj, ej in zip(r["win_r"][k:], r["win_end"][k:]))
                                              for k, st in enumerate(r["states"])] for r in rows]), dtype=torch.float32)
        with torch.no_grad():
            adv = R - vf(O).squeeze(-1)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(a.epochs):
            logits = pi(O)
            logp = torch.log_softmax(logits, -1).gather(1, A[:, None]).squeeze(1)
            ratio = torch.exp(logp - L)
            pl = -torch.min(ratio * adv, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * adv).mean()
            ent = -(torch.softmax(logits, -1) * torch.log_softmax(logits, -1)).sum(-1).mean()
            vl = ((vf(O).squeeze(-1) - R) ** 2).mean()
            loss = pl + 0.5 * vl - a.entropy * ent
            opt.zero_grad(); loss.backward(); opt.step()
        update += 1
        pts = np.array([r["points"] for r in rows])
        share = np.bincount(A.numpy(), minlength=len(CHOICES)) / len(A)
        log = {"update": update, "matches": match_i, "mean_points": float(pts.mean()),
               "se_points": float(pts.std(ddof=1) / np.sqrt(len(pts))),
               "share": {c: float(s) for c, s in zip(CHOICES, share)},
               "switches_per_match": float(np.mean([r["switches"] for r in rows])),
               "decisions_per_match": float(np.mean([len(r["styles"]) for r in rows])),
               "triggers_per_match": {k: float(np.mean([r["triggers"].count(k) for r in rows])) for k in TRIGGERS},
               "entropy": float(np.mean([r["entropy"] for r in rows])),
               "value_loss": float(vl.detach()), "seconds": time.time() - t0,
               "points_by_gap": {g: float(np.mean([r["points"] for r in rows if r["gap"] == g]))
                                 for g in GAPS if any(r["gap"] == g for r in rows)}}
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(log) + "\n")
        with open(out / "matches.jsonl", "a") as f:
            for r in rows:
                f.write(json.dumps({k: v for k, v in r.items() if k not in ("obs", "logp", "real_obs")}
                                   | {"update": update}) + "\n")
        ck = {"pi": pi.state_dict(), "vf": vf.state_dict(), "opt": opt.state_dict(), "update": update,
              "match_i": match_i, "shuffle": a.shuffle, "bank": bank}
        torch.save(ck, out / f"ckpt_{update:04d}.pt")
        torch.save(ck, out / "latest.pt")
        print(f"update {update}/{a.updates}: points {log['mean_points']:.2f} ± {log['se_points']:.2f}  "
              + " ".join(f"{c} {s:.0%}" for c, s in log["share"].items())
              + f"  decisions {log['decisions_per_match']:.0f}  switches {log['switches_per_match']:.1f}  entropy {log['entropy']:.3f}  "
              f"{log['seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
