"""Evaluate a trained manager against the fixed baselines (plan step 20).

    PYTHONPATH=. python -m manager.eval --checkpoint runs/manager_v1/checkpoints/manager_latest.pt \\
        --seeds $(seq 1001 1100) --jobs 8 --out runs/manager_v1_eval

Policies on the same held-out seeds, through ManagerEnv:
  net         the trained manager (greedy: most likely tactic)
  possession  possession at every decision (best fixed tactic so far, M0)
  rule        low_block while ahead, possession otherwise
  random      a random tactic at each decision
Paired by seed against possession: d = GD(policy) - GD(possession); pass mark for v1 (CONTEXT
§10, M1 beats M0): net's mean d > 2 SE.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

POLICIES = ("net", "possession", "rule", "random")


def play(policy: str, seed: int, scenario: str, checkpoint: str | None) -> dict:
    import torch
    from manager.env import N_TACTICS, OBS_SIZE, ManagerEnv
    from outfield.env import instructions as ins
    net = None
    if policy == "net":
        from ppo import MLPActorCritic
        net = MLPActorCritic(OBS_SIZE, {"tactic": N_TACTICS}, power=False, hidden=(64, 64))
        net.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        net.eval()
    rng = np.random.default_rng(seed)
    pos, low = ins.PRESETS.index("possession"), ins.PRESETS.index("low_block")
    env = ManagerEnv(scenario, seed=seed)
    obs = env.reset(seed=seed)
    t0, chosen = time.time(), np.zeros(N_TACTICS, int)
    while True:
        if policy == "net":
            with torch.no_grad():
                out = net(torch.as_tensor(obs["actor"]))
            logits = out[0]["tactic"] if isinstance(out, tuple) else out["tactic"]
            k = int(torch.as_tensor(logits).argmax(-1).ravel()[0])
        elif policy == "rule":
            k = low if obs["actor"][0, 0] > 0 else pos
        elif policy == "random":
            k = int(rng.integers(N_TACTICS))
        else:
            k = pos
        chosen[k] += 1
        obs, _, term, trunc, info = env.step({"tactic": np.array([k])})
        if term or trunc:
            break
    env.close()
    s = info["score"]
    return {"policy": policy, "seed": seed, "goals_for": s[0], "goals_against": s[1],
            "chosen": chosen.tolist(), "secs": round(time.time() - t0, 1)}


def _run(job):
    return play(*job)


def summarize(rows) -> str:
    from outfield.env import instructions as ins
    by = {(r["policy"], r["seed"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    pols = [p for p in POLICIES if any((p, s) in by for s in seeds)]
    gd = lambda r: r["goals_for"] - r["goals_against"]
    out = ["| policy | matches | goal diff / match | vs possession (paired) | > 2 SE | tactics chosen |",
           "|---|---|---|---|---|---|"]
    for p in pols:
        rs = [by[p, s] for s in seeds if (p, s) in by]
        g = np.array([gd(r) for r in rs], float)
        share = np.sum([r["chosen"] for r in rs], axis=0)
        share = ", ".join(f"{t} {c / share.sum():.0%}" for t, c in zip(ins.PRESETS, share) if c)
        if p == "possession":
            vs, mark = "—", ""
        else:
            d = np.array([gd(by[p, s]) - gd(by["possession", s]) for s in seeds
                          if (p, s) in by and ("possession", s) in by], float)
            m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
            vs = f"{m:+.2f} ± {se:.2f} ({m / se:+.1f} SE)" if se > 0 else f"{m:+.2f}"
            mark = "🟢" if se > 0 and m > 2 * se else "🔴"
        out.append(f"| {p} | {len(rs)} | {g.mean():+.2f} ± {g.std(ddof=1) / np.sqrt(len(g)):.2f} | "
                   f"{vs} | {mark} | {share} |")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--policies", nargs="+", default=list(POLICIES))
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1001, 1101)))
    p.add_argument("--scenario", default="11_vs_11_stochastic")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", default="runs/manager_eval")
    args = p.parse_args()
    pols = [x for x in args.policies if x != "net" or args.checkpoint]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(pol, s, args.scenario, args.checkpoint) for s in args.seeds for pol in pols]
    rows = []
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(args.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            rows.append(r)
            print(json.dumps(r), flush=True)
            with open(out / "matches.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
    table = summarize(rows)
    (out / "summary.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
