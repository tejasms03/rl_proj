"""Score manager checkpoints against compact all match, paired by seed (frozen 3-day plan).

    PYTHONPATH=upstream:. python -m manager.eval_ai --ckpt runs/manager_ai/checkpoints/manager_latest.pt \\
        --seeds $(seq 501 532) --jobs 8 --out runs/manager_ai/eval_501.jsonl      # progress checks
    PYTHONPATH=upstream:. python -m manager.eval_ai --ckpt <final> --seeds $(seq 1001 1128) \\
        --controls --jobs 8 --out runs/manager_ai/final.jsonl                     # final test

Progress checks use seeds 501-532 only; seeds 1001-1128 are kept for the final test. The trained
manager takes its top choice (deterministic). --controls adds the random-switch control: a style
drawn at random at each decision (its own generator per seed).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing

import numpy as np


def _run(job):
    seed, kind, ckpt, magnet = job
    from manager.ai_env import N_STYLES, play_fixed
    if kind == "compact":
        pol = "compact"
    elif kind == "random":
        rng = np.random.default_rng([seed, 31337])
        pol = lambda env: rng.integers(N_STYLES)
    else:
        import torch
        from manager.ai_env import OBS_SIZE
        from ppo import MLPActorCritic, act
        net = MLPActorCritic(OBS_SIZE, {"tactic": N_STYLES}, power=False, hidden=(64, 64))
        net.load_state_dict(torch.load(ckpt, map_location="cpu"))

        def pol(env):
            o = env._obs()
            a, _, _ = act(net, o["actor"], None, o["masks"], deterministic=True)
            return int(a["tactic"][0])
    r = play_fixed(seed, pol, magnet=magnet)
    r["kind"] = kind
    r["share"] = np.bincount(r.pop("styles"), minlength=N_STYLES).tolist()
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--controls", action="store_true")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", required=True)
    p.add_argument("--magnet", action="store_true", help="must match the training run")
    a = p.parse_args()
    kinds = ["manager", "compact"] + (["random"] if a.controls else [])
    jobs = [(s, k, a.ckpt, a.magnet) for s in a.seeds for k in kinds]
    rows = []
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            rows.append(r)
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
    gd = {(r["kind"], r["seed"]): r["gd"] for r in rows}
    from manager.ai_env import NAMES
    for k in kinds:
        if k == "compact":
            continue
        d = np.array([gd[(k, s)] - gd[("compact", s)] for s in a.seeds])
        print(f"{k} - compact: {d.mean():+.3f} ± {d.std(ddof=1) / np.sqrt(len(d)):.3f} (n = {len(d)})")
    if a.controls:
        d = np.array([gd[("manager", s)] - gd[("random", s)] for s in a.seeds])
        print(f"manager - random: {d.mean():+.3f} ± {d.std(ddof=1) / np.sqrt(len(d)):.3f}")
    share = np.sum([r["share"] for r in rows if r["kind"] == "manager"], axis=0)
    print("manager style share:", {n: round(float(c / share.sum()), 3) for n, c in zip(NAMES, share)})


if __name__ == "__main__":
    main()
