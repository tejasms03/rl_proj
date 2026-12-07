"""Magnet check (2026-12-07): does ball_magnet (lets our network keeper collect loose balls) change
what keeper v3 concedes on the manager's team? Pass mark: runs/magnet/PREREGISTERED.md.

    PYTHONPATH=upstream:. python -m manager.magnet_check --jobs 8

Compact all match, keeper v3, AI outfield 0.95 vs AI 0.95 (opponent style from the seed), seeds
3001-3064, each played with ball_magnet off and on (paired). Control (done first): with every
player AI, play is identical with the magnet on or off (seeds 1, 2, 1500 steps).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/magnet")
SEEDS = list(range(3001, 3065))


def _run(job):
    seed, mag = job
    from manager.ai_env import play_fixed
    r = play_fixed(seed, "compact", magnet=mag)
    r["magnet"] = mag
    r.pop("styles")
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    jobs = [(s, m) for s in SEEDS for m in (False, True)]
    rows = []
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            rows.append(r)
            with open(OUT / "matches.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
    by = {(r["seed"], r["magnet"]): r for r in rows}
    ga = lambda r: r["score"][1]
    se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
    d_ga = np.array([ga(by[(s, True)]) - ga(by[(s, False)]) for s in SEEDS], float)
    d_gd = np.array([by[(s, True)]["gd"] - by[(s, False)]["gd"] for s in SEEDS], float)
    L = ["# Magnet check: result", "", "Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Paired over 64 seeds, mean ± SE over matches.", "",
         "| | magnet off | magnet on |", "|---|---|---|"]
    for name, f in (("goals against / match", ga), ("goal difference / match", lambda r: r["gd"]),
                    ("shots against / match", lambda r: len(r["shots_against"])),
                    ("share of shots against in behind", lambda r: np.mean([e["goal_side"] <= 1 for e in r["shots_against"]]) if r["shots_against"] else np.nan),
                    ("keeper distance off line at shots (m)", lambda r: np.mean([e["keeper_m"] for e in r["shots_against"]]) if r["shots_against"] else np.nan)):
        cells = []
        for m in (False, True):
            x = np.array([f(by[(s, m)]) for s in SEEDS], float)
            x = x[~np.isnan(x)]
            cells.append(f"{x.mean():.2f} ± {se(x):.2f}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    ok = -d_ga.mean() > 2 * se(d_ga)
    L += ["", f"Goals against, on - off: {d_ga.mean():+.3f} ± {se(d_ga):.3f} -> **{'PASS 🟢' if ok else 'FAIL 🔴'}** (pass: fewer by > 2 SE)",
          f"Goal difference, on - off: {d_gd.mean():+.3f} ± {se(d_gd):.3f}"]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
