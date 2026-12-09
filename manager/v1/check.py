"""Phase 2 checks (plan steps 11, 13, 14).

    PYTHONPATH=ops/local/engine_mv1:upstream:. nice -n 19 $PY -m manager.v1.check smoke
    PYTHONPATH=ops/local/engine_mv1:upstream:. nice -n 19 $PY -m manager.v1.check gap   # 18 matches, 6 procs
"""
from __future__ import annotations

import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path("runs/manager_v1/checks")


def smoke():
    from manager.v1.env import ManagerEnv
    env = ManagerEnv(15001, "dribbler", "equal")
    o = env.reset()
    n, done, t0 = 0, False, time.time()
    while not done:
        o, r, done, info = env.step(1)
        n += 1
    print(f"decisions {n}  steps {info['steps']}  score {info['score']}  points {r}  "
          f"xG {env.xg()}  shots {env.shots}  obs {np.round(o, 2).tolist()}  {time.time() - t0:.0f} s")
    ok = n == 30 and info["steps"] >= 3000 and all(isinstance(x, int) for x in info["score"])
    print("SMOKE PASS" if ok else "SMOKE FAIL")


def _job(j):
    from manager.v1.play import play_match
    r = play_match(j)
    r.pop("obs"); r.pop("real_obs")
    return r


def gap():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [{"seed": s, "theirs": "dribbler", "gap": g, "arm": "gegen"}
            for g in ("equal", "weaker", "stronger") for s in range(15801, 15807)]
    ctx = multiprocessing.get_context("spawn")
    rows, t0 = [], time.time()
    with ctx.Pool(6, maxtasksperchild=1) as pool, open(OUT / "gap_matches.jsonl", "w") as f:
        for i, r in enumerate(pool.imap_unordered(_job, jobs), 1):
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            print(f"{i} of {len(jobs)} done ({r['gap']} {r['seed']}: {r['goals_for']}-{r['goals_against']}, "
                  f"{r['seconds']:.0f} s)", flush=True)
    wall = time.time() - t0
    print(f"\nwall {wall:.0f} s for {len(jobs)} matches on 6 processes = {wall / len(jobs):.1f} s per match "
          f"(wall); {np.mean([r['seconds'] for r in rows]):.0f} s of one process per match")
    gd = {}
    for g in ("weaker", "equal", "stronger"):
        v = np.array([r["goals_for"] - r["goals_against"] for r in rows if r["gap"] == g], float)
        gd[g] = v.mean()
        print(f"always_gegen {g:8s} goal difference {v.mean():+.2f} ± {v.std(ddof=1) / np.sqrt(len(v)):.2f} (n={len(v)})")
    ok = gd["stronger"] > gd["equal"] > gd["weaker"]
    print("GAP ORDER PASS (stronger > equal > weaker)" if ok else "GAP ORDER FAIL")


if __name__ == "__main__":
    {"smoke": smoke, "gap": gap}[sys.argv[1]]()
