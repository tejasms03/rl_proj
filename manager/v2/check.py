"""Phase 2 checks (plan steps 11, 13, 14).

    PYTHONPATH=ops/local/engine_mv1:upstream:. nice -n 19 $PY -m manager.v2.check smoke
    PYTHONPATH=ops/local/engine_mv1:upstream:. nice -n 19 $PY -m manager.v2.check gap   # 18 matches, 6 procs
"""
from __future__ import annotations

import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path("runs/manager_v2/checks")


def smoke():
    from manager.v2.env import TRIGGERS, ManagerEnv
    env = ManagerEnv(15001, "dribbler", "equal")
    o = env.reset()
    n, done, t0, dts, trig = 0, False, time.time(), [], []
    while not done:
        o, r, done, info = env.step(1)
        n += 1
        dts.append(info["dt"])
        trig.append(info["trigger"])
    print(f"decisions {n}  steps {info['steps']}  score {info['score']}  points {r}  "
          f"xG {env.xg()}  shots {env.shots}  {time.time() - t0:.0f} s")
    print("dt min/mean/max (all but last):", min(dts[:-1]), round(float(np.mean(dts[:-1]))), max(dts[:-1]),
          " last:", dts[-1])
    print("triggers:", {k: trig.count(k) for k in TRIGGERS})
    need = [k for k in TRIGGERS if k not in ("goal_for", "goal_against", "end")]
    missing = [k for k in need if k not in trig]
    ok = (10 <= n <= 60 and info["steps"] >= 3000 and all(50 <= d <= 300 for d in dts[:-1])
          and dts[-1] <= 300 and all(t in TRIGGERS for t in trig) and trig[-1] == "end"
          and all(isinstance(x, int) for x in info["score"]))
    print("SMOKE PASS" if ok else "SMOKE FAIL",
          f"(trigger types never fired this match: {missing})" if missing else "(every non-goal trigger fired)")


def triggers20():
    """Plan step 11 / brief 3.7b: every trigger type fires over 20 matches (always_default)."""
    from manager.v2.env import TRIGGERS
    jobs = [{"seed": s, "theirs": h, "gap": "equal", "arm": "default"}
            for s, h in zip(range(15821, 15841), ["short_passer", "long_baller", "dribbler", "quick_counter",
                                                    "through_ball"] * 4)]
    ctx = multiprocessing.get_context("spawn")
    rows = []
    with ctx.Pool(6, maxtasksperchild=1) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs), 1):
            rows.append(r)
            print(f"{i} of {len(jobs)} done", end="\r", flush=True)
    print()
    tot = {k: sum(r["triggers"].count(k) for r in rows) for k in TRIGGERS}
    dec = [len(r["styles"]) for r in rows]
    print(f"decisions per match {np.mean(dec):.1f} (min {min(dec)}, max {max(dec)}, n={len(rows)} matches)")
    for k in TRIGGERS:
        print(f"  {k:13s} {tot[k] / len(rows):5.2f} per match")
    bad = [k for k in TRIGGERS if tot[k] == 0]
    print("TRIGGERS PASS (every type fired)" if not bad else f"TRIGGERS FAIL: never fired {bad}")


def _job(j):
    from manager.v2.play import play_match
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
    {"smoke": smoke, "gap": gap, "triggers": triggers20}[sys.argv[1]]()
