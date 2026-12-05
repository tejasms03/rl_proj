"""Does a score-state switching rule beat a fixed tactic over whole matches? (2026-12-02)

    PYTHONPATH=. python -m manager.rule_check --seeds $(seq 97 224) --jobs 8 --out runs/rule_check

Both teams play through ManagerEnv (same decision points, same code path):
  possession   possession at every decision
  rule         low_block while ahead, possession otherwise
On the same seed the two games are identical until our team first leads, so the comparison is
paired by seed: d = GD(rule) - GD(possession). Pass mark (pre-registered in the run folder):
mean d > 2 SE of the mean.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

POLICIES = ("possession", "rule")


def choose(policy: str, obs) -> int:
    from outfield.env import instructions as ins
    ahead = obs["actor"][0, 0] > 0  # score_diff
    name = "low_block" if policy == "rule" and ahead else "possession"
    return ins.PRESETS.index(name)


def play(policy: str, seed: int, scenario: str) -> dict:
    from manager.env import ManagerEnv
    env = ManagerEnv(scenario, seed=seed)
    obs = env.reset(seed=seed)
    t0, n, switches, last, ret = time.time(), 0, 0, None, 0.0
    while True:
        k = choose(policy, obs)
        switches += last is not None and k != last
        last = k
        obs, r, term, trunc, info = env.step({"tactic": np.array([k])})
        ret += float(r["score"][0])
        n += 1
        if term or trunc:
            break
    env.close()
    s = info["score"]
    return {"policy": policy, "seed": seed, "goals_for": s[0], "goals_against": s[1],
            "decisions": n, "switches": int(switches), "return": ret,
            "secs": round(time.time() - t0, 1)}


def _run(job):
    return play(*job)


def summarize(rows) -> str:
    by = {(r["policy"], r["seed"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    out = ["| policy | matches | goal diff / match | goals for | goals against | switches |",
           "|---|---|---|---|---|---|"]
    for p in POLICIES:
        rs = [by[p, s] for s in seeds if (p, s) in by]
        gd = np.array([r["goals_for"] - r["goals_against"] for r in rs], float)
        out.append(f"| {p} | {len(rs)} | {gd.mean():+.2f} ± {gd.std(ddof=1) / np.sqrt(len(gd)):.2f} | "
                   f"{np.mean([r['goals_for'] for r in rs]):.2f} | "
                   f"{np.mean([r['goals_against'] for r in rs]):.2f} | "
                   f"{np.mean([r['switches'] for r in rs]):.1f} |")
    paired = [s for s in seeds if ("rule", s) in by and ("possession", s) in by]
    d = np.array([(by["rule", s]["goals_for"] - by["rule", s]["goals_against"])
                  - (by["possession", s]["goals_for"] - by["possession", s]["goals_against"])
                  for s in paired], float)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    differ = int((d != 0).sum())
    out.append("")
    out.append(f"Paired by seed ({len(d)} seeds; results differ on {differ}): rule − possession = "
               f"{m:+.3f} ± {se:.3f} goals per match = {m / se:+.2f} SE. "
               f"Pass mark (> 2 SE): **{'PASS' if m > 2 * se else 'FAIL'}**")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(97, 225)))
    p.add_argument("--scenario", default="11_vs_11_stochastic")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", default="runs/rule_check")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(pol, s, args.scenario) for s in args.seeds for pol in POLICIES]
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
