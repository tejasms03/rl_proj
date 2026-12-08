"""Overlapping full-back, whole matches v2 (2026-12-08, real pairs): pass mark runs/overlap_v2/PREREGISTERED.md.

    PYTHONPATH=ops/local/engine_overlap:upstream:. python -m manager.overlap_check2 --jobs 8

Whole matches as manager/press_noslide_check.py (compact, keeper v3, AI 0.95 v 0.95, opponent
style from the seed, full time, stall breaker off). Arms: off, overlap (set_overlap, manager/slots.py
pairs: full-back 1 behind winger 8, full-back 4 behind winger 10). Seeds 7841-7968, every arm played (whole matches do not replay exactly).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/overlap_v2")
SEEDS = list(range(7841, 7969))
ARMS = ("off", "overlap")
PAIRS = {8: 1, 10: 4}   # manager/slots.py OVERLAP_PAIRS: winger -> full-back


def _run(job):
    seed, arm = job
    from manager import ai_env
    if not hasattr(ai_env.AIManagerEnv, "_apply_upstream"):     # wrap the original once per process
        ai_env.AIManagerEnv._apply_upstream = ai_env.AIManagerEnv._apply
    _apply0 = ai_env.AIManagerEnv._apply_upstream

    def _apply(self, side, style):
        _apply0(self, side, style)
        if side == "left":
            u = self.env._env.unwrapped
            if arm == "overlap":   # re-set each decision; does not restart the hold clock
                for winger, fb in PAIRS.items():
                    u.set_overlap("left", fb, winger)

    ai_env.AIManagerEnv._apply = _apply
    r = ai_env.play_fixed(seed, "compact", end_stalls=False, stall_breaker=False)
    r["arm"] = arm
    r.pop("styles")
    r["shots_against"] = len(r["shots_against"])
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "matches.jsonl"
    by = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            by[(r["seed"], r["arm"])] = r
    ctx = multiprocessing.get_context("spawn")
    pool = concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx)
    jobs = [(s, arm) for s in SEEDS for arm in ARMS if (s, arm) not in by]
    for r in pool.map(_run, jobs):
        by[(r["seed"], r["arm"])] = r
        with open(log, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(r["seed"], r["arm"], r["score"], r["shots_against"], flush=True)
    pool.shutdown()
    se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
    meas = (("shots against / match", lambda r: r["shots_against"]),
            ("xG against / match", lambda r: r["xg"][1]),
            ("xG for / match", lambda r: r["xg"][0]),
            ("goal difference / match", lambda r: r["gd"]),
            ("goals against / match", lambda r: r["score"][1]))
    L = ["# Overlapping full-back, whole matches v2 (real pairs): result", "",
         "Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). overlap - off, paired by seed, "
         f"mean ± SE over {len(SEEDS)} matches.", "",
         "| measure | off | overlap - off |", "|---|---|---|"]
    res = {}
    for name, f in meas:
        x0 = np.array([f(by[(s, "off")]) for s in SEEDS], float)
        d = np.array([f(by[(s, "overlap")]) for s in SEEDS], float) - x0
        res[name] = (d.mean(), se(d))
        L.append(f"| {name} | {x0.mean():.3f} | {d.mean():+.3f} ± {se(d):.3f} |")
    frz = {arm: sum(by[(s, arm)]["stalled"] for s in SEEDS) for arm in ARMS}
    differ = sum(by[(s, "overlap")]["xg"] != by[(s, "off")]["xg"] for s in SEEDS)
    L += ["", f"Freezes: {frz}. Seeds where overlap differs from off on xG: {differ} of {len(SEEDS)} "
          "(must be most; else the lever leaked into both arms).", ""]
    m, s = res["shots against / match"]
    ok = m <= 2 * s
    L.append(f"- shots against, overlap - off: {m:+.3f} ± {s:.3f} -> "
             f"{'not higher by > 2 SE 🟢' if ok else 'higher by > 2 SE 🔴'}")
    L += ["", f"**{'PASS 🟢' if ok else 'FAIL 🔴'}** (pass: shots against not higher by more than 2 SE)"]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
