"""Effect census (2026-12-08): how much does each ready lever change a whole match, alone?
Pre-registration: runs/effect_census/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.effect_census --jobs 6

Whole matches as manager/press_noslide_check.py (compact, keeper v3, AI 0.95 v 0.95, opponent style
from the seed, full time, stall breaker off). Every arm played on every seed (no reuse).
Arms (each lever alone, set as in its own passed test):
  off      no lever
  press    set_press(3, 50 m, 10 m) + set_press_cover(0.3) + set_press_slide(False)  (runs/press_noslide)
  marking  set_marking: our left CB (slot 4) marks their CF (slot 2)  (runs/situations/marking_tight_v3)
  mindset  set_mindset 1.0 on slots 1, 7, 8, 9, 10  (runs/situations/mindset_att, "high")
Seeds 9001-9128.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/effect_census")
SEEDS = list(range(9001, 9129))
ARMS = ("off", "press", "marking", "mindset")
MIDS = (1, 7, 8, 9, 10)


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
            if arm == "press":
                u.set_press("left", 3, 50.0, 10.0)
                u.set_press_cover("left", 0.3)
                u.set_press_slide("left", False)
            elif arm == "marking":
                u.set_marking("left", 4, 2)
            elif arm == "mindset":
                for s in MIDS:
                    u.set_mindset("left", s, 1.0)

    ai_env.AIManagerEnv._apply = _apply
    r = ai_env.play_fixed(seed, "compact", end_stalls=False, stall_breaker=False)
    r["arm"] = arm
    r.pop("styles")
    r["shots_against"] = len(r["shots_against"])
    return r


def summarise(by):
    se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
    meas = (("goal difference", lambda r: r["gd"]),
            ("goals for", lambda r: r["score"][0]),
            ("goals against", lambda r: r["score"][1]),
            ("xG for", lambda r: r["xg"][0]),
            ("xG against", lambda r: r["xg"][1]),
            ("shots against", lambda r: r["shots_against"]))
    seeds = [s for s in SEEDS if all((s, a) in by for a in ARMS)]
    L = ["# Effect census: each lever alone vs off", "",
         f"Pre-registration: `PREREGISTERED.md`. Arm - off, paired by seed, mean ± SE over {len(seeds)} matches. "
         "**bold** = more than 2 SE from 0.", "",
         "| per match | off | " + " | ".join(f"{a} - off" for a in ARMS[1:]) + " |", "|---|---|" + "---|" * (len(ARMS) - 1)]
    for name, f in meas:
        x0 = np.array([f(by[(s, "off")]) for s in seeds], float)
        cells = []
        for a in ARMS[1:]:
            d = np.array([f(by[(s, a)]) for s in seeds], float) - x0
            c = f"{d.mean():+.3f} ± {se(d):.3f}"
            cells.append(f"**{c}**" if abs(d.mean()) > 2 * se(d) else c)
        L.append(f"| {name} | {x0.mean():.3f} | " + " | ".join(cells) + " |")
    frz = {a: sum(by[(s, a)]["stalled"] for s in seeds) for a in ARMS}
    L += ["", f"Freezes (matches): {frz}"]
    return L


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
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
    L = summarise(by)
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
