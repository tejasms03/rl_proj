"""Press without the chaser slide (2026-12-08): pass mark runs/press_noslide/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.press_noslide_check --jobs 4

Whole matches as manager/duty_freeze_check.py (compact, keeper v3, AI 0.95 v 0.95, opponent style
from the seed, full time, stall breaker off). Arms: off, cover (set_press(3, 50 m, 10 m) + set_press_cover(0.3)),
noslide (cover + set_press_slide(False)), noslide_step (noslide + set_step_out(12 m), slots 4, 5).
Seeds 5901-6028, every arm played.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/press_noslide")
SEEDS = list(range(5901, 6029))
ARMS = ("off", "cover", "noslide", "noslide_step")
CHECK = [5201, 5206, 5240, 5262]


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
            if arm != "off":
                u.set_press("left", 3, 50.0, 10.0)
                u.set_press_cover("left", 0.3)
            if arm in ("noslide", "noslide_step"):
                u.set_press_slide("left", False)
            if arm == "noslide_step":
                for s in (4, 5):
                    u.set_step_out("left", s, 12.0)

    ai_env.AIManagerEnv._apply = _apply
    r = ai_env.play_fixed(seed, "compact", end_stalls=False, stall_breaker=False)
    r["arm"] = arm
    r["duties_seen"] = [arm]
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
    # no reuse: the reuse check found seed 5240 off not identical (xG for), so every arm is played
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
    L = ["# Press without the chaser slide: result", "",
         "Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Arm - off, paired by seed, "
         f"mean ± SE over {len(SEEDS)} matches.", "",
         "| measure | off | cover - off | noslide - off | noslide_step - off |", "|---|---|---|---|---|"]
    res = {}
    for name, f in meas:
        x0 = np.array([f(by[(s, "off")]) for s in SEEDS], float)
        cells = []
        for arm in ARMS[1:]:
            d = np.array([f(by[(s, arm)]) for s in SEEDS], float) - x0
            res[(arm, name)] = (d.mean(), se(d))
            cells.append(f"{d.mean():+.3f} ± {se(d):.3f}")
        L.append(f"| {name} | {x0.mean():.3f} | " + " | ".join(cells) + " |")
    frz = {arm: sum(by[(s, arm)]["stalled"] for s in SEEDS) for arm in ARMS}
    L += ["", f"Freezes: {frz}", ""]
    m1, s1 = res[("noslide", "xG for / match")]
    m2, s2 = res[("noslide", "shots against / match")]
    ok1, ok2 = m1 >= -2 * s1, m2 <= 2 * s2
    L.append(f"- (1) xG for, noslide - off: {m1:+.3f} ± {s1:.3f} -> "
             f"{'not lower by > 2 SE 🟢' if ok1 else 'lower by > 2 SE 🔴'}")
    L.append(f"- (2) shots against, noslide - off: {m2:+.3f} ± {s2:.3f} -> "
             f"{'not higher by > 2 SE 🟢' if ok2 else 'higher by > 2 SE 🔴'}")
    L += ["", f"**{'PASS 🟢' if ok1 and ok2 else 'FAIL 🔴'}** (pass: both (1) and (2))"]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
