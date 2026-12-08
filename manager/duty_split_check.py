"""Which duty leaks shots? (2026-12-08): pass mark runs/duty_split/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.duty_split_check --jobs 4

Whole matches as manager/duty_freeze_check.py (compact, keeper v3, AI 0.95 v 0.95, opponent style
from the seed, full time, stall breaker off). Arms: off, press (set_press(3, 50 m, 10 m)), step
(set_step_out(12 m) on slots 4 and 5), both. Seeds 5201-5328. Matches are deterministic per seed
and engine, so off/both on 5201-5264 are taken from runs/duty_freeze (checked: 4 re-played first).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/duty_split")
SEEDS = list(range(5201, 5329))
ARMS = ("off", "press", "step", "both")
CHECK = [5201, 5206, 5240, 5262]


def _run(job):
    seed, arm = job
    from manager import ai_env
    _apply0 = ai_env.AIManagerEnv._apply

    def _apply(self, side, style):
        _apply0(self, side, style)
        if side == "left":
            u = self.env._env.unwrapped
            if arm in ("press", "both"):
                u.set_press("left", 3, 50.0, 10.0)
            if arm in ("step", "both"):
                for s in (4, 5):
                    u.set_step_out("left", s, 12.0)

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
    # reuse check: re-play 4 off and 4 both matches from the freeze run; must be identical
    old = {}
    for line in Path("runs/duty_freeze/matches.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["seed"] in SEEDS:
            old[(r["seed"], "both" if r["breaker"] else "off")] = r
    keys = ("score", "xg", "shots_against", "stalled")
    chk = [(s, arm) for s in CHECK for arm in ("off", "both")]
    for (s, arm), r in zip(chk, pool.map(_run, chk)):
        r = json.loads(json.dumps(r))            # tuples -> lists, as stored
        if any(r[k] != old[(s, arm)][k] for k in keys):
            raise SystemExit(f"reuse check failed on {s} {arm}: {r} vs {old[(s, arm)]}")
    print("reuse check: identical", flush=True)
    for (s, arm), r in old.items():
        if (s, arm) not in by:
            r = {k: v for k, v in r.items() if k != "breaker"}
            r["arm"] = arm
            by[(s, arm)] = r
            with open(log, "a") as f:
                f.write(json.dumps(r) + "\n")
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
    L = ["# Which duty leaks shots: result", "",
         "Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Arm - off, paired by seed, "
         f"mean ± SE over {len(SEEDS)} matches.", "",
         "| measure | off | press - off | step - off | both - off |", "|---|---|---|---|---|"]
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
    for arm in ("press", "step"):
        m, s = res[(arm, "shots against / match")]
        L.append(f"- {arm} alone, shots against: {m:+.3f} ± {s:.3f} -> "
                 f"{'LEAKS (> 2 SE) 🔴' if m > 2 * s else 'no leak shown (within 2 SE) 🟢'}")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
