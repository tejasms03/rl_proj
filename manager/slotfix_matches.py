"""Slot-fix re-test, whole matches (2026-12-08): press cover and mindset on the right players.
Pre-registration: runs/slotfix_matches/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.slotfix_matches --jobs 6

Whole matches as manager/press_noslide_check.py (compact, keeper v3, AI 0.95 v 0.95, opponent style
from the seed, full time, stall breaker off). Every arm played on every seed (no reuse).
Slots from manager/slots.py (real positions). Engine lib_slotfix: the press cover's back line
and holding midfielder are chosen by formation spot (back four 1-4, holding midfielder 6).
Arms:
  off          no lever
  press        set_press(3, 50 m, 10 m) + set_press_cover(0.3) + set_press_slide(False)
  mind_att     set_mindset 1.0 on the front three and the central midfielder 7 (8, 9, 10, 7)
  mind_anchor  mind_att + set_mindset 0.25 (stays back, never panic-clears) on the holding
               midfielder 6 and the full-backs 1, 4
Seeds 10201-10328.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/slotfix_matches")
SEEDS = list(range(10201, 10329))
ARMS = ("off", "press", "mind_att", "mind_anchor")
ATT = (8, 9, 10, 7)
ANCHORS = (6, 1, 4)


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
            elif arm in ("mind_att", "mind_anchor"):
                for s in ATT:
                    u.set_mindset("left", s, 1.0)
                if arm == "mind_anchor":
                    for s in ANCHORS:
                        u.set_mindset("left", s, 0.25)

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
    L = ["# Slot-fix re-test, whole matches: each arm vs off", "",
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


def verdicts(by):
    """Pass marks as frozen in PREREGISTERED.md."""
    seeds = [s for s in SEEDS if all((s, a) in by for a in ARMS)]
    se = lambda d: d.std(ddof=1) / np.sqrt(len(d))

    def diff(a, b, f):
        d = np.array([f(by[(s, a)]) - f(by[(s, b)]) for s in seeds], float)
        return d.mean(), se(d)
    xgf = lambda r: r["xg"][0]
    xga = lambda r: r["xg"][1]
    sha = lambda r: r["shots_against"]
    L = ["", "## Verdicts (pass marks frozen in PREREGISTERED.md)", ""]
    for arm, label in (("press", "Press (fixed back line)"), ("mind_anchor", "Mindset with anchors")):
        m1, s1 = diff(arm, "off", xgf)
        m2, s2 = diff(arm, "off", sha)
        ok1, ok2 = m1 >= -2 * s1, m2 <= 2 * s2
        L.append(f"- {label}: (1) xG for vs off {m1:+.3f} ± {s1:.3f} -> {'not lower by > 2 SE 🟢' if ok1 else 'lower by > 2 SE 🔴'}; "
                 f"(2) shots against vs off {m2:+.3f} ± {s2:.3f} -> {'not higher by > 2 SE 🟢' if ok2 else 'higher by > 2 SE 🔴'}; "
                 f"**{'PASS 🟢' if ok1 and ok2 else 'FAIL 🔴'}**")
    m, s_ = diff("mind_anchor", "mind_att", xga)
    L.append(f"- Mechanism (no pass mark): xG against, anchors - attack only: {m:+.3f} ± {s_:.3f}")
    m, s_ = diff("mind_anchor", "mind_att", sha)
    L.append(f"- Mechanism (no pass mark): shots against, anchors - attack only: {m:+.3f} ± {s_:.3f}")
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
    L = summarise(by) + verdicts(by)
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
