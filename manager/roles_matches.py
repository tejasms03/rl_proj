"""Roles by real position, whole matches (2026-12-08). Pre-registration: runs/roles_matches/PREREGISTERED.md.

    PYTHONPATH=ops/local/engine_roles:upstream:. python -m manager.roles_matches --jobs 6

Engine lib_roles (inert-checked). The scenario's role labels do not match the formation spots, and
the engine picks each player's off-the-ball routine, default mindset and positioning tweaks from the
label: centre-back 2 (label CF) ran the striker routine with mindset 1.0, striker 9 (label CM) the
midfield routine, mid 5 (label CB) the defender routine. set_position_roles (our side only) takes
every one of these from the formation spot. set_mindset_positioning lets a Python mindset drive
positioning too (before, positioning read the label only, so anchors changed no one's dropping).
Arms:
  off          no lever
  roles        set_position_roles(left)
  roles_mind   roles + set_mindset_positioning(left) + mindset 1.0 on 7, 8, 9, 10 and 0.25 on 6, 1, 4
Seeds 10801-10928. Whole matches as manager/slotfix_matches.py.
Mechanism per match: centre-back 2 minus centre-back 3 height (m) while they have the ball.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/roles_matches")
SEEDS = list(range(10801, 10929))
ARMS = ("off", "roles", "roles_mind")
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
            if arm in ("roles", "roles_mind"):
                u.set_position_roles("left", True)
            if arm == "roles_mind":
                u.set_mindset_positioning("left", True)
                for s in ATT:
                    u.set_mindset("left", s, 1.0)
                for s in ANCHORS:
                    u.set_mindset("left", s, 0.25)

    ai_env.AIManagerEnv._apply = _apply
    if not hasattr(ai_env.AIManagerEnv, "_track_upstream"):
        ai_env.AIManagerEnv._track_upstream = ai_env.AIManagerEnv._track
    _t0 = ai_env.AIManagerEnv._track_upstream
    gap = []

    def _track(self, raw):
        _t0(self, raw)
        if int(raw["ball_owned_team"]) == 1 and int(raw["game_mode"]) == 0:
            gap.append((raw["left_team"][2][0] - raw["left_team"][3][0]) * 52.5)

    ai_env.AIManagerEnv._track = _track
    r = ai_env.play_fixed(seed, "compact", end_stalls=False, stall_breaker=False)
    r["cb_gap_m"] = float(np.mean(gap)) if gap else None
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
            ("shots against", lambda r: r["shots_against"]),
            ("CB2 - CB3 height, m (they have it)", lambda r: r["cb_gap_m"] if r["cb_gap_m"] is not None else np.nan))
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
    sha = lambda r: r["shots_against"]
    L = ["", "## Verdicts (pass marks frozen in PREREGISTERED.md)", ""]
    m1, s1 = diff("roles", "off", sha)
    m2, s2 = diff("roles", "off", xgf)
    ok1, ok2 = m1 < -2 * s1, m2 >= -2 * s2
    L.append(f"- Roles: (1) shots against vs off {m1:+.3f} ± {s1:.3f} -> {'lower by > 2 SE 🟢' if ok1 else 'not lower by > 2 SE 🔴'}; "
             f"(2) xG for vs off {m2:+.3f} ± {s2:.3f} -> {'not lower by > 2 SE 🟢' if ok2 else 'lower by > 2 SE 🔴'}; "
             f"**{'PASS 🟢' if ok1 and ok2 else 'FAIL 🔴'}**")
    m1, s1 = diff("roles_mind", "roles", xgf)
    m2, s2 = diff("roles_mind", "roles", sha)
    ok1, ok2 = m1 > 2 * s1, m2 <= 2 * s2
    L.append(f"- Mindset with anchors on roles: (1) xG for vs roles {m1:+.3f} ± {s1:.3f} -> {'higher by > 2 SE 🟢' if ok1 else 'not higher by > 2 SE 🔴'}; "
             f"(2) shots against vs roles {m2:+.3f} ± {s2:.3f} -> {'not higher by > 2 SE 🟢' if ok2 else 'higher by > 2 SE 🔴'}; "
             f"**{'PASS 🟢' if ok1 and ok2 else 'FAIL 🔴'}**")
    gap = lambda r: r["cb_gap_m"] if r["cb_gap_m"] is not None else np.nan
    m, s_ = diff("roles", "off", gap)
    L.append(f"- Mechanism (no pass mark): CB2 - CB3 height, roles - off: {m:+.2f} ± {s_:.2f} m")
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
