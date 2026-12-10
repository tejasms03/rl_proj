"""gegen2_wing vs gegen2 over every habit x gap (SCREEN, 2026-12-09; marks in docs/gegen2_wing/PREREGISTERED.md).

    RL_OFFSIDE_AWARE=2 PYTHONPATH=ops/local/engine_jockey7:upstream:. nice -n 19 python -m manager.wing_screen --jobs 6
    ... --confirm   (re-runs every green cell on fresh seeds 11225-11248)
    ... --summary

Reuses manager.v2prep_screen's match runner (habit on all their outfield players, difficulty by gap, ours = left).
Signature check: our crosses per match (manager.habit_check, side 0) must go up, or the style isn't wing play.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path

import numpy as np

import manager.v2prep_screen as V

ROOT = Path("runs/gegen2_wing")
SEEDS = list(range(11201, 11225))
SEEDS2 = list(range(11225, 11249))
GAPS = ("equal", "weaker")
HABITS = V.HABITS
ARMS = ("gegen2_wing", "gegen2")   # (arm, base); --arm wing --base default for the standalone style


def _setup(core, arm):
    from manager.style_registry import apply_style
    apply_style(core, arm)


V.ROOT = ROOT
V.setup = _setup


def run(job):
    r = V._run(job)
    from manager.habit_check import habit_measures
    part, seed, arm, habit, gap = job
    d = dict(np.load(ROOT / part / gap / "npz" / f"m_{arm}-{habit}_{seed}.npz"))
    r["crosses_for"] = habit_measures(d, 0)["crosses"]
    return r


def rows():
    out = {}
    for f in ROOT.glob("*/*/matches.jsonl"):
        for l in f.read_text().splitlines():
            r = json.loads(l); out[(r["part"], r["ours"], r["theirs"], r["gap"], r["seed"])] = r
    return out


pts = lambda g: 3 if g > 0 else 1 if g == 0 else 0
MEAS = (("points", lambda p: pts(p["gd"]), 1), ("net xG", lambda p: p["xg_for"] - p["xg_against"], 1),
        ("xG against", lambda p: p["xg_against"], -1), ("goal diff", lambda p: p["gd"], 1),
        ("crosses for", lambda p: p["crosses_for"], 1))


def stats(R, part, habits, gap, seeds, f):
    v = np.array([f(R[(part, ARMS[0], h, gap, s)]) - f(R[(part, ARMS[1], h, gap, s)])
                  for h in habits for s in seeds
                  if (part, ARMS[0], h, gap, s) in R and (part, ARMS[1], h, gap, s) in R], float)
    if len(v) < 2:
        return None
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v)), len(v)


def cell(st, want):
    if st is None:
        return "n/a"
    m, se, n = st
    mk = "⚪ " if abs(m) < 0.5 * se else ("🟢 " if m * want > 0 else "🔴 ") if abs(m) > 2 * se else ("↗🟢? " if m * want > 0 else "↘🔴? ")
    return f"{mk}{m:+.2f} ± {se:.2f} ({n})"


def greens(R):
    g = []
    for h in HABITS:
        for gap in GAPS:
            for name, f, want in MEAS[:3]:
                st = stats(R, "S", (h,), gap, SEEDS, f)
                if st and st[0] * want > 2 * st[1]:
                    g.append((h, gap, name))
    return g


def summary():
    R = rows()
    L = [f"# {ARMS[0]} − {ARMS[1]} (SCREEN; marks in docs/gegen2_wing/PREREGISTERED.md)", "",
         "Paired by seed, mean ± SE over matches (n). Ours = left, their habit on all outfield players.", "",
         "| their habit | gap | " + " | ".join(f"{n} (want {'↑' if w > 0 else '↓'})" for n, _, w in MEAS) + " |",
         "|---|---|" + "---|" * len(MEAS)]
    for gap in GAPS:
        for h in HABITS + ("all",):
            hs = HABITS if h == "all" else (h,)
            L.append(f"| {h} | {gap} | " + " | ".join(cell(stats(R, "S", hs, gap, SEEDS, f), w) for _, f, w in MEAS) + " |")
    L += ["", "## Confirmation of green cells on fresh seeds 11225-11248", "",
          "| their habit | gap | green on | confirmed value | confirmed? |", "|---|---|---|---|---|"]
    for h, gap, name in greens(R):
        f, w = {n: (f, w) for n, f, w in MEAS}[name]
        st = stats(R, "K", (h,), gap, SEEDS2, f)
        ok = st is not None and st[0] * w > 2 * st[1]
        L.append(f"| {h} | {gap} | {name} | {cell(st, w)} | {'YES' if ok else ('not run' if st is None else 'no')} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--arm", default="gegen2_wing"); ap.add_argument("--base", default="gegen2")
    ap.add_argument("--confirm", action="store_true"); ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    global ARMS
    ARMS = (a.arm, a.base)
    if a.summary:
        txt = summary(); (ROOT / f"summary_{a.arm}-{a.base}.md").write_text(txt + "\n"); print(txt); return
    R = rows()
    if a.confirm:
        cells = sorted({(h, g) for h, g, _ in greens(R)})
        jobs = [("K", s, arm, h, g) for h, g in cells for arm in ARMS for s in SEEDS2]
    else:
        jobs = [("S", s, arm, h, g) for h in HABITS for g in GAPS for s in SEEDS for arm in ARMS]
    jobs = [j for j in jobs if (j[0], j[2], j[3], j[4], j[1]) not in R]
    total, done = len(jobs), 0
    with concurrent.futures.ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(run, jobs):
            p = ROOT / r["part"] / r["gap"]; p.mkdir(parents=True, exist_ok=True)
            with open(p / "matches.jsonl", "a") as fh:
                fh.write(json.dumps(r) + "\n")
            done += 1
            print(f"{done} of {total} matches done", flush=True)


if __name__ == "__main__":
    main()
