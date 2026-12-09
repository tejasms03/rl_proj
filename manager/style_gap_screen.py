"""SCREEN (spare seeds, counts nothing), 2026-12-08: does the best style change with the strength gap?

    PYTHONPATH=ops/local/engine_habit5:upstream:. nice -n 19 python -m manager.style_gap_screen --jobs 6

Ours: default, gegen, lowblock (setters exactly as manager/low_block_test.py, imported, not changed).
Theirs: dribbler, quick_counter, through_ball on all 10 outfield players. Gaps: "weaker" = ours 0.5 v
theirs 0.95; "stronger" = ours 0.95 v theirs 0.5 (difficulty scales every player's stats). Equal
strength (0.95 v 0.95) comes from runs/style_habit_screen (same seeds 11101-11124).
Output runs/style_gap_screen/<gap>/ and runs/style_gap_screen/summary.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

ROOT = Path("runs/style_gap_screen")
SEEDS = list(range(11101, 11125))
HABITS = ("dribbler", "quick_counter", "through_ball")
GAPS = {"weaker": (0.5, 0.95), "stronger": (0.95, 0.5)}
OURS = ("default", "gegen", "lowblock")


def _run(job):
    seed, ours, theirs, gap = job
    left, right = GAPS[gap]
    from outfield import env as oe
    if not hasattr(oe.OutfieldEnv, "_init0"):
        oe.OutfieldEnv._init0 = oe.OutfieldEnv.__init__

    def init(self, *a, config=None, **k):
        config = dict(config or {})
        config["left_team_difficulty"], config["right_team_difficulty"] = left, right
        oe.OutfieldEnv._init0(self, *a, config=config, **k)

    oe.OutfieldEnv.__init__ = init
    from manager import low_block_test as t
    t.OUT = ROOT / gap
    r = t._run((seed, ours, theirs))
    r["gap"] = gap
    return r


def summarise():
    rows = []
    for gap in GAPS:
        f = ROOT / gap / "matches.jsonl"
        if f.exists():
            rows += [json.loads(l) for l in f.read_text().splitlines()]
    eq = Path("runs/style_habit_screen/matches.jsonl")
    if eq.exists():
        rows += [dict(json.loads(l), gap="equal") for l in eq.read_text().splitlines()]
    by = {(r["gap"], r["seed"], r["ours"], r["theirs"]): r for r in rows}
    net = lambda r: r["xg_for"] - r["xg_against"]
    L = ["# Style vs habit vs strength gap (SCREEN, spare seeds 11101-11124, paired by seed, mean ± SE over matches)", "",
         "weaker = ours 0.5 v theirs 0.95; equal = 0.95 v 0.95; stronger = 0.95 v 0.5. Net = xG for - xG against.", "",
         "| habit | gap | gegen - default (↑) | lowblock - default (↑) | lowblock - gegen | gd gegen | gd lowblock | gd default |",
         "|---|---|---|---|---|---|---|---|"]
    for h in sorted({r["theirs"] for r in rows}):
        for gap in ("weaker", "equal", "stronger"):
            def d(a, b):
                v = [net(by[gap, s, a, h]) - net(by[gap, s, b, h]) for s in SEEDS
                     if (gap, s, a, h) in by and (gap, s, b, h) in by]
                if len(v) < 2:
                    return "n/a"
                v = np.asarray(v); m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
                mk = "**" if abs(m) > 2 * se else ""
                return f"{mk}{m:+.2f} ± {se:.2f}{mk} ({len(v)})"
            def gd(a):
                v = [by[gap, s, a, h]["gd"] for s in SEEDS if (gap, s, a, h) in by]
                return f"{np.mean(v):+.2f}" if v else "n/a"
            L.append(f"| {h} | {gap} | {d('gegen','default')} | {d('lowblock','default')} | {d('lowblock','gegen')} | {gd('gegen')} | {gd('lowblock')} | {gd('default')} |")
    L.append("\nBold: beyond 2 SE. gd columns: mean goal difference per match for that style.")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--habits", nargs="+", default=list(HABITS))
    a = p.parse_args()
    done = set()
    for gap in GAPS:
        (ROOT / gap).mkdir(parents=True, exist_ok=True)
        f = ROOT / gap / "matches.jsonl"
        if f.exists():
            done |= {(json.loads(l)["seed"], json.loads(l)["ours"], json.loads(l)["theirs"], gap)
                     for l in f.read_text().splitlines()}
    jobs = [(s, o, h, g) for g in GAPS for h in a.habits for s in SEEDS for o in OURS if (s, o, h, g) not in done]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            with open(ROOT / r["gap"] / "matches.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
    s = summarise()
    (ROOT / "summary.md").write_text(s + "\n")
    print(s)


if __name__ == "__main__":
    main()
