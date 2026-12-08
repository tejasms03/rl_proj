"""Strength test (2026-12-07): does the best style change when we are the weaker or the stronger
team? Pass mark: runs/strength/PREREGISTERED.md.

    PYTHONPATH=upstream:. python -m manager.strength_test main --jobs 8
    PYTHONPATH=upstream:. python -m manager.strength_test sealed --jobs 8
    PYTHONPATH=upstream:. python -m manager.strength_test report

Our side: game AI at 0.5 + keeper v3, one style all match. Opponent: game AI at LEVEL, style drawn
from the match seed. Main: 7 styles x 5 levels x seeds 6001-6024 (840 matches). Sealed: for each
level whose best style on the main seeds is not the overall best, that style vs the overall best
on seeds 6101-6124.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/strength")
OURS = 0.5
LEVELS = (0.3, 0.4, 0.5, 0.6, 0.7)
MAIN = list(range(6001, 6025))
SEALED = list(range(6101, 6125))


def _run(job):
    seed, style, level = job
    from manager.ai_env import play_fixed
    r = play_fixed(seed, style, our_difficulty=OURS, their_difficulty=level)
    r.update(style=style, level=level)
    for k in ("styles", "shots_against"):
        r.pop(k, None)
    return r


def play(jobs, n):
    f = OUT / "matches.jsonl"
    done = set()
    if f.exists():
        done = {(r["seed"], r["style"], r["level"]) for r in map(json.loads, f.read_text().splitlines())}
    todo = [j for j in jobs if j not in done]
    print(f"{len(todo)} matches to play", flush=True)
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(n, mp_context=ctx) as pool:
        futs = [pool.submit(_run, j) for j in todo]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            with open(f, "a") as fh:
                fh.write(json.dumps(fut.result()) + "\n")
            if i % 50 == 0:
                print(f"{i}/{len(todo)}", flush=True)


def load():
    return {(r["seed"], r["style"], r["level"]): r["gd"]
            for r in map(json.loads, (OUT / "matches.jsonl").read_text().splitlines())}


def names():
    from manager.ai_env import NAMES
    return NAMES


def stat(gd, a, b, level, seeds):
    d = np.array([gd[(s, a, level)] - gd[(s, b, level)] for s in seeds], float)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def picks(gd):
    N = names()
    overall = max(N, key=lambda st: np.mean([gd[(s, st, l)] for s in MAIN for l in LEVELS]))
    best = {l: max(N, key=lambda st: np.mean([gd[(s, st, l)] for s in MAIN])) for l in LEVELS}
    return overall, best


def report():
    gd, N = load(), names()
    overall, best = picks(gd)
    L = ["# Strength test: result", "", "Pass mark: `PREREGISTERED.md`. Our side 0.5 (AI + keeper v3), one style all match;",
         "GD per match, mean over seeds 6001-6024 (SE ~ shown per column).", "",
         "| our style | " + " | ".join(f"vs {l}" for l in LEVELS) + " |", "|---|" + "---|" * len(LEVELS)]
    for st in N:
        cells = []
        for l in LEVELS:
            x = np.array([gd[(s, st, l)] for s in MAIN], float)
            cells.append(f"{x.mean():+.2f} ± {x.std(ddof=1) / np.sqrt(len(x)):.2f}")
        L.append(f"| {st} | " + " | ".join(cells) + " |")
    L += ["", f"Overall best style (all levels): **{overall}**", ""]
    verdict = []
    for l in LEVELS:
        b = best[l]
        if b == overall:
            L.append(f"- vs {l}: best is {overall} (no switch candidate)")
            continue
        m, se = stat(gd, b, overall, l, MAIN)
        line = f"- vs {l}: best is {b}, {m:+.2f} ± {se:.2f} over {overall} on main seeds"
        if all((s, b, l) in gd and (s, overall, l) in gd for s in SEALED):
            m2, se2 = stat(gd, b, overall, l, SEALED)
            ok = m2 > 2 * se2
            verdict.append(ok)
            line += f"; sealed {m2:+.2f} ± {se2:.2f} -> {'PASS 🟢' if ok else 'FAIL 🔴'}"
        else:
            line += "; sealed not played yet"
        L.append(line)
    L += ["", f"**Verdict: {'PASS 🟢 (the best style depends on strength)' if any(verdict) else 'FAIL 🔴 (one style is best at every strength)'}**"]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("main", "sealed", "report"))
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.phase == "main":
        play([(s, st, l) for st in names() for l in LEVELS for s in MAIN], a.jobs)
    elif a.phase == "sealed":
        overall, best = picks(load())
        jobs = []
        for l in LEVELS:
            if best[l] != overall:
                jobs += [(s, st, l) for s in SEALED for st in (best[l], overall)]
        play(jobs, a.jobs)
    report()


if __name__ == "__main__":
    main()
