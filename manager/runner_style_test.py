"""Runner x style test (2026-12-08). Pass marks: runs/runner_style/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.runner_style_test --jobs 6 [--stall-breaker]

Our style (7 team styles, fixed all match) x runner (none / left winger slot 10 named all match)
x strength gap (ours - theirs: -0.3 = 0.65 v 0.95, 0 = 0.95 v 0.95, +0.3 = 0.95 v 0.65).
Their style is drawn from the seed. Keeper v3. Main seeds 4601-4632; any style + runner that
beats compact + runner on them is re-played on sealed seeds 4701-4764 (same gap).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/runner_style")
MAIN = list(range(4601, 4633))
SEALED = list(range(4701, 4765))
GAPS = {-0.3: (0.65, 0.95), 0.0: (0.95, 0.95), 0.3: (0.95, 0.65)}
RUNNER = 10
XGD = lambda r: r["xg"][0] - r["xg"][1]   # main measure (2026-12-08 02:10): xG for - against
GD = lambda r: r["gd"]


def _run(job):
    seed, style, runner, gap, breaker = job
    from manager.ai_env import NAMES, AIManagerEnv
    ours, theirs = GAPS[gap]
    env = AIManagerEnv(seed=seed, stall_breaker=breaker, our_difficulty=ours, their_difficulty=theirs)
    env.reset(seed=seed)
    if runner:
        env.env._env.unwrapped.set_runner("left", RUNNER)
    k = NAMES.index(style)
    while True:
        _, _, term, trunc, info = env.step({"tactic": np.array([k])})
        if term or trunc:
            break
    env.close()
    return {"seed": seed, "style": style, "runner": runner, "gap": gap, "breaker": breaker,
            "score": info["score"], "gd": info["score"][0] - info["score"][1], "xg": info["xg"],
            "shots": env.match_shots, "opponent": info["opponent"],
            "stall": bool(info.get("stalled", False))}


def _key(r):
    return (r["seed"], r["style"], r["runner"], r["gap"])


def _execute(jobs, by, log, n):
    jobs = [j for j in dict.fromkeys(jobs) if j[:4] not in by]
    if not jobs:
        return
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(n, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs, chunksize=1):
            by[_key(r)] = r
            with open(log, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)


def _diff(by, seeds, a, b, gap, f=XGD):
    """Paired b - a over seeds where neither match stalled: (mean, se, n)."""
    d = []
    for s in seeds:
        ra, rb = by.get((s, *a, gap)), by.get((s, *b, gap))
        if ra and rb and not ra["stall"] and not rb["stall"]:
            d.append(f(rb) - f(ra))
    d = np.array(d, float)
    return (d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d)) if len(d) > 1 else (np.nan, np.nan, len(d))


def main():
    from manager.ai_env import NAMES
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--stall-breaker", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "matches.jsonl"
    by = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            by[_key(r)] = r
    br = a.stall_breaker
    _execute([(s, st, rn, g, br) for g in GAPS for s in MAIN for st in NAMES for rn in (False, True)],
             by, log, a.jobs)

    base = ("compact", True)
    L = ["# Runner x style test: result", "",
         f"Pass marks: `PREREGISTERED.md` (hash in `frozen.sha256`). Stall breaker {'on' if br else 'off'}. "
         "Main measure: xG difference (xG for - xG against) per match; goal difference reported too. "
         "Paired by seed, mean ± SE over matches; pairs with a stalled match left out.", ""]
    # Q1: style + runner vs compact + runner
    L += ["## Q1: style + runner minus compact + runner, xG difference (main seeds 4601-4632)", "",
          "| style | gap -0.3 | gap 0 | gap +0.3 |", "|---|---|---|---|"]
    winners = []
    for st in NAMES:
        if st == "compact":
            continue
        cells = []
        for g in GAPS:
            m, se, n = _diff(by, MAIN, base, (st, True), g)
            win = m > 2 * se
            if win:
                winners.append((st, g))
            cells.append(f"{m:+.2f} ± {se:.2f} (n {n}){' **>2 SE**' if win else ''}")
        L.append(f"| {st} + runner | " + " | ".join(cells) + " |")
    # sealed re-check
    if winners:
        _execute([(s, st, rn, g, br) for st, g in winners for s in SEALED for rn in (True,)]
                 + [(s, "compact", True, g, br) for _, g in winners for s in SEALED], by, log, a.jobs)
    L += ["", "Sealed re-check (seeds 4701-4764) of each main-seed winner:", ""]
    if not winners:
        L.append("none: no style + runner beat compact + runner by > 2 SE at any gap -> **Q1 FAIL 🔴** "
                 "(compact + runner stays the base)")
    confirmed = []
    for st, g in winners:
        m, se, n = _diff(by, SEALED, base, (st, True), g)
        ok = m > 2 * se
        confirmed += [(st, g)] if ok else []
        L.append(f"- {st} + runner at gap {g:+.1f}: {m:+.2f} ± {se:.2f} (n {n}) -> "
                 f"**{'CONFIRMED 🟢' if ok else 'not confirmed 🔴'}**")
    if winners:
        L.append("")
        L.append(f"**Q1 {'PASS 🟢' if confirmed else 'FAIL 🔴'}**: "
                 + (", ".join(f"{s} at {g:+.1f}" for s, g in confirmed) if confirmed else "no winner held on sealed seeds"))
    L += ["", "Same comparison in goal difference (no pass mark):", "", "| style | gap -0.3 | gap 0 | gap +0.3 |", "|---|---|---|---|"]
    for st in NAMES:
        if st != "compact":
            L.append(f"| {st} + runner | " + " | ".join(
                "{:+.2f} ± {:.2f}".format(*_diff(by, MAIN, base, (st, True), g, f=GD)[:2]) for g in GAPS) + " |")
    # Q2: runner gain wide vs compact
    L += ["", "## Q2: runner gain (runner - none) in xG difference, wide vs compact (main seeds)", "",
          "| gap | compact gain | wide gain | wide - compact |", "|---|---|---|---|"]
    for g in GAPS:
        rows = []
        for s in MAIN:
            rs = [by.get((s, st, rn, g)) for st in ("compact", "wide") for rn in (False, True)]
            if all(r and not r["stall"] for r in rs):
                rows.append((XGD(rs[1]) - XGD(rs[0]), XGD(rs[3]) - XGD(rs[2])))
        r = np.array(rows, float)
        se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
        d = r[:, 1] - r[:, 0]
        ok = d.mean() > 2 * se(d)
        L.append(f"| {g:+.1f} | {r[:,0].mean():+.2f} ± {se(r[:,0]):.2f} | {r[:,1].mean():+.2f} ± {se(r[:,1]):.2f} | "
                 f"{d.mean():+.2f} ± {se(d):.2f} (n {len(d)}) **{'PASS 🟢' if ok else 'FAIL 🔴'}** |")
    # descriptive: every arm's GD, runner effect per style
    L += ["", "## All arms: xG difference / goal difference per match (main seeds, stalls in)", "",
          "| style | runner | gap -0.3 | gap 0 | gap +0.3 |", "|---|---|---|---|---|"]
    for st in NAMES:
        for rn in (False, True):
            cells = []
            for g in GAPS:
                rs = [by[(s, st, rn, g)] for s in MAIN if (s, st, rn, g) in by]
                v, w = np.array([XGD(r) for r in rs], float), np.array([GD(r) for r in rs], float)
                cells.append(f"{v.mean():+.2f} ± {v.std(ddof=1)/np.sqrt(len(v)):.2f} / {w.mean():+.2f} ± {w.std(ddof=1)/np.sqrt(len(w)):.2f}")
            L.append(f"| {st} | {'yes' if rn else 'no'} | " + " | ".join(cells) + " |")
    L += ["", "## Runner effect per style (runner - none: xG difference; GD and xG for in brackets; no pass mark)", "",
          "| style | gap -0.3 | gap 0 | gap +0.3 |", "|---|---|---|---|"]
    for st in NAMES:
        cells = []
        for g in GAPS:
            m, se, n = _diff(by, MAIN, (st, False), (st, True), g)
            mg, sg, _ = _diff(by, MAIN, (st, False), (st, True), g, f=GD)
            mx, sx, _ = _diff(by, MAIN, (st, False), (st, True), g, f=lambda r: r["xg"][0])
            cells.append(f"{m:+.2f} ± {se:.2f} [GD {mg:+.2f} ± {sg:.2f}; xG for {mx:+.2f} ± {sx:.2f}]")
        L.append(f"| {st} | " + " | ".join(cells) + " |")
    stalls = sum(r["stall"] for r in by.values())
    L += ["", f"Matches: {len(by)}, stalled: {stalls}."]
    text = "\n".join(L) + "\n"
    (OUT / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
