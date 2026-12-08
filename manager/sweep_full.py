"""Sweep + 1v1 rush test, both arms on one machine (2026-12-08, for Bernard's machine).

Same rule as manager/sweep.py (imported, not copied). Plays, for every style in STYLES and seed in
SEEDS (8001-8032): keeper v3 alone (sweep=False) and sweep + rush on. Both arms on the same machine,
so the pairing doesn't depend on two machines playing a seed identically.

  PYTHONPATH=upstream:. python -m manager.sweep_full play --jobs <cores>   # resumes
  PYTHONPATH=upstream:. python -m manager.sweep_full report
  PYTHONPATH=upstream:. python -m manager.sweep_full sealed --jobs <cores> # only if Q2 passes
"""
import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

from manager.sweep import SEEDS, STYLES, _play

OUT = Path("runs/sweep_full")
SEALED = list(range(8101, 8133))


def _arms(seeds):
    return [(s, st, on, on) for st in STYLES for s in seeds for on in (False, True)]


def play(jobs, seeds=SEEDS, name="matches.jsonl"):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / name
    done = set()
    if f.exists():
        done = {(r["seed"], r["style"], r["rush"]) for r in map(json.loads, f.read_text().splitlines())}
    todo = [j for j in _arms(seeds) if (j[0], j[1], j[3]) not in done]
    print(f"{len(todo)} matches to play", flush=True)
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(jobs, mp_context=ctx) as pool:
        for i, fut in enumerate(concurrent.futures.as_completed([pool.submit(_play, j) for j in todo]), 1):
            with open(f, "a") as fh:
                fh.write(json.dumps(fut.result()) + "\n")
            if i % 16 == 0:
                print(f"{i}/{len(todo)}", flush=True)


def _ms(d):
    d = np.asarray(d, float)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def report(name="matches.jsonl", out="summary.md"):
    rows = {(r["seed"], r["style"], r["rush"]): r for r in map(json.loads, open(OUT / name))}
    seeds = sorted({k[0] for k in rows})
    L = [f"# Sweep + 1v1 rush vs keeper v3 alone, paired seeds {seeds[0]}-{seeds[-1]} (one machine)", "",
         "| our style | n | GD off | GD on | against: on - off | behind goals: on - off | sweeps/match | rushes/match | GD vs compact (on) |",
         "|---|---|---|---|---|---|---|---|---|"]
    q1_help, q1_harm, q2 = [], [], []
    for st in STYLES:
        ss = [s for s in seeds if (s, st, False) in rows and (s, st, True) in rows]
        if len(ss) < 2:
            continue
        on = [rows[(s, st, True)] for s in ss]
        off = [rows[(s, st, False)] for s in ss]
        ag, ag_se = _ms([a["against"] - b["against"] for a, b in zip(on, off)])
        bg, bg_se = _ms([a["behind_goals"] - b["behind_goals"] for a, b in zip(on, off)])
        if ag < -2 * ag_se:
            q1_help.append(st)
        if ag > 2 * ag_se:
            q1_harm.append(st)
        vc = "-"
        cs = [s for s in ss if (s, "compact", True) in rows]
        if st != "compact" and len(cs) > 1:
            g, g_se = _ms([rows[(s, st, True)]["gd"] - rows[(s, "compact", True)]["gd"] for s in cs])
            vc = f"{g:+.2f} ± {g_se:.2f}"
            if g > 2 * g_se:
                q2.append(st)
        L.append(f"| {st} | {len(ss)} | {np.mean([r['gd'] for r in off]):+.2f} | {np.mean([r['gd'] for r in on]):+.2f} | "
                 f"{ag:+.2f} ± {ag_se:.2f} | {bg:+.2f} ± {bg_se:.2f} | {np.mean([r['sweeps'] for r in on]):.2f} | "
                 f"{np.mean([r['rushes'] for r in on]):.2f} | {vc} |")
    L += ["", f"Q1 helps (against lower by > 2 SE): {q1_help or 'none'}",
          f"Q1 safety (against higher by > 2 SE): {q1_harm or 'none'}",
          f"Q1: {'PASS' if q1_help and not q1_harm else 'FAIL'}",
          f"Q2 (beats compact by > 2 SE, rush on): {q2 or 'none'} -> {'PASS, run sealed' if q2 else 'FAIL'}"]
    (OUT / out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("play", "report", "sealed", "sealed_report"))
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.phase == "play":
        play(a.jobs)
    if a.phase in ("play", "report"):
        report()
    if a.phase == "sealed":
        play(a.jobs, SEALED, "sealed.jsonl")
    if a.phase in ("sealed", "sealed_report"):
        report("sealed.jsonl", "sealed_summary.md")


if __name__ == "__main__":
    main()
