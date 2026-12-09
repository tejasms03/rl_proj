"""SCREEN (spare seeds, counts nothing), 2026-12-08: do the three styles cover the new habits?

    PYTHONPATH=ops/local/engine_habit4:upstream:. nice -n 19 python -m manager.style_habit_screen --habits dribbler quick_counter

Ours: default, gegen, lowblock (setters exactly as manager/low_block_test.py, imported, not changed).
Theirs: a habit on all 10 outfield players. Per habit: each style's net xG (for - against) minus
default's, paired by seed; and low block minus gegenpress. Output runs/style_habit_screen/.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/style_habit_screen")
SEEDS = list(range(11101, 11125))


def _run(job):
    from manager import low_block_test as t
    t.OUT = OUT
    return t._run(job)


def summarise(rows, habits):
    by = {(r["seed"], r["ours"], r["theirs"]): r for r in rows}
    net = lambda r: r["xg_for"] - r["xg_against"]
    L = [f"# Style vs habit screen (spare seeds {SEEDS[0]}-{SEEDS[-1]}, paired by seed, mean ± SE over matches)", "",
         "| habit | gegen - default (↑) | lowblock - default (↑) | lowblock - gegen | gd gegen - default | gd lowblock - default |",
         "|---|---|---|---|---|---|"]
    for h in habits:
        def d(a, b, f):
            v = [f(by[s, a, h]) - f(by[s, b, h]) for s in SEEDS if (s, a, h) in by and (s, b, h) in by]
            if len(v) < 2:
                return "n/a"
            v = np.asarray(v)
            m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            mk = "**" if abs(m) > 2 * se else ""
            return f"{mk}{m:+.2f} ± {se:.2f}{mk} ({len(v)})"
        gd = lambda r: r["gd"]
        L.append(f"| {h} | {d('gegen','default',net)} | {d('lowblock','default',net)} | {d('lowblock','gegen',net)} | {d('gegen','default',gd)} | {d('lowblock','default',gd)} |")
    L.append("\nBold: beyond 2 SE. Net = xG for - xG against.")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--habits", nargs="+", required=True)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "matches.jsonl"
    rows = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    done = {(r["seed"], r["ours"], r["theirs"]) for r in rows}
    jobs = [(s, o, h) for h in a.habits for s in SEEDS for o in ("default", "gegen", "lowblock")
            if (s, o, h) not in done]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            rows.append(r)
            with open(log, "a") as f:
                f.write(json.dumps(r) + "\n")
    habits = sorted({r["theirs"] for r in rows})
    s = summarise(rows, habits)
    (OUT / "summary.md").write_text(s + "\n")
    print(s)


if __name__ == "__main__":
    main()
