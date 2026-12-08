"""Stall-breaker check (2026-12-08): does the engine's stall_breaker option end frozen matches?
Pass mark: runs/stall/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.stall_check --jobs 2

Compact all match, keeper v3, AI 0.95 v 0.95 (opponent style from the seed), no marking or runner
orders, matches always played to full time (end_stalls off, the freeze is only recorded).
  A. Known frozen seeds 4104, 4106, 4209, 4223 (froze with no orders), played with the breaker on.
  B. Seeds 4301-4364, each with the breaker off and on, paired.
A freeze: the ball's path over 300 consecutive open-play steps is under 3 m (manager.ai_env).
Reported with no pass mark: goal difference, goals, shots and xG for and against, on - off.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/stall")
KNOWN = [4104, 4106, 4209, 4223]
SEEDS = list(range(4301, 4365))


def _run(job):
    seed, on = job
    from manager.ai_env import play_fixed
    r = play_fixed(seed, "compact", end_stalls=False, stall_breaker=on)
    r["breaker"] = on
    r.pop("styles")
    r["shots_against"] = len(r["shots_against"])
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "matches.jsonl"
    by = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            by[(r["seed"], r["breaker"])] = r
    jobs = [(s, True) for s in KNOWN] + [(s, b) for s in SEEDS for b in (False, True)]
    jobs = [j for j in jobs if j not in by]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            by[(r["seed"], r["breaker"])] = r
            with open(log, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(r, flush=True)
    known_frozen = [s for s in KNOWN if by[(s, True)]["stalled"]]
    off = [s for s in SEEDS if by[(s, False)]["stalled"]]
    on = [s for s in SEEDS if by[(s, True)]["stalled"]]
    ok = not known_frozen and not on
    se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
    L = ["# Stall-breaker check: result", "",
         "Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Mean ± SE over matches.", "",
         f"A. Known frozen seeds with the breaker on, still frozen: {known_frozen or 'none'} (of {KNOWN})",
         f"B. {len(SEEDS)} paired seeds: frozen with the breaker off {len(off)} {off}; on {len(on)} {on}", "",
         f"**{'PASS 🟢' if ok else 'FAIL 🔴'}** (pass: no freeze in A and none in B with the breaker on)", "",
         "| | breaker off | breaker on | on - off |", "|---|---|---|---|"]
    for name, f in (("goal difference / match", lambda r: r["gd"]),
                    ("goals for / match", lambda r: r["score"][0]),
                    ("goals against / match", lambda r: r["score"][1]),
                    ("xG for / match", lambda r: r["xg"][0]),
                    ("xG against / match", lambda r: r["xg"][1]),
                    ("shots against / match", lambda r: r["shots_against"])):
        x0 = np.array([f(by[(s, False)]) for s in SEEDS], float)
        x1 = np.array([f(by[(s, True)]) for s in SEEDS], float)
        d = x1 - x0
        L.append(f"| {name} | {x0.mean():.3f} ± {se(x0):.3f} | {x1.mean():.3f} ± {se(x1):.3f} | {d.mean():+.3f} ± {se(d):.3f} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
