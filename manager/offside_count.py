"""Offside count on the manager's team (2026-12-07): how often is each side caught offside?

    PYTHONPATH=upstream:. python -m manager.offside_count --seeds $(seq 2001 2016) --jobs 8

Each match: manager.ai_env.play_fixed(seed, "compact") (game AI outfield 0.95 + keeper v3 vs
game AI 0.95, opponent style from the seed), in its own process with GRF_LOG_OFFSIDE=1; the
engine prints one line per offside call (referee.cpp, rl_project diagnostics) with the team
(0 = ours, 1 = theirs) and how far the receiver was past the line when the ball was played.
Output: runs/offside/<seed>.log, runs/offside/summary.md.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

OUT = Path("runs/offside")
LINE = re.compile(r"OFFSIDE t=\d+ team=(\d) .*receiver ahead of line by (-?[\d.]+) m")


def one(seed: int) -> Path:
    log = OUT / f"{seed}.log"
    code = f"from manager.ai_env import play_fixed; import json; print('RESULT', json.dumps(play_fixed({seed}, 'compact')))"
    env = {**os.environ, "GRF_LOG_OFFSIDE": "1"}
    with open(log, "w") as f:
        subprocess.run([sys.executable, "-c", code], stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
    return log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(2001, 2017)))
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        logs = list(pool.map(one, a.seeds))
    per = {0: [], 1: []}
    margins = {0: [], 1: []}
    for log in logs:
        text = log.read_text()
        assert "RESULT" in text, f"match did not finish: {log}"
        c = {0: 0, 1: 0}
        for m in LINE.finditer(text):
            t = int(m.group(1))
            c[t] += 1
            margins[t].append(float(m.group(2)))
        for t in (0, 1):
            per[t].append(c[t])
    L = ["# Offside count: compact AI team + keeper v3 vs game AI (0.95 both)", "",
         f"{len(logs)} matches, seeds {a.seeds[0]}-{a.seeds[-1]}. Mean ± SE over matches.", "",
         "| side | offside calls per match | receiver past the line (median, m) | share < 0.5 m |", "|---|---|---|---|"]
    for t, name in ((0, "ours (left)"), (1, "theirs (right)")):
        x = np.array(per[t], float)
        mg = np.array(margins[t])
        med = f"{np.median(mg):.2f}" if len(mg) else "-"
        tight = f"{(mg < 0.5).mean():.0%}" if len(mg) else "-"
        L.append(f"| {name} | {x.mean():.2f} ± {x.std(ddof=1) / np.sqrt(len(x)):.2f} | {med} | {tight} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
