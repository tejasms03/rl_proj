"""Plan step 2: goal-difference gap between every pair of tactics, with its standard error.

    PYTHONPATH=. python -m manager.tactic_gaps runs/tactic_check_v4/matches.jsonl

Goal difference per match = goals for - goals against. Gap = mean(A) - mean(B); SE from the two
tactics' standard errors (unpaired: same seeds, but the games diverge from the first step).
A ✓ marks a gap larger than 2 SE. Pass mark (manager/PLAN.md, phase A): at least one ✓.
"""

from __future__ import annotations

import itertools
import json
import sys

import numpy as np

TACTICS = ("high_press", "low_block", "possession", "counter", "wing_play", "false_nine")


def main():
    rows = [json.loads(line) for line in open(sys.argv[1])]
    gd = {t: np.array([r["goals_for"] - r["goals_against"] for r in rows if r["team"] == t], float)
          for t in TACTICS + ("ai",)}
    stat = {t: (v.mean(), v.std(ddof=1) / np.sqrt(len(v)), len(v)) for t, v in gd.items() if len(v) > 1}
    print("| tactic | n | goal difference |\n|---|---|---|")
    for t, (m, se, n) in sorted(stat.items(), key=lambda kv: -kv[1][0]):
        print(f"| {t} | {n} | {m:+.2f} ± {se:.2f} |")
    print("\n| A | B | gap A − B | SE | > 2 SE |\n|---|---|---|---|---|")
    hits = 0
    pairs = [(a, b) for a, b in itertools.combinations(TACTICS, 2) if a in stat and b in stat]
    for a, b in sorted(pairs, key=lambda p: -abs(stat[p[0]][0] - stat[p[1]][0])):
        d = stat[a][0] - stat[b][0]
        se = float(np.hypot(stat[a][1], stat[b][1]))
        ok = abs(d) > 2 * se
        hits += ok
        print(f"| {a} | {b} | {d:+.2f} | {se:.2f} | {'🟢' if ok else '🔴'} |")
    print(f"\n{hits} of {len(pairs)} pairs differ by > 2 SE → phase A pass mark: "
          f"**{'PASS' if hits else 'FAIL'}** (no correction for testing {len(pairs)} pairs at once)")


if __name__ == "__main__":
    main()
