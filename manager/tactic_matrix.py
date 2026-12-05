"""Plan step 5: goal difference per tactic x opponent level (2026-12-02).

    PYTHONPATH=. python -m manager.tactic_matrix easy=runs/tactic_easy normal=runs/tactic_check_v4_32 \\
        hard=runs/tactic_hard

Each cell: mean goal difference per match ± SE (over matches). ⭐ = best tactic in that column.
Pairs listed: within a column, the best tactic against each other tactic, 🟢 when > 2 SE.
Pass mark (PLAN.md, B): the best tactic differs between columns, with its gap > 2 SE there.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TACTICS = ("high_press", "low_block", "possession", "counter", "wing_play", "false_nine")


def load(folder):
    rows = [json.loads(line) for line in open(Path(folder) / "matches.jsonl")]
    out = {}
    for t in ("ai",) + TACTICS:
        gd = np.array([r["goals_for"] - r["goals_against"] for r in rows if r["team"] == t], float)
        if len(gd) > 1:
            out[t] = (gd.mean(), gd.std(ddof=1) / np.sqrt(len(gd)), len(gd), gd)
    return out


def main():
    cols = [a.split("=", 1) for a in sys.argv[1:]]
    data = {name: load(folder) for name, folder in cols}
    names = [c[0] for c in cols]
    best = {c: max((t for t in TACTICS if t in data[c]), key=lambda t: data[c][t][0]) for c in names}
    print("| team | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for t in ("ai",) + TACTICS:
        cells = []
        for c in names:
            if t not in data[c]:
                cells.append("—")
                continue
            m, se, n, _ = data[c][t]
            cells.append(f"{m:+.2f} ± {se:.2f} ({n}){' ⭐' if best[c] == t else ''}")
        print(f"| {t} | " + " | ".join(cells) + " |")
    print("\n⭐ = best of the six tactics in that column (ai = all outfield players on the game's AI, "
          "for reference)\n")
    print("| column | best | vs | gap | SE | > 2 SE |\n|---|---|---|---|---|---|")
    hits = []
    for c in names:
        b = best[c]
        for t in TACTICS:
            if t == b or t not in data[c]:
                continue
            d = data[c][b][0] - data[c][t][0]
            se = float(np.hypot(data[c][b][1], data[c][t][1]))
            ok = d > 2 * se
            hits += [(c, b, t)] if ok else []
            print(f"| {c} | {b} | {t} | {d:+.2f} | {se:.2f} | {'🟢' if ok else '🔴'} |")
    differs = len(set(best.values())) > 1
    print(f"\nBest tactic per column: {best}. Best-vs-other pairs over 2 SE: {len(hits)}. "
          f"Pass mark (best tactic differs between columns, with a > 2 SE gap): "
          f"**{'PASS' if differs and hits else 'FAIL'}**")


if __name__ == "__main__":
    main()
