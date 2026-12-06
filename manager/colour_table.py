"""Tactic-check table with a 🟢 / 🔴 on every metric that has a good direction.

    PYTHONPATH=. python -m manager.colour_table runs/tactic_check_v4_32/matches.jsonl

Rule: 🟢 = as good as the game's AI team (the "ai" row) or better, allowing 1 standard error;
🔴 = worse. Shape metrics (where we defend, back line, width) get no colour: higher or wider is
not better in itself, it depends on the tactic.
"""

from __future__ import annotations

import json
import sys

import numpy as np

TEAMS = ("ai", "high_press", "low_block", "possession", "counter", "wing_play", "false_nine")
# metric, column title, +1 higher is better / -1 lower is better / 0 no colour, percent?
METRICS = [("gd", "Goal diff", +1, False), ("goals_for", "Goals for", +1, False),
           ("goals_against", "Goals against", -1, False), ("shots_for", "Shots for", +1, False),
           ("shots_against", "Shots against", -1, False), ("possession", "Possession", +1, True),
           ("regains", "Balls won back", +1, False), ("regain_m", "Won back at (m)", 0, False),
           ("block_m", "Defend at (m)", 0, False), ("line_m", "Back line (m)", 0, False),
           ("width_m", "Width (m)", 0, False), ("duty_met", "Duty met", 0, True)]


def main():
    rows = [json.loads(line) for line in open(sys.argv[1])]
    for r in rows:
        r["gd"] = r["goals_for"] - r["goals_against"]
    stat = {}
    for t in TEAMS:
        for k, *_ in METRICS:
            v = np.array([r[k] for r in rows if r["team"] == t], float)
            v = v[~np.isnan(v)]
            stat[t, k] = (v.mean(), v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else (np.nan, np.nan)
    n = {t: sum(r["team"] == t for r in rows) for t in TEAMS}
    print("| Team | n | " + " | ".join(m[1] for m in METRICS) + " |")
    print("|---|---|" + "---|" * len(METRICS))
    for t in TEAMS:
        cells = []
        for k, _, sign, pct in METRICS:
            m, se = stat[t, k]
            text = "—" if np.isnan(m) else (f"{100 * m:.0f}%" if pct else f"{m:+.2f}" if k == "gd" else f"{m:.1f}")
            if sign and t != "ai" and not np.isnan(m):
                ref, ref_se = stat["ai", k]
                good = sign * (m - ref) >= -np.hypot(se, ref_se)
                text = ("🟢 " if good else "🔴 ") + text
            cells.append(text)
        print(f"| {t} | {n[t]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
