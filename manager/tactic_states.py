"""Plan step 6: does the best tactic depend on the score? (2026-12-02)

    PYTHONPATH=. python -m manager.tactic_states runs/tactic_states/matches.jsonl

Every match is cut into 10 s windows (the manager's decision interval). Each window is labelled
by the score at its start: behind / level / ahead. Per tactic and state: goal difference per
window, scaled to a full match (x 30 windows = 90 game minutes' worth at our 300 s match length),
with a standard error clustered by match (windows of one match are not independent).

🟢 in the pair table = the two tactics differ by > 2 SE in that state. The question for the manager:
is the best tactic different in different states, with the gap > 2 SE?
"""

from __future__ import annotations

import itertools
import json
import sys

import numpy as np

TACTICS = ("high_press", "low_block", "possession", "counter", "wing_play", "false_nine")
STATES = ("behind", "level", "ahead")
SCALE = 30  # windows per match


def state(diff: int) -> str:
    return "behind" if diff < 0 else "ahead" if diff > 0 else "level"


def rate(rows, tactic, st):
    """Cluster-by-match ratio estimate of goal difference per window, and its SE."""
    gd, n = [], []
    for r in rows:
        if r["team"] != tactic:
            continue
        w = [x for x in r["windows"] if state(x[0]) == st]
        if w:
            gd.append(sum(x[1] - x[2] for x in w))
            n.append(len(w))
    gd, n = np.array(gd, float), np.array(n, float)
    m = len(n)
    if m < 2 or n.sum() == 0:
        return np.nan, np.nan, int(n.sum()), m
    r_hat = gd.sum() / n.sum()
    var = np.sum((gd - r_hat * n) ** 2) / (m * (m - 1) * n.mean() ** 2)
    return r_hat * SCALE, np.sqrt(var) * SCALE, int(n.sum()), m


def main():
    rows = [json.loads(line) for line in open(sys.argv[1])]
    est = {(t, s): rate(rows, t, s) for t in TACTICS for s in STATES}
    print("Goal difference per match-length of play in that state (± SE); windows / matches\n")
    print("| tactic | " + " | ".join(STATES) + " |\n|---|---|---|---|")
    best = {}
    for s in STATES:
        ok = [t for t in TACTICS if not np.isnan(est[t, s][0])]
        best[s] = max(ok, key=lambda t: est[t, s][0]) if ok else None
    for t in TACTICS:
        cells = []
        for s in STATES:
            m, se, nw, nm = est[t, s]
            mark = " ⭐" if best[s] == t else ""
            cells.append("—" if np.isnan(m) else f"{m:+.2f} ± {se:.2f} ({nw} / {nm}){mark}")
        print(f"| {t} | " + " | ".join(cells) + " |")
    print("\n⭐ = best tactic in that state\n")
    print("| state | A | B | gap | SE | > 2 SE |\n|---|---|---|---|---|---|")
    hits = []
    for s in STATES:
        for a, b in itertools.combinations(TACTICS, 2):
            ma, sa, *_ = est[a, s]
            mb, sb, *_ = est[b, s]
            if np.isnan(ma) or np.isnan(mb):
                continue
            d, se = ma - mb, float(np.hypot(sa, sb))
            if abs(d) > 2 * se:
                hits.append((s, a, b))
            if abs(d) > 1.5 * se:
                print(f"| {s} | {a} | {b} | {d:+.2f} | {se:.2f} | {'🟢' if abs(d) > 2 * se else '🔴'} |")
    print("\n(only pairs over 1.5 SE are listed)\n")
    differs = len({best[s] for s in STATES if best[s]}) > 1
    print(f"Pairs over 2 SE: {len(hits)} of {3 * 15} (no correction for testing 45 pairs at once). "
          f"Best tactic per state: {best}. Step 6 pass mark (best tactic differs between states, "
          f"with that gap > 2 SE): **{'PASS' if differs and hits else 'FAIL'}**")


if __name__ == "__main__":
    main()
