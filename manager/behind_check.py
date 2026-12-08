"""Behind-the-line check (2026-12-07): does the keeper's known limitation (v3 doesn't sweep) drive
which styles concede?

    PYTHONPATH=. python -m manager.behind_check runs/manager_ai/final.jsonl [more.jsonl ...]

Reads matches written by manager.eval_ai (rows carry "shots_against": one entry per shot by the
opponent, recorded by manager.ai_env at the moment of the shot):
  style      our style in force when the shot was taken
  goal_side  our outfield players nearer our goal than the ball (x below the ball's x)
  keeper_m   our keeper's distance from his goal line, metres
  xg         the shot's xG (value/xg_table.json)
  goal       the shot became a goal against

A shot is "in behind" when at most one outfield player is goal-side of the ball: the attacker
got past the line and the keeper is the last defender (the situation a sweeping keeper is for).
Descriptive check, no pass mark: per style, shots and goals against, the share in behind, and the
keeper's mean distance from his line on those shots. SE of shares over matches (shots in one
match are not independent).
"""

from __future__ import annotations

import json
import sys

import numpy as np

IN_BEHIND = 1


def main(paths):
    from manager.ai_env import NAMES
    rows = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    rows = [r for r in rows if "shots_against" in r]
    print(f"{len(rows)} matches with shot records ({', '.join(sorted({r['kind'] for r in rows}))})\n")
    print("| style | shots against | in behind | goals against | goals in behind | keeper m (in behind) | xG per shot in behind / other |")
    print("|---|---|---|---|---|---|---|")
    for st in NAMES:
        per_match, n_s, n_g, n_gb, kd, xb, xo = [], 0, 0, 0, [], [], []
        for r in rows:
            s = [e for e in r["shots_against"] if e["style"] == st]
            if not s:
                continue
            b = [e["goal_side"] <= IN_BEHIND for e in s]
            per_match.append(np.mean(b))
            n_s += len(s)
            n_g += sum(e["goal"] for e in s)
            n_gb += sum(e["goal"] for e, x in zip(s, b) if x)
            kd += [e["keeper_m"] for e, x in zip(s, b) if x]
            xb += [e["xg"] for e, x in zip(s, b) if x]
            xo += [e["xg"] for e, x in zip(s, b) if not x]
        if not per_match:
            print(f"| {st} | 0 | | | | | |")
            continue
        pm = np.array(per_match)
        se = pm.std(ddof=1) / np.sqrt(len(pm)) if len(pm) > 1 else float("nan")
        mean = lambda v: f"{np.mean(v):.2f}" if v else "-"
        print(f"| {st} | {n_s} | {pm.mean():.0%} ± {se:.0%} | {n_g} | {n_gb} | {mean(kd)} | {mean(xb)} / {mean(xo)} |")


if __name__ == "__main__":
    main(sys.argv[1:])
