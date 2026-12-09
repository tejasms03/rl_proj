"""Where and how each human habit loses the ball (2026-12-09). Analysis of saved SCREEN matches, counts nothing.

    PYTHONPATH=upstream:. python -m manager.habit_weakness   -> runs/habit_weakness/summary.md

A loss = their team had the ball (last owner) and ours touches it next, in open play. For each loss:
- where: their own third / middle / our third (in their attacking frame), wide (|y| > 14 m) or central;
- how: "pass cut out" (the ball travelled > 5 m loose between their last touch and ours) or
  "dispossessed" (taken off the carrier);
- pressure: our nearest outfield player to their last toucher at that moment, m;
- after: our shot within 15 s (the loss turned into a chance for us).
Matches: our gegen2 (runs/second_ball_screen gg_second + runs/v2prep_screen/A gg_second) and our low block +
counter-press (runs/v2prep_screen/C lowblock_cp), each vs all 6 habits, equal and weaker, seeds 11101-11124.
"""
import glob
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from manager.probe_report import frame

HABITS = ("short_passer", "long_baller", "dribbler", "quick_counter", "through_ball", "crosser")
SRC = {"gegen2": ["runs/second_ball_screen/*/npz/m_gg_second-*.npz", "runs/v2prep_screen/A/*/npz/m_gg_second-*.npz"],
       "lowblock_cp": ["runs/v2prep_screen/C/*/npz/m_lowblock_cp-*.npz"]}


def losses(d, side=1):
    ball = frame(d["ball"][:, :2], side)
    them = frame(d["right"] if side == 1 else d["left"], side)
    us = frame(d["left"] if side == 1 else d["right"], side)
    ot, op, gm = d["owned_team"], d["owned_player"], d["game_mode"]
    shots = [int(s[0]) for s in d["shots"] if int(s[1]) == 1 - side]
    out, last, last_t = [], None, None
    poss_steps = 0
    for t in range(len(ot)):
        if gm[t] != 0:
            last = None
            continue
        if ot[t] == side:
            last, last_t = int(op[t]), t
            poss_steps += 1
        elif ot[t] == 1 - side and last is not None:
            x, y = ball[last_t]
            travel = float(np.linalg.norm(ball[t] - ball[last_t]))
            press = float(np.min(np.linalg.norm(us[last_t, 1:] - them[last_t, last], axis=1)))
            out.append({"zone": "own third" if x < 35 else "middle" if x < 70 else "our third",
                        "wide": abs(y) > 14, "how": "pass cut out" if (t - last_t > 2 and travel > 5) else "dispossessed",
                        "press_m": press, "shot_after": any(t <= s <= t + 150 for s in shots)})
            last = None
        elif ot[t] == 1 - side:
            last = None
    return out, poss_steps


def main():
    per = defaultdict(list)   # (style, habit) -> list of per-match dicts
    for style, pats in SRC.items():
        for pat in pats:
            for f in glob.glob(pat):
                h = re.match(r"m_\w+?-(\w+)_\d+\.npz", Path(f).name).group(1)
                if h not in HABITS:
                    continue
                L, poss = losses(dict(np.load(f)))
                per[(style, h)].append({"n": len(L), "poss_min": poss / 600, "L": L})
    out = ["# Where the human habits lose the ball (analysis of SCREEN matches, counts nothing)", "",
           "Per match, mean ± SE over matches (n). 'Turned into our shot' = we shot within 15 s of winning it.", ""]
    for style in SRC:
        out += [f"## Against our {style}", "",
                "| their habit | balls lost / match | own third | middle | our third | wide share | pass cut out share | dispossessed share | our player within 3 m share | turned into our shot / match |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for h in HABITS:
            M = per[(style, h)]
            if not M:
                continue
            def ms(f):
                v = np.array([f(m) for m in M], float); return f"{v.mean():.2f} ± {v.std(ddof=1) / np.sqrt(len(v)):.2f}"
            share = lambda key, val=True: (lambda m: np.mean([l[key] == val for l in m["L"]]) if m["L"] else 0.0)
            out.append(f"| {h} ({len(M)}) | {ms(lambda m: m['n'])} | {ms(lambda m: sum(l['zone'] == 'own third' for l in m['L']))} | "
                       f"{ms(lambda m: sum(l['zone'] == 'middle' for l in m['L']))} | {ms(lambda m: sum(l['zone'] == 'our third' for l in m['L']))} | "
                       f"{ms(share('wide'))} | {ms(share('how', 'pass cut out'))} | {ms(share('how', 'dispossessed'))} | "
                       f"{ms(lambda m: np.mean([l['press_m'] < 3 for l in m['L']]) if m['L'] else 0.0)} | {ms(lambda m: sum(l['shot_after'] for l in m['L']))} |")
        out.append("")
    Path("runs/habit_weakness").mkdir(parents=True, exist_ok=True)
    Path("runs/habit_weakness/summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
