"""Crosses ATTEMPTED (2026-12-08): the habit_check `crosses` measure only counted a cross their own
player then controlled in the box. This counts every ball their carrier plays from wide in the final
third (|y| > 14 m, x > 73.8 m in their frame) whose next touch by ANY player, or their shot, is in the
box (x > 92.3 m, |y| < 20 m), within 4 s.

    PYTHONPATH=upstream:. python -m manager.cross_measure
Writes runs/habit_check/cross_attempts.md; exit code 0 if crosser4 moves > 2 SE vs none, else 3.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np

from manager.probe_report import frame


def crosses_attempted(d, side=1):
    ball = frame(d["ball"][:, :2], side)
    ot, op, gm = d["owned_team"], d["owned_player"], d["game_mode"]
    shots = [int(s[0]) for s in d["shots"] if int(s[1]) == side]
    n, t = 0, 0
    T = len(ot)
    while t < T - 1:
        if ot[t] == side and gm[t] == 0 and abs(ball[t, 1]) > 14 and ball[t, 0] > 73.8 and ot[t + 1] != side:
            hit = None
            for u in range(t + 1, min(T, t + 41)):
                if ot[u] >= 0 or u in shots:
                    hit = u
                    break
            if hit is not None and ball[hit, 0] > 92.3 and abs(ball[hit, 1]) < 20:
                n += 1
            t = (hit or t) + 1
            continue
        t += 1
    return n


def main():
    root = Path("runs/habit_check/npz")
    per = {}
    for arm in ("none", "crosser", "crosser2", "crosser3", "crosser4"):
        for f in glob.glob(str(root / f"m_{arm}_*.npz")):
            seed = int(f.rsplit("_", 1)[1].split(".")[0])
            per.setdefault(seed, {})[arm] = crosses_attempted(dict(np.load(f)))
    L = ["# Crosses attempted (their side), arm minus none, paired by seed, mean ± SE over matches", ""]
    base = [v["none"] for v in per.values() if "none" in v]
    L.append(f"- none: {np.mean(base):.2f} per match (n={len(base)})")
    ok = False
    for arm in ("crosser", "crosser2", "crosser3", "crosser4"):
        if not any(arm in v for v in per.values()):
            continue
        d = np.array([v[arm] - v["none"] for v in per.values() if arm in v and "none" in v], float)
        m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        flag = m > 2 * se
        if arm == "crosser4":
            ok = flag
        L.append(f"- {arm} - none: {m:+.2f} ± {se:.2f} (n={len(d)}) -> {'🟢 signature' if flag else '🔴 no signature'}")
    Path("runs/habit_check/cross_attempts.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
