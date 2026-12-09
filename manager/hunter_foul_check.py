"""Piece B: who takes the free kick when a counter-press window ends by a foul?

Two rules disagree on the same engine: "the next team on the ball" (window_measures) and "the
team of the player nearest the ball at the whistle" (HunterTask, after D1). Ground truth here:
the team of the player nearest the ball on the last step of that set piece (the taker has walked
in). Reads the m_*.npz traces of manager/hunter_baseline.py; no engine.

    PYTHONPATH=upstream:. python -m manager.hunter_foul_check --npz runs/hunters/train/npz
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

MX, MY = 54.4, 83.6
FOUL_MODES = (3, 6)
NAME = {0: "ours", 1: "theirs", -1: "none"}


def nearest(d, i):
    b = d["ball"][i, :2]
    do = np.hypot((d["left"][i, :, 0] - b[0]) * MX, (d["left"][i, :, 1] - b[1]) * MY).min()
    dt = np.hypot((d["right"][i, :, 0] - b[0]) * MX, (d["right"][i, :, 1] - b[1]) * MY).min()
    return (0 if do < dt else 1), float(do), float(dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=Path("runs/hunters/train/npz"))
    a = ap.parse_args()
    tab, dist, lens, n = Counter(), {"whistle": [], "last": []}, [], 0
    for f in sorted(a.npz.glob("m_*.npz")):
        d = dict(np.load(f))
        mode, ot = d["game_mode"], d["owned_team"]
        for w in d["windows"].reshape(-1, 7):
            if int(w[5]) != 5:                       # END_REASONS.index("foul")
                continue
            i0 = int(w[1]) - 1
            if mode[i0] not in FOUL_MODES:
                continue
            i1 = i0
            while i1 + 1 < len(mode) and mode[i1 + 1] in FOUL_MODES:
                i1 += 1
            at_whistle, do0, dt0 = nearest(d, i0)
            taker, do1, dt1 = nearest(d, i1)
            nxt = next((int(t) for t in ot[i1 + 1:] if t != -1), -1)
            tab[(NAME[taker], NAME[at_whistle], NAME[nxt])] += 1
            dist["whistle"].append(min(do0, dt0)); dist["last"].append(min(do1, dt1))
            lens.append(i1 - i0 + 1)
            n += 1
    if not n:
        raise SystemExit("no hay ventanas terminadas en falta")
    print(f"# Fouls that end a counter-press window: who takes the kick (n = {n})\n")
    print("| Taker (nearest on the set piece's last step) | Nearest at the whistle | Next team on the ball | n |")
    print("|---|---|---|---|")
    for k, v in sorted(tab.items(), key=lambda kv: -kv[1]):
        print(f"| {k[0]} | {k[1]} | {k[2]} | {v} |")
    ok_w = sum(v for k, v in tab.items() if k[0] == k[1]) / n
    ok_n = sum(v for k, v in tab.items() if k[0] == k[2]) / n
    ours = sum(v for k, v in tab.items() if k[0] == "theirs") / n
    print(f"\nAgrees with the taker: nearest at the whistle {ok_w:.2f}, next team on the ball {ok_n:.2f}.")
    print(f"Foul of ours (they take it): {ours:.2f} of these fouls.")
    print(f"Nearest player to the ball, median m: at the whistle {np.median(dist['whistle']):.1f}, "
          f"on the last step {np.median(dist['last']):.1f}. Set piece length, median steps: {int(np.median(lens))}.")


if __name__ == "__main__":
    main()
