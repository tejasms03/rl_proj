"""Piece B, step 2b: how the engine's counter-press windows end, read from saved traces.

No engine needed: reads the m_*.npz written by manager/hunter_baseline.py (run_match traces).
Every window gets one label. The trace has no tackle actions, so "close" is a distance proxy:
a hunter came within CLOSE_M of the ball during the window.

    PYTHONPATH=upstream:. python -m manager.hunter_failures --npz runs/hunters/train/npz

Diagnostic, pooled over windows (n in the table); the headline numbers stay in summary.md.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

MX, MY = 52.5, 83.6          # metres per unit, as manager/policy_runner.py
CLOSE_M = 2.0                # a hunter this near the ball could have challenged
LOOSE_STEPS = 3              # ball free this long before our regain = intercepted, not tackled
REASONS = ("open", "won_back", "play_stopped", "time", "match_end", "foul")
MODES = {1: "kick-off", 2: "goal kick", 3: "free kick", 4: "corner", 5: "throw-in", 6: "penalty"}
LABELS = ("won: hunter, off the carrier", "won: hunter, loose ball or pass cut",
          "won: other outfield player", "won: our keeper",
          "foul: ours", "foul: theirs",
          "time: bypassed (ball behind all 3 hunters)", "time: a hunter got close, not won",
          "time: no hunter got close",
          "stopped: ball ours", "stopped: ball theirs", "stopped: goal against")


def _next_team(ot, i):
    for t in ot[i:]:
        if t != -1:
            return int(t)
    return -1


def label_windows(d):
    """One (label, info) per window of a match trace; match_end windows are skipped."""
    w = np.asarray(d["windows"]).reshape(-1, 7)
    ot, ball, left = np.asarray(d["owned_team"]), np.asarray(d["ball"]), np.asarray(d["left"])
    right = np.asarray(d["right"])
    mode, score = np.asarray(d["game_mode"]), np.asarray(d["score"])
    out = []
    for start, end, a, b, c, why, won_by in w:
        why = REASONS[int(why)]
        if why == "match_end":
            continue
        i0, i1 = max(int(start) - 1, 0), int(end) - 1
        slots = [s for s in (a, b, c) if s >= 0]
        bxy = ball[i0:i1 + 1, :2]
        hd = np.hypot((left[i0:i1 + 1][:, slots, 0] - bxy[:, None, 0]) * MX,
                      (left[i0:i1 + 1][:, slots, 1] - bxy[:, None, 1]) * MY)
        info = {"min_m": float(hd.min()), "adv_m": float((bxy[0, 0] - bxy[:, 0].min()) * MX),
                "our_third": bool((bxy[:, 0] < -1 / 3).any()), "secs": (i1 - i0) / 10.0}
        if why == "won_back":
            if won_by == 0:
                lab = "won: our keeper"
            elif won_by not in slots:
                lab = "won: other outfield player"
            else:
                free = 0
                for t in ot[i0:i1][::-1]:
                    if t != -1:
                        break
                    free += 1
                lab = ("won: hunter, loose ball or pass cut" if free >= LOOSE_STEPS
                       else "won: hunter, off the carrier")
        elif why == "foul":
            # ours if they take the kick: the taker is the player nearest the ball at the
            # whistle (manager/hunter_foul_check.py: 105 of 105; "next team on the ball": 0.33)
            b = ball[i1, :2]
            d_ours = np.hypot((left[i1, :, 0] - b[0]) * MX, (left[i1, :, 1] - b[1]) * MY).min()
            d_theirs = np.hypot((right[i1, :, 0] - b[0]) * MX, (right[i1, :, 1] - b[1]) * MY).min()
            lab = "foul: ours" if d_theirs < d_ours else "foul: theirs"
        elif why == "time":
            if bxy[-1, 0] < left[i1, slots, 0].min():
                lab = "time: bypassed (ball behind all 3 hunters)"
            elif info["min_m"] <= CLOSE_M:
                lab = "time: a hunter got close, not won"
            else:
                lab = "time: no hunter got close"
        else:  # play_stopped
            info["mode"] = MODES.get(int(mode[i1]), str(int(mode[i1])))
            if score[i1, 1] > score[i0, 1]:
                lab = "stopped: goal against"
            else:
                lab = "stopped: ball ours" if _next_team(ot, i1 + 1) == 0 else "stopped: ball theirs"
        out.append((lab, info))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=Path("runs/hunters/train/npz"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    files = sorted(a.npz.glob("m_*.npz"))
    if not files:
        raise SystemExit(f"no hay trazas m_*.npz en {a.npz}")
    by = defaultdict(list)
    for f in files:
        m = re.match(r"m_.*-gegen-(.+)_(\d+)\.npz", f.name)
        habit = m.group(1) if m else "?"
        rows = label_windows(dict(np.load(f)))
        by[habit] += rows
        by["all"] += rows
    habits = [h for h in by if h != "all"] + ["all"]
    lines = ["# Hunters: how the engine's counter-press windows end (DeferAI, gegenpress)", "",
             f"{len(files)} matches from `{a.npz}`. Share of windows, pooled (n windows in the "
             f"header). \"Close\" = a hunter within {CLOSE_M:.0f} m of the ball in the window; "
             f"\"loose\" = ball free ≥ {LOOSE_STEPS} steps before our regain.", "",
             "| How the window ends | " + " | ".join(f"{h} (n={len(by[h])})" for h in habits) + " |",
             "|---|" + "---|" * len(habits)]
    for lab in LABELS:
        cells = []
        for h in habits:
            c = Counter(l for l, _ in by[h])
            cells.append(f"{c[lab] / max(len(by[h]), 1):.3f}")
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    lost = [i for l, i in by["all"] if l.startswith("time")]
    won = [i for l, i in by["all"] if l.startswith("won")]
    stops = Counter(i["mode"] for l, i in by["all"] if l.startswith("stopped"))
    med = lambda xs, k: float(np.median([x[k] for x in xs])) if xs else float("nan")
    share = lambda xs, k: float(np.mean([x[k] for x in xs])) if xs else float("nan")
    lines += ["", "## Windows not won in 10 s vs windows won back (all habits)", "",
              "| | Not won in 10 s | Won back |", "|---|---|---|",
              f"| n | {len(lost)} | {len(won)} |",
              f"| Closest a hunter got to the ball, median m | {med(lost, 'min_m'):.1f} | {med(won, 'min_m'):.1f} |",
              f"| Ball's gain toward our goal, median m | {med(lost, 'adv_m'):.1f} | {med(won, 'adv_m'):.1f} |",
              f"| Ball reached our third | {share(lost, 'our_third'):.2f} | {share(won, 'our_third'):.2f} |",
              f"| Window length, median s | {med(lost, 'secs'):.1f} | {med(won, 'secs'):.1f} |",
              "", "Play stopped by: " + (", ".join(f"{k} {v}" for k, v in stops.most_common()) or "none") + "."]
    text = "\n".join(lines) + "\n"
    out = a.out or a.npz.parent / "failures.md"
    out.write_text(text)
    print(text)
    print(f"guardado en {out}")


if __name__ == "__main__":
    main()
