"""Where low block's attack breaks (2026-12-08, diagnosis on the style screens' saved matches; counts nothing).

For every open-play regain by us (left) in our half, follow the next 10 s link by link and compare styles,
paired by seed and habit, at each strength gap (weaker / equal / stronger). Mean over regains inside a match,
then mean ± SE over matches.

    PYTHONPATH=upstream:. python -m manager.attack_chain
Writes runs/attack_chain/summary.md.
"""
from __future__ import annotations

import glob
import re
from pathlib import Path

import numpy as np

from manager.probe_report import frame

SRC = {"weaker": "runs/style_gap_screen/weaker/npz", "equal": "runs/style_habit_screen/npz",
       "stronger": "runs/style_gap_screen/stronger/npz"}
HABITS = ("dribbler", "quick_counter", "through_ball")
FPS = 10
LINKS = [  # key, label, want
    ("kept2", "1. still ours 2 s after the regain", 1),
    ("pass1", "2. first pass reaches a team-mate (within 10 s)", 1),
    ("pass1_fwd", "3. ...and it goes ≥ 5 m forward", 1),
    ("mid", "4. ball reaches the middle third, still ours", 1),
    ("final", "5. ball reaches the final third, still ours", 1),
    ("shot", "6. our shot within 15 s", 1),
]
CONTEXT = [
    ("x0", "regain spot, m from our goal line", 0),
    ("press0", "opponents within 5 m of the carrier at the regain", -1),
    ("ahead_us", "our outfield players ahead of the ball at the regain", 1),
    ("near_us", "team-mates within 15 m of the carrier at the regain", 1),
    ("their_behind", "their outfield players goal-side of the ball at the regain", -1),
]


def regains(d):
    ot, op, gm = d["owned_team"], d["owned_player"], d["game_mode"]
    ball = frame(d["ball"][:, :2], 0)
    us, them = frame(d["left"], 0), frame(d["right"], 0)
    shots = [int(s[0]) for s in d["shots"] if int(s[1]) == 0]
    T, last, out = len(ot), -1, []
    for t in range(T):
        if gm[t] != 0:
            last = -1
            continue
        if ot[t] == 0 and last == 1 and ball[t, 0] < 52.5 and t + 15 * FPS < T:
            c = int(op[t])
            r = {"x0": ball[t, 0]}
            r["press0"] = float((np.linalg.norm(them[t, 1:] - us[t, c], axis=1) < 5).sum())
            r["ahead_us"] = float((us[t, 1:, 0] > ball[t, 0]).sum())
            r["near_us"] = float(((np.linalg.norm(us[t, 1:] - us[t, c], axis=1) < 15).sum()) - (c > 0))
            r["their_behind"] = float((them[t, 1:, 0] > ball[t, 0]).sum())
            lost = next((u for u in range(t + 1, min(T, t + 10 * FPS)) if ot[u] == 1 or gm[u] != 0), t + 10 * FPS)
            r["kept2"] = float(lost > t + 2 * FPS)
            p1 = next((u for u in range(t + 1, lost) if ot[u] == 0 and op[u] != c), None)
            r["pass1"] = float(p1 is not None)
            r["pass1_fwd"] = float(p1 is not None and ball[p1, 0] - ball[t, 0] >= 5)
            xs = ball[t:lost, 0]
            r["mid"] = float((xs > 35).any())
            r["final"] = float((xs > 70).any())
            r["shot"] = float(any(t < s <= t + 15 * FPS for s in shots))
            out.append(r)
        if ot[t] in (0, 1):
            last = ot[t]
    return out


def per_match():
    rows = {}
    for gap, folder in SRC.items():
        for f in glob.glob(f"{folder}/m_*.npz"):
            m = re.match(r"m_(\w+?)-(\w+)_(\d+)\.npz", Path(f).name)
            ours, theirs, seed = m.group(1), m.group(2), int(m.group(3))
            if theirs not in HABITS or ours not in ("default", "gegen", "lowblock"):
                continue
            R = regains(dict(np.load(f)))
            if R:
                rows[(gap, ours, theirs, seed)] = {k: np.mean([r[k] for r in R]) for k in R[0]} | {"n": len(R)}
    return rows


def mark(m, se, want):
    if want == 0:
        return ""
    s = m * want
    if abs(m) < 0.5 * se or m == 0:
        return "⚪ "
    if abs(m) > 2 * se:
        return "🟢 " if s > 0 else "🔴 "
    return "↗🟢? " if s > 0 else "↘🔴? "


def main():
    rows = per_match()
    L = ["# Low block's attack, link by link (DIAGNOSIS on screen matches, spare seeds 11101-11124; counts nothing)", "",
         "Open-play regains by us in our half; each link within 10 s while we keep the ball. Per match: mean over its",
         "regains; then low block minus gegenpress, paired by seed and habit (3 habits × 24 seeds = 72 pairs per gap),",
         "mean ± SE over matches. Source: runs/style_gap_screen/{weaker,stronger}/npz, runs/style_habit_screen/npz.", ""]
    for gap in SRC:
        keys = [k for k in rows if k[0] == gap and k[1] == "lowblock"]
        pairs = [(rows[k], rows[(gap, "gegen", k[2], k[3])], rows.get((gap, "default", k[2], k[3])))
                 for k in keys if (gap, "gegen", k[2], k[3]) in rows]
        n_lb = sum(p[0]["n"] for p in pairs); n_g = sum(p[1]["n"] for p in pairs)
        L += [f"## {gap} (ours {'0.5' if gap == 'weaker' else '0.95'} v theirs {'0.5' if gap == 'stronger' else '0.95'}): "
              f"{len(pairs)} pairs; deep regains: low block {n_lb}, gegen {n_g}", "",
              "| link | default | gegen | low block | low block − gegen |", "|---|---|---|---|---|"]
        for key, label, want in LINKS + CONTEXT:
            lb = np.array([p[0][key] for p in pairs]); g = np.array([p[1][key] for p in pairs])
            df = np.array([p[2][key] for p in pairs if p[2]])
            d = lb - g; m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
            arrow = " (want ↑)" if want == 1 else " (want ↓)" if want == -1 else ""
            L.append(f"| {label}{arrow} | {df.mean():.2f} | {g.mean():.2f} | {lb.mean():.2f} | {mark(m, se, want)}{m:+.3f} ± {se:.3f} |")
        L.append("")
    Path("runs/attack_chain").mkdir(parents=True, exist_ok=True)
    Path("runs/attack_chain/summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
