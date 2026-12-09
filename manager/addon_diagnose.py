"""Diagnose the two add-ons that conceded more (SCREEN data, runs/addon_screen vs runs/style_habit_screen), 2026-12-08.

    PYTHONPATH=upstream:. python -m manager.addon_diagnose     -> runs/addon_screen/diagnose.md

Their attacks = their possession reaching our box (ball x < -36 m from centre, i.e. last 16.5 m), counted
once per 5 s. At each entry, and 3 s before it (the build-up), measure where our shape is open.
Hypotheses (named before looking): markwing = full-backs dragged wide open the full-back/centre-back
channel; double = a midfielder stepping out leaves fewer of ours goal-side of the ball.
"""
import json
from pathlib import Path

import numpy as np

M = 54.4  # GRF unit -> m (as manager/addon_screen.py)
A, C = Path("runs/addon_screen/npz"), Path("runs/style_habit_screen/npz")
SEEDS = range(11101, 11125)
ARMS = {"lb_markwing": "through_ball", "lb_double": "dribbler"}


def entries(d):
    bx, them = d["ball"][:, 0], d["owned_team"] == 1
    out, last = [], -999
    for t in np.where(them & (bx < -36 / M) & (d["game_mode"] == 0))[0]:
        if t - last > 50:
            out.append(t)
        last = t
    return out


def per_match(f):
    d = np.load(f)
    L, ball, roles = d["left"], d["ball"], d["roles_left"]
    roles = roles[0] if roles.ndim > 1 else roles
    cb = [i for i in range(1, 11) if roles[i] == 1]
    fb = [i for i in range(1, 11) if roles[i] in (2, 3)]
    E = entries(d)
    r = {"entries": len(E), "channel_share": np.nan, "fb_cb_gap_m": np.nan, "goal_side": np.nan, "near_ball_3s": np.nan}
    if not E:
        return r
    gaps, chan, gs, near = [], [], [], []
    for t in E:
        t0 = max(t - 30, 0)
        gaps.append(np.mean([min(np.linalg.norm(L[t0, f] - L[t0, c]) for c in cb) for f in fb]) * M if cb and fb else np.nan)
        y = abs(ball[t, 1]) * M
        chan.append(7 < y < 20)  # between centre-back and full-back zone
        gs.append(int((L[t0, 1:, 0] < ball[t0, 0]).sum()))
        near.append(int((np.linalg.norm(L[t0, 1:] - ball[t0, :2], axis=1) * M < 8).sum()))
    r.update(channel_share=float(np.mean(chan)), fb_cb_gap_m=float(np.nanmean(gaps)), goal_side=float(np.mean(gs)), near_ball_3s=float(np.mean(near)))
    return r


def cell(v, want=0):
    v = np.asarray([x for x in v if not np.isnan(x)], float)
    if len(v) < 2:
        return "n/a"
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    mk = "⚪ " if abs(m) < 0.5 * se else ("" if want == 0 else ("🟢 " if m * want > 0 else "🔴 ") if abs(m) > 2 * se else ("↗🟢? " if m * want > 0 else "↘🔴? "))
    return f"{mk}{m:+.2f} ± {se:.2f} ({len(v)})"


def main():
    L = ["# Why two add-ons conceded more (diagnosis on SCREEN matches, counts nothing)", "",
         "Their attack = their ball in our box (last 16.5 m), once per 5 s. Build-up = 3 s before. Add-on minus low block, paired by seed.", "",
         "| add-on (vs habit) | their box entries / match (want ↓) | share through the full-back/centre-back channel (want ↓) | full-back to nearest centre-back in build-up, m (want ↓) | ours goal-side of the ball in build-up (want ↑) | ours within 8 m of ball in build-up |",
         "|---|---|---|---|---|---|"]
    for arm, hb in ARMS.items():
        diffs = {k: [] for k in ("entries", "channel_share", "fb_cb_gap_m", "goal_side", "near_ball_3s")}
        base_m = {k: [] for k in diffs}
        for s in SEEDS:
            fa, fc = A / f"m_{arm}-{hb}_{s}.npz", C / f"m_lowblock-{hb}_{s}.npz"
            if not (fa.exists() and fc.exists()):
                continue
            a, c = per_match(fa), per_match(fc)
            for k in diffs:
                diffs[k].append(a[k] - c[k]); base_m[k].append(c[k])
        bm = {k: np.nanmean(v) if v else np.nan for k, v in base_m.items()}
        L.append(f"| {arm} ({hb}) | {cell(diffs['entries'], -1)} (base {bm['entries']:.1f}) | {cell(diffs['channel_share'], -1)} (base {bm['channel_share']:.2f}) | "
                 f"{cell(diffs['fb_cb_gap_m'], -1)} (base {bm['fb_cb_gap_m']:.1f}) | {cell(diffs['goal_side'], 1)} (base {bm['goal_side']:.1f}) | {cell(diffs['near_ball_3s'])} (base {bm['near_ball_3s']:.1f}) |")
    s = "\n".join(L)
    Path("runs/addon_screen/diagnose.md").write_text(s + "\n")
    print(s)


if __name__ == "__main__":
    main()
