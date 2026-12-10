"""Shape check for "Bait and Break" (style `bait`) against the human bot v2 (2026-12-10; marks in docs/v3/BAIT_SHAPE.md).

    RL_OFFSIDE_AWARE=2 PYTHONPATH=ops/local/engine_jockey7:upstream:. nice -n 19 python -m manager.bait_shape --jobs 2
    ... --summary

Barca = right team (defends x = +1, attacks toward x = -1). Does each lever actually fire?
Arms bait, lowblock_cp, gegen2_last; seeds 19201-19210 (demo settings, difficulty 1.0).
"""
from __future__ import annotations
import argparse, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import manager.human_bot_screen as S

OUT = Path("runs/bait/shape.jsonl")
SEEDS = list(range(19201, 19211))
ARMS = ("bait", "lowblock_cp", "gegen2_last")
LX, LY = 52.5, 81.0          # metres per unit of x and y (pitch 105 x 68)
_orig = S.measure


def shape(d, k=1):
    m = _orig(d, k)
    R, ball, own, gm = d["right"], d["ball"], d["owned_team"], d["game_mode"]
    off = (own == 0) & (gm == 0)                 # the bot has the ball, open play
    x = R[off][:, 1:, 0]
    back = x.max(1)
    m["back_line_from_goal_m"] = float(np.mean((1 - back) * LX))
    m["team_length_m"] = float(np.mean((x.max(1) - x.min(1)) * LX))
    m["wingers_ahead_of_back_line_m"] = float(np.mean((back[:, None] - R[off][:, [8, 10], 0]) * LX))
    m["mids_width_m"] = float(np.mean(np.abs(R[off][:, [5, 7], 1]) * LY))
    on = (own == 1) & (gm == 0)                  # Barca have the ball
    m["behind_ball_in_possession"] = float(np.mean((R[on][:, 1:, 0] > ball[on][:, None, 0]).sum(1)))
    last, reg = -1, []
    for t in range(len(own)):
        if own[t] in (0, 1):
            if last == 0 and own[t] == 1:
                reg.append(float(ball[t][0]))
            last = own[t]
    reg = np.array(reg) if reg else np.zeros(0)
    m["regains"] = int(len(reg))
    m["regains_mid_third"] = int(np.sum(np.abs(reg) < 1 / 3))
    m["regain_dist_to_their_goal_m"] = float(np.mean((reg + 1) * LX)) if len(reg) else float("nan")
    return m


S.measure = shape
KEYS = ("back_line_from_goal_m", "team_length_m", "wingers_ahead_of_back_line_m", "mids_width_m",
        "behind_ball_in_possession", "regains", "regains_mid_third", "regain_dist_to_their_goal_m",
        "goals_against", "goals_for")


def summary():
    R = [json.loads(l) for l in open(OUT)]
    L = ["| measure | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for k in KEYS:
        cells = []
        for a in ARMS:
            v = np.array([r[k] for r in R if r["tactic"] == a], float)
            cells.append(f"{v.mean():.1f} ± {v.std(ddof=1) / np.sqrt(len(v)):.1f} (n={len(v)})")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        print(summary()); raise SystemExit
    OUT.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(s, t, "bot", None) for s in SEEDS for t in ARMS]
    with Pool(a.jobs) as p, open(OUT, "w") as f:
        for i, r in enumerate(p.imap_unordered(S.run_match, jobs)):
            f.write(json.dumps(r) + "\n"); f.flush(); print(f"{i + 1} of {len(jobs)} matches done", flush=True)
