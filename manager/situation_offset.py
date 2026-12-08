"""Position-offset test, situation check (2026-12-08). Pass mark: runs/situations/offset/PREREGISTERED.md.

    PYTHONPATH=ops/local/engine_ref:upstream:. python -m manager.situation_offset offset --seeds 7601-7640 --jobs 4

Trigger: settled possession in their half: we have owned the ball for 20 steps (2 s) with the
ball at x > 0, open play. Arms (set_position_offset, attack offsets only): none; home (LB slot 3,
attack (0, 0)); attacking (LB 3, (15, 0)); inverted (LB 3, (5, -10)); deep striker (CF slot 2,
(-15, 0)). Measure: the player's mean position over 3-10 s after the trigger (from when he could
have arrived), only while we keep the ball (stop when they own it or at a restart). Positions in
metres; the LB's "outward" = toward his own (left) touchline, whose side is taken in each trace
from our LM (slot 10) and RM (slot 1): sign of their mean y difference (diagnostic, seed 7690:
LM +17 m, RM -23 m; a fixed sign failed). Moves = arm - none on the same snapshot; the
profile table (ordered spot, distance to it) is appended to summary.md.
"""
import json
from pathlib import Path

import numpy as np

from manager import situation_replay as sr

MY = 34.0 / 0.42
LB, CF = 3, 2
LM, RM = 10, 1
PROFILES = {                          # arm: (slot, (dx, dy) attack offset)
    "home": (LB, (0.0, 0.0)),
    "attacking": (LB, (15.0, 0.0)),
    "inverted": (LB, (5.0, -10.0)),
    "deep_striker": (CF, (-15.0, 0.0)),
}
START, END = 30, 100                  # steps: 3 s to 10 s
HOLD = 20                             # 2 s held


def _obs(u):
    o = u._env._observation
    return {"mode": int(o["game_mode"]), "team": int(o["ball_owned_team"]),
            "player": int(o["ball_owned_player"]), "ball_x": float(o["ball"][0]),
            "left": np.asarray(o["left_team"])[:, :2].astype(float).tolist()}


sr._obs = _obs
_clear0 = sr._clear


def _clear(u):
    _clear0(u)                         # includes set_position_offset("left", -1)
    u.set_position_offset("left", -1)


sr._clear = _clear

_hold = {"n": 0}


def trigger(o, prev):
    ours = o["mode"] == 0 and o["team"] == 0 and o["ball_x"] > 0.0
    keep = ours or (o["mode"] == 0 and o["team"] == -1 and _hold["n"] > 0 and o["ball_x"] > 0.0)
    _hold["n"] = _hold["n"] + 1 if keep else 0
    return 0 if _hold["n"] == HOLD else None


def measure(trace, slot):
    xs = {LB: [], CF: []}
    ys = {LB: [], CF: [], LM: [], RM: []}
    for k, o in enumerate(trace):
        if k > 0 and (o["mode"] != 0 or o["team"] == 1):
            break
        if START <= k <= END:
            for s in (LB, CF):
                xs[s].append(o["left"][s][0] * sr.MX)
            for s in (LB, CF, LM, RM):
                ys[s].append(o["left"][s][1] * MY)
    n = len(xs[LB])
    if n == 0:
        return {"lb_x_m": None, "lb_out_m": None, "cf_x_m": None, "left_side": None, "steps": 0}
    left_side = 1.0 if np.mean(ys[LM]) >= np.mean(ys[RM]) else -1.0
    return {"lb_x_m": float(np.mean(xs[LB])), "lb_out_m": float(np.mean(ys[LB]) * left_side),
            "cf_x_m": float(np.mean(xs[CF])), "left_side": left_side, "steps": n}


def _arm(profile):
    slot, (dx, dy) = PROFILES[profile]

    def f(u, s):
        u.set_position_offset("left", slot, attack=(dx, dy), defend=(0.0, 0.0))
    return f


sr.SITUATIONS["offset"] = {"trigger": trigger, "measure": measure,
                           "arms": {"none": lambda u, s: None, **{p: _arm(p) for p in PROFILES}},
                           "base": "none", "test": "attacking", "primary": ("lb_x_m",)}


def _move(row, profile):
    """(forward, outward) move of the profile's player vs none, metres; None if not measured."""
    a, b = row.get(profile), row.get("none")
    if not a or not b or a["steps"] == 0 or b["steps"] == 0:
        return None
    slot = PROFILES[profile][0]
    if slot == LB:
        return a["lb_x_m"] - b["lb_x_m"], a["lb_out_m"] - b["lb_out_m"]
    return a["cf_x_m"] - b["cf_x_m"], 0.0


def profile_table(rows):
    """Per profile: per match the mean move along the order and the mean distance to the
    ordered spot; then mean ± SE over matches."""
    L = ["", "## Profiles (pass mark: PREREGISTERED.md)", "",
         "Move = profile − none on the same snapshot (metres, forward / outward for that player). "
         "Toward = move along the ordered direction. Distance = |move − ordered offset|. "
         "Per match first, then mean ± SE over matches.", "",
         "| profile | player | ordered (dx, dy) | forward move | outward move | toward | mean move to spot | per-moment distance | matches (moments) | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for p, (slot, (dx, dy)) in PROFILES.items():
        per = {}
        for r in rows:
            mv = _move(r, p)
            if mv is None:
                continue
            fx, fy = mv
            norm = float(np.hypot(dx, dy))
            tow = (fx * dx + fy * dy) / norm if norm > 0 else float(np.hypot(fx, fy))
            dist = float(np.hypot(fx - dx, fy - dy))
            per.setdefault(r["seed"], []).append((fx, fy, tow, dist))
        if not per:
            L.append(f"| {p} | {slot} | ({dx:g}, {dy:g}) | – | – | – | – | – | 0 | no data |")
            continue
        m = np.array([np.mean(v, axis=0) for v in per.values()])
        mean = m.mean(0)
        se = m.std(0, ddof=1) / np.sqrt(len(m)) if len(m) > 1 else np.full(4, np.nan)
        n_mom = sum(len(v) for v in per.values())
        to_spot = float(np.hypot(mean[0] - dx, mean[1] - dy))
        if dx == 0 and dy == 0:   # control: no move (within 2 SE, both components)
            ok = all(abs(mean[i]) <= 2 * se[i] or (mean[i] == 0 and se[i] == 0) for i in (0, 1))
            verdict = "control OK 🟢" if ok else "control MOVED 🔴 (measure broken)"
        else:
            ok = mean[2] > 2.5 * se[2] and to_spot <= 3.0
            verdict = "PASS 🟢" if ok else ("FAIL 🔴 (" + ("no move > 2.5 SE" if mean[2] <= 2.5 * se[2] else f"{to_spot:.1f} m from spot") + ")")
        out[p] = (mean, se, len(m), to_spot, ok)
        L.append(f"| {p} | {slot} | ({dx:g}, {dy:g}) | {mean[0]:+.2f} ± {se[0]:.2f} | {mean[1]:+.2f} ± {se[1]:.2f} | "
                 f"{mean[2]:+.2f} ± {se[2]:.2f} | {to_spot:.2f} | {mean[3]:.2f} ± {se[3]:.2f} | {len(m)} ({n_mom}) | {verdict} |")
    return L, out


if __name__ == "__main__":
    sr.main()
    log = Path("runs/situations/offset/situations.jsonl")
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    L, _ = profile_table(rows)
    summ = Path("runs/situations/offset/summary.md")
    summ.write_text(summ.read_text() + "\n".join(L) + "\n")
    print("\n".join(L))
