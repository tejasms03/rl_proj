"""Situation replay, tight man-marking (engine fix 2026-12-08). Pass mark:
runs/situations/marking_tight/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.situation_marking --seeds 4891-4920 --jobs 2

Trigger: they win the ball in open play. Arms: no order vs our left CB (slot 4) ordered to mark
their striker (right slot 2, CF) (`set_marking`). Measure over the next 10 s while they have the
ball: CB-striker distance (m) and the share of those steps within 3 m.
"""
import sys

import numpy as np

from manager import situation_replay as sr

CB, CF = 4, 2
MY = 34.0 / 0.42


def _obs(u):
    o = u._env._observation
    return {"mode": int(o["game_mode"]), "team": int(o["ball_owned_team"]),
            "player": int(o["ball_owned_player"]), "ball_x": float(o["ball"][0]),
            "left_x": np.asarray(o["left_team"])[:, 0].astype(float).tolist(),
            "cb": np.asarray(o["left_team"])[CB].astype(float).tolist(),
            "cf": np.asarray(o["right_team"])[CF].astype(float).tolist()}


sr._obs = _obs
_clear0 = sr._clear


def _clear(u):
    _clear0(u)
    u.clear_marking("left")


sr._clear = _clear


def trigger(o, prev):
    if o["mode"] == 0 and o["team"] == 1 and (prev is None or prev["team"] != 1):
        return CB
    return None


def measure(trace, slot):
    d, last = [], 0
    for o in trace:
        if o["team"] == 0:
            last = 0
        elif o["team"] == 1:
            last = 1
        if last == 1 and o["mode"] == 0:
            dx = (o["cb"][0] - o["cf"][0]) * sr.MX
            dy = (o["cb"][1] - o["cf"][1]) * MY
            d.append(float(np.hypot(dx, dy)))
    return {"their_ball_steps": len(d), "dist_m": float(np.mean(d)) if d else None,
            "within_3m": float(np.mean(np.array(d) < 3.0)) if d else None}


def _mark(u, slot):
    u.set_marking("left", CB, CF)


sr.SITUATIONS["marking_tight"] = {
    "trigger": trigger, "measure": measure,
    "arms": {"none": lambda u, s: None, "marking": _mark},
    "base": "none", "test": "marking", "primary": ("dist_m",),
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.argv.insert(1, "marking_tight")
    sr.main()
