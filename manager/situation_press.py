"""Situation replay for pressing and stepping out (engine fix 2026-12-08). Pass marks:
runs/situations/press/PREREGISTERED.md, runs/situations/step_out/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.situation_press press --seeds 4921-4950 --jobs 2
    PYTHONPATH=<engine>:upstream:. python -m manager.situation_press step_out --seeds 4951-4980 --jobs 2

press: trigger = they win the ball in open play more than 50 m from our goal; arms: none vs
set_press(3 chasers, line 50 m, push 10 m).
step_out: trigger = their carrier has held the ball 0.5 s in open play, 15-35 m from our goal, in
front of one of our centre-backs (slots 4, 5) and within 15 m of him; arms: none vs both CBs
set_step_out(12 m).
Frame: our goal at raw x = -1 (left side); metres = raw x * 52.5, raw y * 34/0.42.
"""
import sys

import numpy as np

from manager import situation_replay as sr

MY = 34.0 / 0.42
CBS = (4, 5)


def _obs(u):
    o = u._env._observation
    return {"mode": int(o["game_mode"]), "team": int(o["ball_owned_team"]),
            "player": int(o["ball_owned_player"]), "ball_x": float(o["ball"][0]),
            "ball": [float(o["ball"][0]), float(o["ball"][1])],
            "left_x": np.asarray(o["left_team"])[:, 0].astype(float).tolist(),
            "left": np.asarray(o["left_team"])[:, :2].astype(float).tolist(),
            "right": np.asarray(o["right_team"])[:, :2].astype(float).tolist()}


sr._obs = _obs
_clear0 = sr._clear


def _clear(u):
    _clear0(u)
    u.clear_marking("left")
    u.set_press("left", 0)
    u.set_step_out("left", -1, 0.0)


sr._clear = _clear


def _m(a, b):
    return float(np.hypot((a[0] - b[0]) * sr.MX, (a[1] - b[1]) * MY))


def _goal_dist(p):
    return float(np.hypot((p[0] + 1.0) * sr.MX, p[1] * MY))


def _outcome(trace):
    """won_10s: ours at some step; won_x_m: distance from our goal where we won it;
    danger_10s: the ball within 16.5 m of our goal line in the box area at some step."""
    won, won_x = 0, None
    danger = 0
    for o in trace:
        b = o["ball"]
        if (b[0] + 1.0) * sr.MX < 16.5 and abs(b[1]) * MY < 20.0:
            danger = 1
        if o["team"] == 0 and not won:
            won, won_x = 1, _goal_dist(o["left"][o["player"]])
    return {"won_10s": won, "won_from_goal_m": won_x, "danger_10s": danger}


# --- press ---------------------------------------------------------------------------------

def press_trigger(o, prev):
    if o["mode"] == 0 and o["team"] == 1 and (prev is None or prev["team"] != 1):
        if _goal_dist(o["right"][o["player"]]) > 50.0:
            return 0
    return None


def press_measure(trace, slot):
    near = []
    for o in trace:
        if o["mode"] == 0 and o["team"] == 1:
            c = o["right"][o["player"]]
            near.append(sum(_m(p, c) < 8.0 for p in o["left"][1:]))
    return {"near_8m": float(np.mean(near)) if near else None, **_outcome(trace)}


# --- step out --------------------------------------------------------------------------------

def _step_cond(o):
    if o["mode"] != 0 or o["team"] != 1:
        return False
    c = o["right"][o["player"]]
    if not 15.0 < _goal_dist(c) < 35.0:
        return False
    for s in CBS:
        p = o["left"][s]
        if _m(p, c) < 15.0 and (c[0] - p[0]) * sr.MX > -1.0:
            return True
    return False


_hold = {"who": None, "n": 0}


def step_trigger(o, prev):
    """Their carrier has held the ball for 5 steps (0.5 s) with the condition true."""
    who = (o["team"], o["player"]) if o["team"] == 1 else None
    _hold["n"] = _hold["n"] + 1 if who is not None and who == _hold["who"] and _step_cond(o) else 0
    _hold["who"] = who
    return 0 if _hold["n"] == 5 else None


def step_measure(trace, slot):
    close, free = [], len(trace)
    for t, o in enumerate(trace):
        if o["team"] == 1:
            c = o["right"][o["player"]]
            d = min(_m(o["left"][s], c) for s in CBS)
            if t <= 30:
                close.append(d)
            if free == len(trace) and min(_m(p, c) for p in o["left"][1:]) < 2.0:
                free = t
    return {"cb_closest_3s_m": float(min(close)) if close else None,
            "steps_until_challenged": free, **_outcome(trace)}


def _press(u, slot):
    u.set_press("left", 3, 50.0, 10.0)


def _step(u, slot):
    for s in CBS:
        u.set_step_out("left", s, 12.0)


sr.SITUATIONS["press"] = {"trigger": press_trigger, "measure": press_measure,
                          "arms": {"none": lambda u, s: None, "press": _press},
                          "base": "none", "test": "press", "primary": ("near_8m",)}
sr.SITUATIONS["step_out"] = {"trigger": step_trigger, "measure": step_measure,
                             "arms": {"none": lambda u, s: None, "step_out": _step},
                             "base": "none", "test": "step_out", "primary": ("cb_closest_3s_m",)}

if __name__ == "__main__":
    sr.main()
