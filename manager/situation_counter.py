"""Counter-run situation check (2026-12-08). Pass mark: runs/situations/counter/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.situation_counter counter --seeds 7001-7040 --jobs 2

Trigger: we win the ball in open play in our half (we own it, they owned it last, ball x < 0).
Arms: none vs set_counter on slots 1 (RM), 2 (CF), 10 (LM), window 4 s.
Measures over 10 s (stopping at the first restart): runners beyond their last outfield defender at
4 s, runners' mean x gain at 4 s (m), our shots and xG (project xG table, shot detector as in
manager/ai_env.py), their xG, ball lost, free kicks.
"""
import numpy as np

from grf_tools.matchstats import _is_shot
from manager import situation_replay as sr
from manager.oracle_env import XG_TABLE
from value.xg import MX as XMX, MY as XMY, Table

RUNNERS = (1, 2, 10)
WINDOW_S = 4.0
_xg = {}


def _table():
    if "t" not in _xg:
        _xg["t"] = Table.load(XG_TABLE)
    return _xg["t"]


def _obs(u):
    o = u._env._observation
    return {"mode": int(o["game_mode"]), "team": int(o["ball_owned_team"]),
            "player": int(o["ball_owned_player"]), "ball_x": float(o["ball"][0]),
            "ball": [float(v) for v in o["ball"]], "ball_direction": [float(v) for v in o["ball_direction"]],
            "left": np.asarray(o["left_team"])[:, :2].astype(float).tolist(),
            "right": np.asarray(o["right_team"])[:, :2].astype(float).tolist()}


sr._obs = _obs
_clear0 = sr._clear


def _clear(u):
    _clear0(u)
    u.set_counter("left", -1, 0.0)


sr._clear = _clear

_last = {"team": None}


def trigger(o, prev):
    fire = (o["mode"] == 0 and o["team"] == 0 and _last["team"] == 1 and o["ball"][0] < 0.0)
    if o["team"] != -1:
        _last["team"] = o["team"]
    return 0 if fire else None


def measure(trace, slot):
    t = _table()
    out = {"in_behind_4s": None, "x_gain_4s_m": None, "shots_10s": 0, "xg_10s": 0.0,
           "xg_against_10s": 0.0, "lost_10s": 0, "free_kick": 0}
    x0 = np.mean([trace[0]["left"][s][0] for s in RUNNERS])
    owner, last_ball, shot_open = 0, {0: None, 1: None}, False
    for k, o in enumerate(trace):
        if k > 0 and o["mode"] != 0:
            out["free_kick"] = int(o["mode"] == 3)
            break
        if k == 40:
            last_def = max(p[0] for p in o["right"][1:])
            out["in_behind_4s"] = int(sum(o["left"][s][0] > last_def for s in RUNNERS))
            out["x_gain_4s_m"] = float((np.mean([o["left"][s][0] for s in RUNNERS]) - x0) * sr.MX)
        team = o["team"]
        if team == 1:
            out["lost_10s"] = 1
        if team == -1 and not shot_open and _is_shot(o, owner):
            b = last_ball[owner]
            if b is not None:
                sign = 1.0 if owner == 0 else -1.0
                p = float(t(sign * b[0] * XMX, sign * b[1] * XMY))
                if owner == 0:
                    out["shots_10s"] += 1
                    out["xg_10s"] += p
                else:
                    out["xg_against_10s"] += p
                shot_open = True
        if team != -1:
            if team != owner:
                shot_open = False
            owner = team
            last_ball[team] = (o["ball"][0], o["ball"][1])
    return out


def _counter(u, slot):
    for s in RUNNERS:
        u.set_counter("left", s, WINDOW_S)


sr.SITUATIONS["counter"] = {"trigger": trigger, "measure": measure,
                            "arms": {"none": lambda u, s: None, "counter": _counter},
                            "base": "none", "test": "counter", "primary": ("xg_10s",)}

if __name__ == "__main__":
    sr.main()
