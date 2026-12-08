"""Overlapping full-back, situation check (2026-12-08). Pass mark: runs/situations/overlap/PREREGISTERED.md.

    PYTHONPATH=ops/local/engine_overlap:upstream:. python -m manager.situation_overlap overlap --seeds 7301-7340 --jobs 4

Trigger: our winger (LM slot 10 or RM slot 1) receives the ball in open play in their half (we own
it, he did not own it at our last touch, ball x > 0). Arms: none vs set_overlap on both pairs
(LB 3 with LM 10, RB 6 with RM 1). Each moment measures the full-back paired with the winger who
received. Measures (stopping at the first restart): the full-back's largest forward gain within
3 s (m, primary), full-back ahead of the ball within 5 s, a pass to the full-back within 10 s,
our crosses, shots and xG within 10 s, their xG, ball lost, free kicks.
Frame: our goal at raw x = -1; metres = raw x * 52.5, raw y * 34/0.42.
"""
import numpy as np

from grf_tools.matchstats import _is_shot
from manager import situation_replay as sr
from manager.oracle_env import XG_TABLE
from value.xg import MX as XMX, MY as XMY, Table

MY = 34.0 / 0.42
PAIRS = {10: 3, 1: 6}   # winger slot -> full-back slot (left_team_roles checked on seed 7300)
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
    u.set_overlap("left", -1, -1)


sr._clear = _clear

_last = {"who": None}


def trigger(o, prev):
    """A winger receives: we own it, he is the owner, and he was not the last owner."""
    who = (o["team"], o["player"]) if o["team"] != -1 else None
    fire = (o["mode"] == 0 and who is not None and who[0] == 0 and who[1] in PAIRS
            and _last["who"] != who and o["ball"][0] > 0.0)
    if who is not None:
        _last["who"] = who
    return who[1] if fire else None


def _wide_final_third(b):
    return b[0] * sr.MX > 30.0 and abs(b[1]) * MY > 20.0


def _in_box(b):
    return b[0] * sr.MX > 36.0 and abs(b[1]) * MY < 20.0


def measure(trace, slot):
    t = _table()
    fb = PAIRS[slot]
    out = {"fb_gain_3s_m": None, "fb_ahead_5s": 0, "pass_to_fb_10s": 0, "crosses_10s": 0,
           "shots_10s": 0, "xg_10s": 0.0, "xg_against_10s": 0.0, "lost_10s": 0, "free_kick": 0}
    x0 = trace[0]["left"][fb][0]
    gain = 0.0
    owner, last_ball, shot_open = 0, {0: None, 1: None}, False
    cross_from, cross_done = None, False   # one cross check per loose ball
    for k, o in enumerate(trace):
        if k > 0 and o["mode"] != 0:
            out["free_kick"] = int(o["mode"] == 3)
            break
        x = o["left"][fb][0]
        if k <= 30:
            gain = max(gain, (x - x0) * sr.MX)
        if k <= 50 and x > o["ball"][0]:
            out["fb_ahead_5s"] = 1
        team = o["team"]
        if k > 0 and (team, o["player"]) == (0, fb):
            out["pass_to_fb_10s"] = 1
        if team == 1:
            out["lost_10s"] = 1
        # cross: we release the ball from the wide final third and it reaches the box before
        # anyone owns it, within 1.5 s (one check per loose ball)
        if team == -1 and owner == 0 and not cross_done and cross_from is None \
                and last_ball[0] is not None and _wide_final_third(last_ball[0]):
            cross_from = k
        if cross_from is not None and team == -1:
            if _in_box(o["ball"]):
                out["crosses_10s"] += 1
                cross_from, cross_done = None, True
            elif k - cross_from > 15:
                cross_from, cross_done = None, True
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
            cross_from, cross_done = None, False
    out["fb_gain_3s_m"] = float(gain)
    return out


def _overlap(u, slot):
    for winger, fb in PAIRS.items():
        u.set_overlap("left", fb, winger)


sr.SITUATIONS["overlap"] = {"trigger": trigger, "measure": measure,
                            "arms": {"none": lambda u, s: None, "overlap": _overlap},
                            "base": "none", "test": "overlap", "primary": ("fb_gain_3s_m",)}

if __name__ == "__main__":
    sr.main()
