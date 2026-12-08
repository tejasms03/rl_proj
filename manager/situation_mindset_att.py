"""Mindset on attacking players, situation check (2026-12-08).
Pass mark: runs/situations/mindset_att/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.situation_mindset_att mindset_att --seeds 6101-6140 --jobs 2

Trigger: one of our midfielders or wingers (slots 1 RM, 7-9 CM, 10 LM) gets the ball in open play in
their half (he did not have it the step before, ball x > 0). Arms: those five players' mindset
low (0.25) vs high (1.0) (set_mindset). Measures: his first on-ball action (shot, long/high pass,
short pass, or still carrying after 2 s), whether it was forward (shot, or the ball 5 m or more
nearer their goal when the next player of ours has it), ball lost within 10 s, our shots and xG
in 10 s (project xG table), stopping at the first restart.
"""
import numpy as np

from gfootball.env.football_env_core import FootballEnvCore
from grf_tools.matchstats import _is_shot
from manager import situation_replay as sr
from manager.oracle_env import XG_TABLE
from value.xg import MX as XMX, MY as XMY, Table

CC = {n: i for i, n in enumerate(FootballEnvCore.COMMAND_COLUMNS)}
FT = FootballEnvCore.FUNCTION_TYPES
MIDS = (1, 7, 8, 9, 10)
_xg = {}


def _obs(u):
    o = u._env._observation
    c = u.get_last_commands("left")
    return {"mode": int(o["game_mode"]), "team": int(o["ball_owned_team"]),
            "player": int(o["ball_owned_player"]), "ball_x": float(o["ball"][0]),
            "ball": [float(v) for v in o["ball"]], "ball_direction": [float(v) for v in o["ball_direction"]],
            "cmd": [FT[int(c[s, CC["function_type"]])] for s in range(11)]}


sr._obs = _obs


def trigger(o, prev):
    if o["mode"] == 0 and o["team"] == 0 and o["player"] in MIDS and o["ball"][0] > 0.0 and \
            (prev is None or (prev["team"], prev["player"]) != (0, o["player"])):
        return o["player"]
    return None


def measure(trace, slot):
    if "t" not in _xg:
        _xg["t"] = Table.load(XG_TABLE)
    t = _xg["t"]
    out = {"first_shot": 0, "first_long": 0, "first_short": 0, "first_carry": 0,
           "forward_or_shot": 0, "lost_10s": 0, "shots_10s": 0, "xg_10s": 0.0}
    x0 = trace[0]["ball"][0]
    first, released = None, False
    for k, o in enumerate(trace[1:], 1):
        if first is None:
            f = o["cmd"][slot]
            if f in ("shot", "long_pass", "high_pass", "short_pass"):
                first = f
            elif k >= 20 and o["team"] == 0 and o["player"] == slot:
                first = "carry"
        if not released and not (o["team"] == 0 and o["player"] == slot) and o["team"] != -1:
            released = True
            if o["team"] == 0 and (o["ball"][0] - x0) * sr.MX >= 5.0:
                out["forward_or_shot"] = 1
    owner, last_ball, shot_open = 0, {0: None, 1: None}, False
    for k, o in enumerate(trace):
        if k > 0 and o["mode"] != 0:
            break
        if o["team"] == 1:
            out["lost_10s"] = 1
        if o["team"] == -1 and owner == 0 and not shot_open and _is_shot(o, 0) and last_ball[0]:
            out["shots_10s"] += 1
            out["xg_10s"] += float(t(last_ball[0][0] * XMX, last_ball[0][1] * XMY))
            shot_open = True
        if o["team"] != -1:
            if o["team"] != owner:
                shot_open = False
            owner = o["team"]
            last_ball[owner] = (o["ball"][0], o["ball"][1])
    if first == "shot":
        out["first_shot"] = out["forward_or_shot"] = 1
    elif first in ("long_pass", "high_pass"):
        out["first_long"] = 1
    elif first == "short_pass":
        out["first_short"] = 1
    elif first == "carry":
        out["first_carry"] = 1
    return out


def _mind(v):
    def f(u, slot):
        for s in MIDS:
            u.set_mindset("left", s, v)
    return f


sr.SITUATIONS["mindset_att"] = {"trigger": trigger, "measure": measure,
                                "arms": {"low": _mind(0.25), "high": _mind(1.0)},
                                "base": "low", "test": "high", "primary": ("forward_or_shot",)}

if __name__ == "__main__":
    sr.main()
