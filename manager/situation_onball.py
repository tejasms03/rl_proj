"""Situation replay, centre-back on-ball roles (engine 2026-12-08, set_on_ball_style). Pass mark:
runs/situations/cb_roles/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.situation_onball --seeds 5031-5090 --jobs 3

Trigger: one of our centre-backs (slots 4, 5) gets the ball in open play (as cb_mindset). Arms:
as given, both stoppers, both ball-players. Adds to cb_measure the first on-ball command he
executes (long = high or long pass; short = short pass).
"""
import sys

import numpy as np

from gfootball.env.football_env_core import FootballEnvCore
from manager import situation_replay as sr

CC = {n: i for i, n in enumerate(FootballEnvCore.COMMAND_COLUMNS)}
FT = FootballEnvCore.FUNCTION_TYPES
_obs0 = sr._obs


def _obs(u):
    o = _obs0(u)
    c = u.get_last_commands("left")
    o["cmd"] = [FT[int(c[s, CC["function_type"]])] for s in range(11)]
    return o


sr._obs = _obs
_clear0 = sr._clear


def _clear(u):
    _clear0(u)
    u.set_on_ball_style("left", -1, "none")


sr._clear = _clear


def measure(trace, slot):
    out = sr.cb_measure(trace, slot)
    first = None
    for o in trace[1:]:
        f = o["cmd"][slot]
        if f in ("short_pass", "long_pass", "high_pass", "shot"):
            first = f
            break
        if not (o["team"] == 0 and o["player"] == slot):
            break
    out["long_ball"] = int(first in ("long_pass", "high_pass")) if first else None
    out["short_pass"] = int(first == "short_pass") if first else None
    return out


def _style(st):
    def f(u, slot):
        for s in sr.CBS:
            u.set_on_ball_style("left", s, st)
    return f


sr.SITUATIONS["cb_roles"] = {
    "trigger": sr.cb_trigger, "measure": measure,
    "arms": {"given": lambda u, s: None, "stopper": _style("stopper"), "ball_player": _style("ball_player")},
    "base": "ball_player", "test": "stopper", "primary": ("long_ball",)}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.argv.insert(1, "cb_roles")
    sr.main()
