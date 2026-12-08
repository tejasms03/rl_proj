"""Sweeper keeper, situation check (2026-12-08). Pass mark: runs/situations/sweeper/PREREGISTERED.md.

    PYTHONPATH=ops/local/engine_sweeper:upstream:. python -m manager.situation_sweeper sweeper --seeds 8101-8140 --jobs 8

All-AI 11 v 11 (manager.situation_replay._env: both keepers are the engine's own; ours is slot 0).
Trigger: their pass in open play into the space behind our line that our keeper can win: the ball
is loose, they touched it last, it is below 2 m, and its predicted path (2.5 s, rolling slowdown
0.97 per 0.1 s, as manager/sweep.py on ppo) has a point behind our deepest outfield player, within
35 m of our goal line, that the keeper reaches in time and 0.3 s before their nearest player.
Fires once per loose ball. Arms: none vs set_sweeper("left", True, 0.3).
Measures over 5 s (stopping at the first restart; a goal counts before the stop): our keeper first
to touch the ball (control), their shot, their xG, a goal against, the keeper's furthest distance
from our goal line, free kicks.
Frame: our goal at raw x = -1; metres = raw x * 52.5, raw y * 34/0.42.
"""
import numpy as np

from grf_tools.matchstats import _is_shot
from manager import situation_replay as sr
from manager.oracle_env import XG_TABLE
from value.xg import MX as XMX, MY as XMY, Table

MY = 34.0 / 0.42
GOAL_X = -sr.MX
WINDOW = 50              # 5 s
HIGH_M = 2.0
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
            "right": np.asarray(o["right_team"])[:, :2].astype(float).tolist(),
            "score": [int(v) for v in o["score"]],
            "sweeps": int(u.get_sweeper_sweeps("left")),
            "ball_z": float(o["ball"][2]), "owned": int(o["ball_owned_team"])}


sr._obs = _obs
_clear0 = sr._clear


def _clear(u):
    _clear0(u)
    u.set_sweeper("left", False)


sr._clear = _clear

_state = {"last": None, "fired": False}


SPRINT, START_S, MARGIN_S = 8.0, 0.3, 0.3   # as manager/sweep.py (ppo) and the engine rule


def in_behind(o):
    """A sweep is possible: the predicted path of a low loose ball enters the space behind our
    deepest outfield player within 35 m of our goal line, at a point our keeper reaches in time and
    at least MARGIN_S before their nearest player (manager/sweep.py's rule; metres, our goal at
    x = -52.5)."""
    if o["ball"][2] > HIGH_M:
        return False
    b = np.array(o["ball"][:2]) * (sr.MX, MY)
    v = np.array(o["ball_direction"][:2]) * (sr.MX, MY)
    deepest = min(p[0] for p in o["left"][1:]) * sr.MX
    k = np.array(o["left"][0]) * (sr.MX, MY)
    them = np.array(o["right"]) * (sr.MX, MY)
    for i in range(1, 26):
        b = b + v
        v = v * 0.97
        if GOAL_X < b[0] < deepest and b[0] - GOAL_X <= 35.0:
            t_keeper = START_S + np.linalg.norm(b - k) / SPRINT
            t_them = np.linalg.norm(them - b, axis=1).min() / SPRINT
            if t_keeper <= i * 0.1 + 0.2 and t_keeper + MARGIN_S < t_them:
                return True
    return False


def trigger(o, prev):
    if o["team"] != -1:
        _state["last"], _state["fired"] = o["team"], False
        return None
    if o["mode"] != 0 or _state["last"] != 1 or _state["fired"]:
        return None
    if in_behind(o):
        _state["fired"] = True
        return 0
    return None


def measure(trace, slot):
    t = _table()
    out = {"keeper_first": 0, "their_shot_5s": 0, "their_xg_5s": 0.0, "goal_against_5s": 0,
           "keeper_out_m": 0.0, "free_kick": 0, "rule_fired_5s": 0, "loose_low_steps": 0}
    g0 = trace[0]["score"][1]
    owner, last_ball, shot_open, first = 1, {0: None, 1: None}, False, None
    for k, o in enumerate(trace[:WINDOW + 1]):
        if o["score"][1] > g0:
            out["goal_against_5s"] = 1
        if k > 0 and o["mode"] != 0:
            out["free_kick"] = int(o["mode"] == 3)
            break
        out["keeper_out_m"] = max(out["keeper_out_m"], (o["left"][0][0] * sr.MX) - GOAL_X)
        out["rule_fired_5s"] = int(o["sweeps"] > trace[0]["sweeps"])   # engine sweep counter (diagnostic)
        out["loose_low_steps"] += int(o["owned"] == -1 and o["ball_z"] <= HIGH_M)
        team = o["team"]
        if first is None and team != -1:
            first = (team, o["player"])
        if team == -1 and not shot_open and owner == 1 and _is_shot(o, owner):
            b = last_ball[1]
            if b is not None:
                out["their_shot_5s"] = 1
                out["their_xg_5s"] += float(t(-b[0] * XMX, -b[1] * XMY))
                shot_open = True
        if team != -1:
            if team != owner:
                shot_open = False
            owner = team
            last_ball[team] = (o["ball"][0], o["ball"][1])
    out["keeper_first"] = int(first == (0, 0))
    return out


def _sweeper(u, slot):
    u.set_sweeper("left", True, 0.3)


sr.SITUATIONS["sweeper"] = {"trigger": trigger, "measure": measure,
                            "arms": {"none": lambda u, s: None, "sweeper": _sweeper},
                            "base": "none", "test": "sweeper", "primary": ("their_shot_5s",)}

if __name__ == "__main__":
    sr.main()
