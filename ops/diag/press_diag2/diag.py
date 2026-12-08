"""Where does the press break between 'more men on the ball' and 'more goals'? (exploratory, no
pass mark). Run from rl_marking with the slot-fix engine:
    PYTHONPATH=ops/local/engine_slotfix:upstream:.:<this dir> python -m diag press_diag --seeds 10701-10730 --jobs 6
Trigger as the press check (they win it > 50 m from our goal). Arms: none / press as in the
slot-fix whole matches (3 hunters, 50 m, push 10 m, cover 0.3, no slides). 15 s per moment.
Chain: pressure (men within 8 m) -> won back in 10 s -> where -> kept 3 s -> our shot / xG within
10 s of the regain; when not won: did they get past the press (ball 15 m nearer our goal) -> their
shots / xG. Numbers at 1.5 s: ours vs theirs within 15 m of the ball, ours goal-side of the ball."""
import numpy as np

from grf_tools.matchstats import _is_shot
from manager import situation_counter as sc        # _obs with ball direction, xG table
from manager import situation_press as sp
from manager import situation_replay as sr
from value.xg import MX as XMX, MY as XMY

sr._obs = lambda u: {**sc._obs(u), "left_x": [p[0] for p in sc._obs(u)["left"]]}
_clear0 = sr._clear


def _clear(u):
    _clear0(u)
    u.set_press("left", 0)
    u.set_press_cover("left", 0.0)
    u.set_press_slide("left", True)


sr._clear = _clear
sr.HORIZON = 150
MY = 34.0 / 0.42


def _press(u, slot):
    u.set_press("left", 3, 50.0, 10.0)
    u.set_press_cover("left", 0.3)
    u.set_press_slide("left", False)


def P(q):
    return np.array([q[0] * sr.MX, q[1] * MY])


def diag(trace, slot):
    t = sc._table()
    out = sp.press_measure(trace[:101], slot)
    won_k = next((k for k, o in enumerate(trace[:101]) if o["team"] == 0), None)
    b0 = trace[0]["ball"][0] * sr.MX
    bypass = 0
    xg_for_after = xg_against = 0.0
    shots_for_after = shots_against = 0
    kept3 = None
    owner, last_ball, shot_open = 1, {0: None, 1: None}, False
    for k, o in enumerate(trace):
        if k > 0 and o["mode"] != 0:
            break
        if won_k is None and o["team"] == 1 and o["ball"][0] * sr.MX < b0 - 15:
            bypass = 1
        team = o["team"]
        if team == -1 and not shot_open and _is_shot(o, owner):
            b = last_ball[owner]
            if b is not None:
                sign = 1.0 if owner == 0 else -1.0
                p = float(t(sign * b[0] * XMX, sign * b[1] * XMY))
                if owner == 0 and won_k is not None and k - won_k <= 100:
                    xg_for_after += p; shots_for_after += 1
                elif owner == 1:
                    xg_against += p; shots_against += 1
                shot_open = True
        if team != -1:
            if team != owner:
                shot_open = False
            owner = team
            last_ball[team] = (o["ball"][0], o["ball"][1])
    if won_k is not None:
        seg = trace[won_k:won_k + 31]
        kept3 = int(all(o["team"] != 1 for o in seg))
    o = trace[min(15, len(trace) - 1)]
    b = P(o["ball"])
    near_us = sum(np.linalg.norm(P(q) - b) < 15 for q in o["left"][1:])
    near_them = sum(np.linalg.norm(P(q) - b) < 15 for q in o["right"][1:])
    goal_side = sum(P(q)[0] < b[0] for q in o["left"][1:])
    out.update({"d_kept_3s": kept3, "d_shots_after_win": shots_for_after, "d_xg_after_win": xg_for_after,
                "d_bypassed": bypass, "d_shots_against_15s": shots_against, "d_xg_against_15s": xg_against,
                "d_near_us_15m": int(near_us), "d_near_them_15m": int(near_them), "d_us_goal_side": int(goal_side)})
    return out


sr.SITUATIONS["press_diag"] = {**sr.SITUATIONS["press"], "measure": diag,
                               "arms": {"none": lambda u, s: None, "press": _press}}

if __name__ == "__main__":
    sr.main()
