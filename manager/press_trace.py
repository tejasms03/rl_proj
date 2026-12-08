"""Diagnosis (2026-12-08, no pass mark): how do they beat our press?
Same snapshots as the press check (they win the ball in open play > 50 m from our goal); replay
10 s with no press and with press + cover (set_press(3, 50, 10) + set_press_cover(0.3)).
Outcome: we win it high (ball > 50 m from our goal), deep, or not in 10 s. If the ball gets
inside 50 m first, how: dribble (no pass yet), short passes, or a long pass (> 25 m).
    PYTHONPATH=<engine>:upstream:. python -m manager.press_trace press_trace --seeds 5161-5185 --jobs 2
"""
import numpy as np

from manager import situation_press as sp
from manager import situation_replay as sr


def measure(trace, slot):
    out = {"won_high": 0, "won_deep": 0, "not_won": 1, "restart": 0, "beaten_dribble": 0,
           "beaten_short": 0, "beaten_long": 0, "longest_pass_m": 0.0, "chaser_2m_2s": 0, "restart_mode": None, "restart_x_m": None, "restart_team": None}
    last_owner, release, passes, beaten = None, None, [], False
    for t, o in enumerate(trace):
        if t > 0 and o["mode"] != 0:
            out["restart"] = 1
            out["restart_mode"] = o["mode"]
            out["restart_x_m"] = sp._goal_dist(o["ball"])
            nxt = [q for q in trace[t:] if q["team"] != -1]
            out["restart_team"] = nxt[0]["team"] if nxt else -1
            break
        b = o["ball"]
        dist = sp._goal_dist(b)
        if o["team"] == 0:
            out["won_high" if dist > 50.0 else "won_deep"] = 1
            out["not_won"] = 0
            break
        if o["team"] == 1:
            c = o["right"][o["player"]]
            if t <= 20 and min(sp._m(p, c) for p in o["left"][1:]) < 2.0:
                out["chaser_2m_2s"] = 1
            if last_owner is not None and o["player"] != last_owner and release is not None:
                passes.append(sp._m(release, b))
            last_owner, release = o["player"], b
        if not beaten and dist < 50.0:
            beaten = True
            k = "beaten_dribble" if not passes else ("beaten_long" if max(passes) > 25.0 else "beaten_short")
            out[k] = 1
    out["longest_pass_m"] = max(passes) if passes else 0.0
    return out


def _cover(u, slot):
    u.set_press("left", 3, 50.0, 10.0)
    u.set_press_cover("left", 0.3)


_clear0 = sr._clear


def _clear(u):
    _clear0(u)
    u.set_press_cover("left", 0.0)


sr._clear = _clear
sr.SITUATIONS["press_trace2"] = None
sr.SITUATIONS["press_trace"] = {"trigger": sp.press_trigger, "measure": measure,
                                "arms": {"none": lambda u, s: None, "cover": _cover},
                                "base": "none", "test": "cover", "primary": ("won_high",)}

sr.SITUATIONS["press_trace2"] = dict(sr.SITUATIONS["press_trace"])



# --- no-slide check (2026-12-08): same snapshots, press + cover with and without the chaser slide
def _cover_noslide(u, slot):
    _cover(u, slot)
    u.set_press_slide("left", False)


_clear1 = sr._clear


def _clear_slide(u):
    _clear1(u)
    u.set_press_slide("left", True)


sr._clear = _clear_slide
sr.SITUATIONS["press_noslide"] = {"trigger": sp.press_trigger, "measure": measure,
                                  "arms": {"none": lambda u, s: None, "cover": _cover,
                                           "cover_noslide": _cover_noslide},
                                  "base": "none", "test": "cover_noslide", "primary": ("restart",)}


if __name__ == "__main__":
    sr.main()
