"""Where does the attacking mindset break in the build-up? (exploratory, no pass mark)
    PYTHONPATH=<engine_roles>:upstream:.:<this dir> python -m diag buildup_diag --seeds 11001-11015 --jobs 6
Trigger: we have held the ball 0.5 s in the middle third (ball within 17.5 m of halfway), open play.
Arms (both with set_position_roles, the fix): fix / fix_idea (+ mindset positioning, 1.0 on 7, 8, 9,
10, 0.25 on 6, 1, 4). 10 s per moment. Measures: final third reached while ours, ball lost and where,
passes and their length, open forward options for the man on the ball (ours 5+ m ahead, within 25 m,
lane clear 2.5 m, nearest opponent 3+ m), gap from the man on the ball to the nearest of 8, 9, 10,
and where mid 7 stands relative to the ball."""
import numpy as np

from manager import situation_counter as sc          # _obs with positions and ball
from manager import situation_counter3 as c3          # _gap (lane clearance)
from manager import situation_replay as sr

MX, MY = sr.MX, 34.0 / 0.42
ATT, ANCH = (7, 8, 9, 10), (6, 1, 4)
_clear0 = sr._clear


def _clear(u):
    _clear0(u)
    u.set_position_roles("left", False)
    u.set_mindset_positioning("left", False)


sr._clear = _clear
_last = {"team": None, "since": 0}


def trigger(o, prev):
    if o["team"] == 0 and o["mode"] == 0:
        _last["since"] = _last["since"] + 1 if _last["team"] == 0 else 1
    else:
        _last["since"] = 0
    if o["team"] != -1:
        _last["team"] = o["team"]
    if _last["since"] == 5 and abs(o["ball"][0] * MX) < 17.5:
        return 0
    return None


def P(q):
    return np.array([q[0] * MX, q[1] * MY])


def measure(trace, slot):
    out = {"final_third_10s": 0, "lost_10s": 0, "lost_x_m": None, "passes": 0, "pass_len_m": None,
           "open_options": None, "gap_to_attack_m": None, "m7_ahead_of_ball_m": None}
    lens, opts, gaps, m7 = [], [], [], []
    prev_owner = (trace[0]["team"], trace[0]["player"])
    prev_pos = P(trace[0]["left"][trace[0]["player"]])
    for k, o in enumerate(trace):
        if k > 0 and o["mode"] != 0:
            break
        b = P(o["ball"])
        if o["team"] == 1:
            out["lost_10s"] = 1; out["lost_x_m"] = float(b[0]); break
        if o["team"] == 0:
            c = o["player"]; cp = P(o["left"][c])
            if b[0] > 17.5:
                out["final_third_10s"] = 1
            if (0, c) != prev_owner:
                out["passes"] += 1; lens.append(float(np.linalg.norm(cp - prev_pos)))
            prev_owner, prev_pos = (0, c), cp
            opp = [P(q) for q in o["right"]]
            n = 0
            for s in range(1, 11):
                if s == c:
                    continue
                r = P(o["left"][s])
                if r[0] - cp[0] >= 5 and np.linalg.norm(r - cp) <= 25 and c3._gap(cp, r, opp) > 2.5 \
                        and min(np.linalg.norm(r - q) for q in opp[1:]) > 3:
                    n += 1
            opts.append(n)
            gaps.append(min(np.linalg.norm(P(o["left"][s]) - cp) for s in (8, 9, 10) if s != c))
            m7.append(float(P(o["left"][7])[0] - b[0]))
    out["pass_len_m"] = float(np.mean(lens)) if lens else None
    out["open_options"] = float(np.mean(opts)) if opts else None
    out["gap_to_attack_m"] = float(np.mean(gaps)) if gaps else None
    out["m7_ahead_of_ball_m"] = float(np.mean(m7)) if m7 else None
    return out


def _fix(u, slot):
    u.set_position_roles("left", True)


def _fix_idea(u, slot):
    _fix(u, slot)
    u.set_mindset_positioning("left", True)
    for s in ATT:
        u.set_mindset("left", s, 1.0)
    for s in ANCH:
        u.set_mindset("left", s, 0.25)


sr.SITUATIONS["buildup_diag"] = {"trigger": trigger, "measure": measure,
                                 "arms": {"fix": _fix, "fix_idea": _fix_idea},
                                 "base": "fix", "test": "fix_idea", "primary": ("final_third_10s",)}

if __name__ == "__main__":
    sr.main()
