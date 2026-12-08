"""Counter runs v3 (run into the gap, start after 1 s held), situation check (2026-12-08).
Pass mark: runs/situations/counter_v3/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.situation_counter3 counter_v3 --seeds 7101-7140 --jobs 3

Same trigger and arms as manager/situation_counter.py (slots 1, 2, 10, window 4 s), 15 s per replay
as manager/situation_counter2.py. v3's runs only start once the ball has been held 1 s, so the first
1 s of both arms is identical; situations where the ball is not held for that 1 s (lost, or a
restart) are left out of every measure (None): the lever cannot act on them.
Added measure open_lane_8s: share of the time (first 8 s, open play) that our carrier (not a runner)
has an open lane to a runner: runner > 5 m ahead and < 40 m away, no opponent within 2.5 m of the
straight line between them.
"""
import numpy as np

from manager import situation_counter as sc
from manager import situation_counter2 as sc2
from manager import situation_replay as sr

MY = 34 / 0.42


def _m(p):
    return np.array([p[0] * sr.MX, p[1] * MY])


def _gap(a, b, opps):
    ab = b - a
    L = float(np.dot(ab, ab))
    best = 1e9
    for o in opps:
        t = float(np.clip(np.dot(o - a, ab) / L, 0, 1)) if L > 0 else 0.0
        best = min(best, float(np.linalg.norm(a + t * ab - o)))
    return best


def held_1s(trace):
    return all(o["mode"] == 0 and o["team"] != 1 for o in trace[:11])


def open_lane(trace):
    steps = opened = 0
    for k, o in enumerate(trace[:81]):
        if k > 0 and o["mode"] != 0:
            break
        c = o["player"]
        if o["team"] != 0 or c in sc.RUNNERS:
            continue
        steps += 1
        cp = _m(o["left"][c])
        opps = [_m(p) for p in o["right"]]
        for s in sc.RUNNERS:
            rp = _m(o["left"][s])
            if rp[0] - cp[0] > 5 and np.linalg.norm(rp - cp) < 40 and _gap(cp, rp, opps) > 2.5:
                opened += 1
                break
    return opened / steps if steps else None


def measure(trace, slot):
    out = sc2.measure(trace, slot)
    out["open_lane_8s"] = open_lane(trace)
    if not held_1s(trace):
        return {k: None for k in out}
    return out


sr.SITUATIONS["counter_v3"] = {**sr.SITUATIONS["counter"], "measure": measure,
                               "primary": ("final_third_15s",)}

if __name__ == "__main__":
    sr.main()
