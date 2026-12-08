"""Overlap round 3, why did A and B barely move? (exploratory). Same moments and arms as screen3.py
(seeds 10581-10620). After the full-back first gets the ball: striker (9) x and in-box at 1/2/3 s,
ours in the box at 1/2/3 s; while he keeps it: frames where B's conditions hold (full-back 20 m+
past halfway in obs metres AND |y| >= 12 m AND a teammate in the box), and where only one holds."""
import numpy as np

import screen3                                  # arms, overlap_fin
from manager import situation_overlap as v1
from manager import situation_replay as sr

MX, MY = sr.MX, 34.0 / 0.42
BOX_X, BOX_Y = 52.5 - 16.5, 20.16
P = lambda q: np.array([q[0] * MX, q[1] * MY])
inbox = lambda p: p[0] > BOX_X and abs(p[1]) < BOX_Y


def m(trace, slot):
    fb = v1.PAIRS[slot]
    out = {"c_got": 0, **{f"c_st_x_{t}s": None for t in (1, 2, 3)}, **{f"c_st_box_{t}s": None for t in (1, 2, 3)},
           **{f"c_box_us_{t}s": None for t in (1, 2, 3)}, "c_zone_frames": None, "c_zone_and_mate": None,
           "c_mate_in_box_frames": None, "c_hold_frames": None}
    k0 = next((k for k, o in enumerate(trace) if o["team"] == 0 and o["player"] == fb), None)
    if k0 is None or any(o["mode"] != 0 for o in trace[1:k0 + 1]):
        return out
    out["c_got"] = 1
    for t in (1, 2, 3):
        k = k0 + 10 * t
        if k < len(trace) and all(o["mode"] == 0 for o in trace[k0:k + 1]):
            o = trace[k]; st = P(o["left"][9])
            out[f"c_st_x_{t}s"] = float(st[0]); out[f"c_st_box_{t}s"] = int(inbox(st))
            out[f"c_box_us_{t}s"] = int(sum(inbox(P(q)) for q in o["left"][1:]))
    zone = both = mate = hold = 0
    for o in trace[k0:k0 + 50]:
        if o["mode"] != 0 or not (o["team"] == 0 and o["player"] == fb):
            if o["team"] in (1,) or o["mode"] != 0:
                break
            continue
        hold += 1
        p = P(o["left"][fb])
        z = p[0] >= 20.0 and abs(p[1]) >= 12.0
        mb = any(inbox(P(o["left"][s])) for s in range(1, 11) if s != fb)
        zone += int(z); mate += int(mb); both += int(z and mb)
    out.update({"c_zone_frames": int(zone), "c_zone_and_mate": int(both), "c_mate_in_box_frames": int(mate), "c_hold_frames": int(hold)})
    return out


sr.SITUATIONS["overlap_fincheck"] = {**sr.SITUATIONS["overlap_fin"], "measure": m, "primary": ("c_got",)}

if __name__ == "__main__":
    sr.main()
