"""Overlap round 2: what happens AFTER the full-back gets the ball? (exploratory, spare seeds, no
pass mark). Round 1 (screen.py, ops/diag/evidence/overlap_screen_summary.md) fixed the pass: early
run + pass nudge + winger waits took passes to the full-back from 0.05 to 0.21 per moment, but
crosses +0.01 ± 0.02, shots −0.01 ± 0.04, xG −0.004 ± 0.013. This measures the next link.

    cd <scratch dir>; PYTHONPATH=<rl_overlap_diag>/ops/local/engine_fix:<rl_overlap_diag>/upstream:<rl_overlap_diag>:<this dir> \
        python -m after overlap_after --seeds 10541-10580 --jobs 3

Arms: none / fix (early run, pass bonus 0.1, winger holds 1.5 s; pairs 8->1, 10->4). For the first
time the full-back gets the ball within 10 s: where (metres from the byline, from the touchline),
how free, ours / theirs in the box, how long he keeps it, and what comes next within 5 s:
ball into the box loose (cross), pass to a man in the box, pass back (receiver 3+ m behind him),
other pass, lost (includes a shot the keeper holds), restart (game mode recorded)."""
import numpy as np

import screen                                  # registers overlap_screen arms, pairs 8->1, 10->4
from manager import situation_overlap as v1
from manager import situation_replay as sr

MX, MY = sr.MX, 34.0 / 0.42
BOX_X, BOX_Y = 52.5 - 16.5, 20.16


def P(q):
    return np.array([q[0] * MX, q[1] * MY])


def in_box(p):
    return p[0] > BOX_X and abs(p[1]) < BOX_Y


NEXT = ("cross", "pass_box", "pass_back", "pass_other", "lost", "restart", "kept")


def after(trace, slot):
    fb = v1.PAIRS[slot]
    out = v1.measure(trace, slot)
    r = {"r_got": 0, "r_to_byline_m": None, "r_from_touch_m": None, "r_free_m": None, "r_box_us": None,
         "r_box_them": None, "r_hold_s": None, "r_mode": None, **{"r_" + n: 0 for n in NEXT}}
    k0 = next((k for k, o in enumerate(trace) if o["mode"] == 0 and o["team"] == 0 and o["player"] == fb
               and (k == 0 or trace[k - 1]["mode"] == 0)), None)
    if k0 is not None and all(o["mode"] == 0 for o in trace[:k0 + 1]):
        o = trace[k0]
        p = P(o["left"][fb])
        opp = [P(q) for q in o["right"]]
        r.update({"r_got": 1, "r_to_byline_m": float(52.5 - p[0]), "r_from_touch_m": float(34.0 - abs(p[1])),
                  "r_free_m": float(min(np.linalg.norm(q - p) for q in opp[1:])),
                  "r_box_us": int(sum(in_box(P(q)) for q in o["left"][1:])),
                  "r_box_them": int(sum(in_box(q) for q in opp[1:]))})
        nxt, last_k, loose_k = "kept", k0, None
        for k in range(k0 + 1, min(len(trace), k0 + 51)):
            o = trace[k]
            if o["mode"] != 0:
                nxt = "restart"; r["r_mode"] = o["mode"]; break
            if o["team"] == 0 and o["player"] == fb:
                last_k, loose_k = k, None; continue
            if o["team"] == -1:
                if loose_k is None:
                    loose_k = k
                if k - loose_k <= 15 and in_box(P(o["ball"])):
                    nxt = "cross"; break
                continue
            if o["team"] == 1:
                nxt = "lost"; break
            q = P(o["left"][o["player"]])
            nxt = "pass_box" if in_box(q) else ("pass_back" if q[0] < p[0] - 3.0 else "pass_other")
            break
        r["r_" + nxt] = 1
        r["r_hold_s"] = (last_k - k0) / 10
    out.update(r)
    return out


sr.SITUATIONS["overlap_after"] = {**sr.SITUATIONS["overlap_screen"], "measure": after,
    "arms": {"none": sr.SITUATIONS["overlap_screen"]["arms"]["none"],
             "fix": sr.SITUATIONS["overlap_screen"]["arms"]["early_bonus_hold"]},
    "base": "none", "test": "fix"}

if __name__ == "__main__":
    sr.main()
