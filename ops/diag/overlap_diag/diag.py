"""Where does the overlap break? (exploratory, no pass mark). Run from the rl_overlap_diag worktree
(origin/duty-overlap, detached) with its pinned overlap engine:
    PYTHONPATH=<shim>:upstream:.:<this dir> python -m diag overlap_diag --seeds 10501-10520 --jobs 6
For every 'winger receives in their half' moment, both arms (none / overlap), it records, while the
winger keeps the ball: was the overlap ON (full-back ahead of the ball, free, lane open), the
engine's goal-distance rating of full-back vs winger, the numbers on that flank, and what the
winger did with the ball (pass to full-back / pass to someone else / lost / shot / still had it)."""
import numpy as np

from manager import situation_overlap as v1
from manager import situation_replay as sr

v1.PAIRS.clear()
v1.PAIRS.update({8: 1, 10: 4})
MX, MY = sr.MX, 34.0 / 0.42
GX = 52.5


def fr(p):  # engine forwardRating (player.cpp:546): closeness to their goal centre, ^1.5
    d = np.hypot(GX - p[0], p[1])
    return (1 - np.clip(d / 105.0, 0, 1)) ** 1.5


def seg_dist(a, b, p):
    ab, ap = b - a, p - a
    t = np.clip(ap @ ab / max(ab @ ab, 1e-9), 0, 1)
    return float(np.linalg.norm(a + t * ab - p))


def m(o, team, i):
    q = o["left" if team == 0 else "right"][i]
    return np.array([q[0] * MX, q[1] * MY])


def diag(trace, slot):
    w, fb = slot, v1.PAIRS[slot]
    out = v1.measure(trace, slot)
    side = np.sign(m(trace[0], 0, w)[1]) or 1.0
    on_any, on_frames, fr_gap, fb_free, lane = 0, 0, [], [], []
    first_on = None
    outcome, spell = "kept it (10 s)", 0
    for k, o in enumerate(trace):
        if k > 0 and o["mode"] != 0:
            outcome = "restart"; break
        own = (o["team"], o["player"])
        if o["team"] == 1:
            outcome = "lost it"; break
        if o["team"] == 0 and own[1] != w:
            outcome = "passed to full-back" if own[1] == fb else f"passed to {own[1]}"; break
        spell = k
        if o["team"] != 0:
            continue
        pw, pf = m(o, 0, w), m(o, 0, fb)
        opp = np.array([m(o, 1, i) for i in range(1, 11)])
        free = float(np.min(np.hypot(*(opp - pf).T)))
        ln = min(seg_dist(pw, pf, q) for q in opp)
        ahead = pf[0] > pw[0] + 2.0
        on = ahead and free > 5.0 and ln > 2.5
        on_frames += on; on_any |= on
        if on and first_on is None:
            first_on = k
        if ahead:
            fr_gap.append(fr(pf) - fr(pw)); fb_free.append(free); lane.append(ln)
    o = trace[min(15, len(trace) - 1)]          # numbers on the winger's flank 1.5 s in
    b = np.array([o["ball"][0] * MX, o["ball"][1] * MY])
    zone = lambda p: p[1] * side > 12.0 and p[0] > b[0] - 5.0
    us = sum(zone(m(o, 0, i)) for i in range(1, 11))
    them = sum(zone(m(o, 1, i)) for i in range(1, 11))
    oc = {"d_pass_fb": outcome == "passed to full-back",
          "d_pass_other": outcome.startswith("passed to ") and outcome != "passed to full-back",
          "d_lost": outcome.startswith("lost it"), "d_kept": outcome.startswith("kept it"),
          "d_restart": outcome.startswith("restart")}
    out.update({**{k: int(v) for k, v in oc.items()}, "d_spell_s": spell / 10, "d_on_any": int(on_any),
                "d_on_s": on_frames / 10, "d_first_on_s": first_on / 10 if first_on is not None else None,
                "d_on_late": int(first_on is None and fb_free != [] ), "d_fr_gap": float(np.mean(fr_gap)) if fr_gap else None,
                "d_fb_free_m": float(np.mean(fb_free)) if fb_free else None,
                "d_lane_m": float(np.mean(lane)) if lane else None,
                "d_flank_us": int(us), "d_flank_them": int(them)})
    return out


sr.SITUATIONS["overlap_diag"] = dict(sr.SITUATIONS["overlap"])
sr.SITUATIONS["overlap_diag"]["measure"] = diag

if __name__ == "__main__":
    sr.main()
