"""Tight-marking situation check v3 (2026-12-08): v2 with the measure fixed.
Pass mark: runs/situations/marking_tight_v3/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.situation_marking3 --seeds 5301-5340 --jobs 2

v2's 36 cases over 15 m were traced: 24 had their striker in his own half (where the marker does not
follow) and many ran on past a restart or a goal (kick-off positions). v3 measures from 3 s on,
while they had the ball last, in open play, only while their striker is in our half, and stops at
the first restart or goal.
"""
import sys

import numpy as np

from manager import situation_marking as smk
from manager import situation_replay as sr

FROM = 30


def measure(trace, slot):
    d = []
    last = 0
    for t, o in enumerate(trace):
        if t > 0 and o["mode"] != 0:
            break                                   # restart or goal: stop measuring
        if o["team"] == 0:
            last = 0
        elif o["team"] == 1:
            last = 1
        if t >= FROM and last == 1 and o["cf"][0] < 0.0:
            dx = (o["cb"][0] - o["cf"][0]) * sr.MX
            dy = (o["cb"][1] - o["cf"][1]) * smk.MY
            d.append(float(np.hypot(dx, dy)))
    return {"steps_measured": len(d), "dist_3s_on_m": float(np.mean(d)) if d else None,
            "within_3m_3s_on": float(np.mean(np.array(d) < 3.0)) if d else None}


sr.SITUATIONS["marking_tight_v3"] = {**sr.SITUATIONS["marking_tight"], "measure": measure,
                                     "primary": ("dist_3s_on_m",)}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.argv.insert(1, "marking_tight_v3")
    sr.main()
    import json
    rows = [json.loads(l) for l in open("runs/situations/marking_tight_v3/situations.jsonl")]
    by = {}
    for r in rows:
        v = r["marking"]["dist_3s_on_m"]
        if v is not None:
            by.setdefault(r["seed"], []).append(v)
    m = np.array([np.mean(v) for v in by.values()])
    ok = m.mean() < 5.0
    with open("runs/situations/marking_tight_v3/summary.md", "a") as f:
        f.write(f"\nPass mark (2): mean distance with the order: {m.mean():.2f} ± "
                f"{m.std(ddof=1)/np.sqrt(len(m)):.2f} m ({len(m)} matches) -> "
                f"{'under 5 m 🟢' if ok else 'not under 5 m 🔴'}. Overall verdict needs (1) and (2).\n")
