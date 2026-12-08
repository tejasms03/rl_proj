"""Tight-marking situation check v2 (2026-12-08): situation_marking.py with the distance measured
from 3 s after they win the ball (the marker needs ~3 s to arrive from ~25 m; in a match the
order stays on all game). Pass mark: runs/situations/marking_tight_v2/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.situation_marking2 --seeds 5001-5030 --jobs 3
"""
import sys
from pathlib import Path

import numpy as np

from manager import situation_marking as smk
from manager import situation_replay as sr

FROM = 30   # steps (3 s)


def measure(trace, slot):
    d = []
    last = 0
    for t, o in enumerate(trace):
        if o["team"] == 0:
            last = 0
        elif o["team"] == 1:
            last = 1
        if t >= FROM and last == 1 and o["mode"] == 0:
            dx = (o["cb"][0] - o["cf"][0]) * sr.MX
            dy = (o["cb"][1] - o["cf"][1]) * smk.MY
            d.append(float(np.hypot(dx, dy)))
    tail = d[-20:]
    return {"steps_3s_on": len(d), "dist_3s_on_m": float(np.mean(d)) if d else None,
            "within_3m_3s_on": float(np.mean(np.array(d) < 3.0)) if d else None,
            "dist_last2s_m": float(np.mean(tail)) if tail else None}


sr.SITUATIONS["marking_tight_v2"] = {**sr.SITUATIONS["marking_tight"], "measure": measure,
                                     "primary": ("dist_3s_on_m",)}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.argv.insert(1, "marking_tight_v2")
    sr.main()
    rows = [__import__("json").loads(l) for l in open("runs/situations/marking_tight_v2/situations.jsonl")]
    by = {}
    for r in rows:
        v = r["marking"]["dist_3s_on_m"]
        if v is not None:
            by.setdefault(r["seed"], []).append(v)
    m = np.array([np.mean(v) for v in by.values()])
    ok = m.mean() < 5.0
    with open("runs/situations/marking_tight_v2/summary.md", "a") as f:
        f.write(f"\nPass mark (2): mean distance with the order, 3 s on: {m.mean():.2f} ± "
                f"{m.std(ddof=1)/np.sqrt(len(m)):.2f} m ({len(m)} matches) -> "
                f"{'under 5 m 🟢' if ok else 'not under 5 m 🔴'}. Overall verdict needs (1) and (2).\n")
