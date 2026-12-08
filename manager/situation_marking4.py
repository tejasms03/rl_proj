"""Tight-marking situation check v4 (2026-12-08): v3 on the right players.
Pass mark: runs/situations/marking_tight_v4/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.situation_marking4 --seeds 10001-10040 --jobs 3

v1-v3 used slots by role label: marker slot 4 (plays full-back) on their slot 2 (plays
centre-back). Real map (manager/slots.py): our centre-back slot 2 marks their striker slot 9.
Everything else as v3 (measure from 3 s, their ball, open play, their striker in our half).
"""
import sys

import numpy as np

from manager import situation_marking as smk
from manager import situation_marking3 as sm3
from manager import situation_replay as sr
from manager import slots

smk.CB, smk.CF = slots.CB_A, slots.STRIKER          # 2 marks 9

sr.SITUATIONS["marking_tight_v4"] = {**sr.SITUATIONS["marking_tight_v3"]}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.argv.insert(1, "marking_tight_v4")
    sr.main()
    import json
    rows = [json.loads(l) for l in open("runs/situations/marking_tight_v4/situations.jsonl")]
    by = {}
    for r in rows:
        v = r["marking"]["dist_3s_on_m"]
        if v is not None:
            by.setdefault(r["seed"], []).append(v)
    m = np.array([np.mean(v) for v in by.values()])
    ok = m.mean() < 5.0
    with open("runs/situations/marking_tight_v4/summary.md", "a") as f:
        f.write(f"\nPass mark (2): mean distance with the order: {m.mean():.2f} ± "
                f"{m.std(ddof=1)/np.sqrt(len(m)):.2f} m ({len(m)} matches) -> "
                f"{'under 5 m 🟢' if ok else 'not under 5 m 🔴'}. Overall verdict needs (1) and (2).\n")
