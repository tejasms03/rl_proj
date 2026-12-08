"""Overlapping full-back, situation check v2 (2026-12-08): the real pairs.
Pass mark: runs/situations/overlap_v2/PREREGISTERED.md.

    PYTHONPATH=ops/local/engine_overlap:upstream:. python -m manager.situation_overlap2 overlap_v2 --seeds 7801-7840 --jobs 8

v1 (manager/situation_overlap.py, frozen) took slots from the scrambled role labels and paired
centre-back 3 with winger 10 and holding mid 6 with full-back 1. Here the pairs come from
manager/slots.py on attack-run (OVERLAP_PAIRS): winger 8 -> full-back 1, winger 10 -> full-back 4.
Trigger, arms, measures as v1.
"""
from manager import situation_overlap as v1
from manager import situation_replay as sr

v1.PAIRS.clear()
v1.PAIRS.update({8: 1, 10: 4})     # manager/slots.py OVERLAP_PAIRS: winger -> full-back
sr.SITUATIONS["overlap_v2"] = dict(sr.SITUATIONS["overlap"])

if __name__ == "__main__":
    sr.main()
