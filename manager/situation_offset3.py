"""Position-offset test v3 (2026-12-08): the same situation as manager/situation_offset.py on the
offset-v3 engine (offset translation as v2; attack/defend offset switched on actual possession).
Pass mark: runs/situations/offset_v3/PREREGISTERED.md.

    PYTHONPATH=ops/local/engine_offset3:upstream:. python -m manager.situation_offset3 offset_v3 --seeds 7681-7720 --jobs 8
"""
import json
from pathlib import Path

from manager import situation_offset as so
from manager import situation_replay as sr

sr.SITUATIONS["offset_v3"] = dict(sr.SITUATIONS["offset"])

if __name__ == "__main__":
    sr.main()
    log = Path("runs/situations/offset_v3/situations.jsonl")
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    L, _ = so.profile_table(rows)
    summ = Path("runs/situations/offset_v3/summary.md")
    summ.write_text(summ.read_text() + "\n".join(L) + "\n")
    print("\n".join(L))
