"""Position-offset test v2 (2026-12-08): the same situation as manager/situation_offset.py (v1,
frozen) on the offset-v2 engine (full offset added after the support field; no laziness or
offside-trap pull for offset players). Pass mark: runs/situations/offset_v2/PREREGISTERED.md.

    PYTHONPATH=ops/local/engine_offset2:upstream:. python -m manager.situation_offset2 offset_v2 --seeds 7641-7680 --jobs 8
"""
import json
from pathlib import Path

from manager import situation_offset as so
from manager import situation_replay as sr

sr.SITUATIONS["offset_v2"] = dict(sr.SITUATIONS["offset"])

if __name__ == "__main__":
    sr.main()
    log = Path("runs/situations/offset_v2/situations.jsonl")
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    L, _ = so.profile_table(rows)
    summ = Path("runs/situations/offset_v2/summary.md")
    summ.write_text(summ.read_text() + "\n".join(L) + "\n")
    print("\n".join(L))
