"""Stall-breaker check, v2 (2026-12-08): pass mark runs/stall_v2/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.stall_check_v2 --jobs 2

As manager.stall_check, with the v2 breaker (the marker of a carrier standing on the ball charges
to win it), more known frozen seeds (A) and fresh seeds (B)."""
from pathlib import Path

from manager import stall_check as v1

v1.OUT = Path("runs/stall_v2")
v1.KNOWN = [4104, 4106, 4209, 4223, 4306, 4349, 4357]
v1.SEEDS = list(range(4401, 4465))

if __name__ == "__main__":
    v1.main()
