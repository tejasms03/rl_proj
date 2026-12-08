"""Situation replay, centre-back duty after the panic-clearance fix (2026-12-08).
Pass mark: runs/situations/cb_duty/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.situation_cb_duty --seeds 4831-4890 --jobs 2

Same tool and measures as `situation_replay.py cb_mindset`; arms: both centre-backs as given,
as stoppers (mindset 0 set as a duty: panic-clear over the defensive third, 35 m), as
ball-players (0.5: never panic-clear).
"""
import sys

from manager import situation_replay as sr

sr.SITUATIONS["cb_duty"] = {
    "trigger": sr.cb_trigger, "measure": sr.cb_measure,
    "arms": {"given": lambda u, s: None, "stopper": sr._mind(0.0), "ball_player": sr._mind(0.5)},
    "base": "stopper", "test": "ball_player",
    "primary": ("given_away", "kept_10s"),
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.argv.insert(1, "cb_duty")
    sr.main()
