"""Pressing situation check v2 (2026-12-08): the press check re-run on the current engine.
Pass mark: runs/situations/press_v2/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.situation_press2 press_v2 --seeds 5161-5200 --jobs 2
"""
from manager import situation_press  # noqa: F401  (registers press, patches _obs/_clear)
from manager import situation_replay as sr

sr.SITUATIONS["press_v2"] = dict(sr.SITUATIONS["press"])

if __name__ == "__main__":
    sr.main()
