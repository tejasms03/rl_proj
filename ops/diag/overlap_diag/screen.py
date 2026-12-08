"""Overlap fixes, screen (exploratory, spare seeds, not counted): which fix moves the broken link?
    PYTHONPATH=<engine_fix>:upstream:.:<this dir> python -m screen overlap_screen --seeds 10516-10530 --jobs 6
Arms: none / overlap (as before) / early / early_bonus / early_bonus_hold. Measures as diag.py."""
from manager import situation_replay as sr
import diag  # noqa: F401  (pairs 8->1, 10->4; registers overlap_diag with the diagnosis measure)
from manager import situation_overlap as v1

_clear0 = sr._clear


def _clear(u):
    _clear0(u)
    u.set_overlap_options("left", False, 0.0, 0.0)


sr._clear = _clear


def _arm(early, bonus, hold):
    def f(u, slot):
        for winger, fb in v1.PAIRS.items():
            u.set_overlap("left", fb, winger)
        u.set_overlap_options("left", early, bonus, hold)
    return f


sr.SITUATIONS["overlap_screen"] = {**sr.SITUATIONS["overlap_diag"],
    "arms": {"none": lambda u, s: None, "overlap": _arm(False, 0.0, 0.0), "early": _arm(True, 0.0, 0.0),
             "early_bonus": _arm(True, 0.1, 0.0), "early_bonus_hold": _arm(True, 0.1, 1.5)},
    "base": "none", "test": "early_bonus_hold"}

if __name__ == "__main__":
    sr.main()
