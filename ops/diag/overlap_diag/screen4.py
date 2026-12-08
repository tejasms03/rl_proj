"""Overlap round 3b screen (exploratory, spare seeds 10581-10620, same as rounds 3/3a so paired; not
counted): the cross judged by the race to the landing spot. Round 3a's print (CROSSLOG, 1,071
candidates) found every ball into the box rated ~0.002 because upstream counts all landing-zone
defenders plus 2.5 s; removing the 0.4 penalty only moved it to 0.003.

    PYTHONPATH=<rl_overlap_diag>/ops/local/engine_fin3:<rl_overlap_diag>/upstream:<rl_overlap_diag>:<this dir> \
        python -m screen4 overlap_race --seeds 10581-10620 --jobs 6

Arms: none (no overlap) / fix (round-2 fix) / run (fix + striker runs on the cross) /
race (fix + cross judged by the race) / run_race (fix + run + race). Measure: after.py."""
import after                                   # registers overlap_after (measure), screen arms
from manager import situation_overlap as v1
from manager import situation_replay as sr

STRIKER = 9
_clear0 = sr._clear


def _clear(u):
    _clear0(u)
    u.set_overlap_finish("left", -1, False, False)


sr._clear = _clear


def _arm(run, race):
    def f(u, slot):
        for winger, fb in v1.PAIRS.items():
            u.set_overlap("left", fb, winger)
        u.set_overlap_options("left", True, 0.1, 1.5)
        u.set_overlap_finish("left", STRIKER if run else -1, race, race)
    return f


sr.SITUATIONS["overlap_race"] = {**sr.SITUATIONS["overlap_after"],
    "arms": {"none": lambda u, s: None, "fix": _arm(False, False), "run": _arm(True, False),
             "race": _arm(False, True), "run_race": _arm(True, True)},
    "base": "none", "test": "run_race", "primary": ("xg_10s",)}

if __name__ == "__main__":
    sr.main()
