"""Overlap round 3 screen (exploratory, spare seeds 10581-10620, not counted): finishing the move.
Round 2 (after.py, ops/diag/evidence/overlap_after_summary.md): with the round-2 fix the full-back
gets it in 27% more moments, but 37 m from the byline with 0.07 of ours in the box; 1 cross in 40
receptions; shots −0.09 ± 0.06, xG −0.031 ± 0.018. Engine reasons found: one attacking runner at a
time, chosen up the touchline (teamAIcontroller.cpp SelectAttackingRunPlayer); flat high-pass
penalty danger += 0.4 (elizacontroller.cpp _GetPassingOdds).

    PYTHONPATH=<rl_overlap_diag>/ops/local/engine_fin:<rl_overlap_diag>/upstream:<rl_overlap_diag>:<this dir> \
        python -m screen3 overlap_fin --seeds 10581-10620 --jobs 6

Arms (all but none have the round-2 fix: early run, pass bonus 0.1, winger holds 1.5 s):
  none     no overlap
  fix      round-2 fix (the base for this screen)
  box      fix + striker (slot 9) runs into the box while the full-back has it in their half
  cross    fix + no flat high-pass penalty for the full-back's passes into the box from their wide third
  both     fix + box + cross
Measure: after.py (receptions, box numbers, what he does next, crosses / shots / xG in 10 s)."""
import after                                   # registers overlap_after (measure), screen arms
from manager import situation_overlap as v1
from manager import situation_replay as sr

STRIKER = 9
_clear0 = sr._clear


def _clear(u):
    _clear0(u)
    u.set_overlap_finish("left", -1, False)


sr._clear = _clear


def _arm(box, cross):
    def f(u, slot):
        for winger, fb in v1.PAIRS.items():
            u.set_overlap("left", fb, winger)
        u.set_overlap_options("left", True, 0.1, 1.5)
        u.set_overlap_finish("left", STRIKER if box else -1, cross)
    return f


sr.SITUATIONS["overlap_fin"] = {**sr.SITUATIONS["overlap_after"],
    "arms": {"none": lambda u, s: None, "fix": _arm(False, False), "box": _arm(True, False),
             "cross": _arm(False, True), "both": _arm(True, True)},
    "base": "fix", "test": "both"}

if __name__ == "__main__":
    sr.main()
