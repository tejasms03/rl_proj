"""Freeze re-check with the new duties on (2026-12-08): pass mark runs/duty_freeze/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.duty_freeze_check --jobs 4

As manager.stall_check (whole matches, compact, keeper v3, AI 0.95 v 0.95, opponent style from the
seed, played to full time, the freeze only recorded), stall breaker OFF in every match. "on" =
our side has set_press(3, 50 m, 10 m) and both centre-backs (slots 4, 5) set_step_out(12 m), set
again after every team-tactics change; "off" = no duties. Column "breaker" in the log = duties.
"""
from pathlib import Path

from manager import ai_env
from manager import stall_check as v1

v1.OUT = Path("runs/duty_freeze")
v1.KNOWN = [4104, 4106, 4209, 4223, 4306, 4349, 4357, 4447]
v1.SEEDS = list(range(5201, 5265))

_apply0 = ai_env.AIManagerEnv._apply


def _run(job):
    seed, on = job

    def _apply(self, side, style):
        _apply0(self, side, style)
        if on and side == "left":
            u = self.env._env.unwrapped
            u.set_press("left", 3, 50.0, 10.0)
            for s in (4, 5):
                u.set_step_out("left", s, 12.0)

    ai_env.AIManagerEnv._apply = _apply
    r = ai_env.play_fixed(seed, "compact", end_stalls=False, stall_breaker=False)
    r["breaker"] = on
    r.pop("styles")
    r["shots_against"] = len(r["shots_against"])
    return r


v1._run = _run

if __name__ == "__main__":
    v1.main()
