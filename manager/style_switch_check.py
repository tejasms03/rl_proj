"""Does switching style mid-match leave anything of the old style behind? (2026-12-08)

    PYTHONPATH=ops/local/engine_habit5:upstream:. nice -n 19 python -m manager.style_switch_check

1. KICK-OFF: a whole match with the style applied by manager.style_registry equals the saved screen
   match (runs/style_habit_screen/npz, seed 11101, theirs dribbler) on every recorded array.
2. SWITCH: play style A to step 1000, snapshot the engine. (a) same env, A still set: restore,
   apply_style(B) (clears A first). (b) fresh env (no setters at all): restore, apply B only.
   Both play 300 steps; every step's ball, players, owner and score must be identical.
   All 12 ordered pairs of the 4 styles.
3. CONTROL (must FAIL): as (a) but apply B without clearing (gegen -> lowblock). If this is identical
   too, the check cannot see a leftover and proves nothing.
Prints PASS / FAIL lines; exit 0 only if 1 and 2 pass and 3 fails.
"""
from __future__ import annotations

import sys
import tempfile

import numpy as np

from manager.style_registry import STYLES, apply_style

SEED, HABIT, PREFIX, STEPS = 11101, "dribbler", 1000, 300
CFG = {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}


def make_env():
    from outfield.env import OutfieldEnv
    env = OutfieldEnv("11_vs_11_stochastic", seed=SEED, sampler=None, ai_slots=range(1, 11), config=dict(CFG))
    env.reset(seed=SEED)
    return env


def habits(core):
    for p in range(1, 11):
        core.set_on_ball_style("right", p, HABIT)


def step(env, n):
    obs = None
    out = []
    for _ in range(n):
        a = {h: np.zeros(11, int) for h in env.masks}
        a["power"] = np.zeros(11)
        env.step(a)
        r = env.raw_list[0]
        out.append(np.concatenate([np.ravel(r["ball"]), np.ravel(r["left_team"]), np.ravel(r["right_team"]),
                                   [r["ball_owned_team"], r["ball_owned_player"]], np.ravel(r["score"])]))
    return np.array(out)


def kickoff():
    from manager import engine_styles as es
    from outfield import env as oe
    ok = True
    for style in ("gegen", "lowblock"):
        reset0 = oe.OutfieldEnv.reset

        def reset(self, *a, **k):
            o = reset0(self, *a, **k)
            core = self._env.unwrapped
            apply_style(core, style)
            habits(core)
            return o
        oe.OutfieldEnv.reset = reset
        es.STYLES[f"reg_{style}"] = {}
        with tempfile.TemporaryDirectory() as tmp:
            es.play(f"reg_{style}", SEED, tmp)
            new = np.load(f"{tmp}/m_reg_{style}_{SEED}.npz")
            old = np.load(f"runs/style_habit_screen/npz/m_{style}-{HABIT}_{SEED}.npz")
            bad = [k for k in old.files if not np.array_equal(old[k], new[k])]
        oe.OutfieldEnv.reset = reset0
        print(f"KICK-OFF {style}: {'PASS identical' if not bad else 'FAIL differs in ' + ','.join(bad)}", flush=True)
        ok &= not bad
    return ok


def switch():
    ok = True
    for a in STYLES:
        env = make_env(); core = env._env.unwrapped
        apply_style(core, a); habits(core)
        step(env, PREFIX)
        snap = core.get_state({})
        for b in STYLES:
            if a == b:
                continue
            core.set_state(snap); apply_style(core, b)
            ta = step(env, STEPS)
            env2 = make_env(); c2 = env2._env.unwrapped
            c2.set_state(snap); apply_style(c2, b, clear=False); habits(c2)
            tb = step(env2, STEPS)
            same = ta.shape == tb.shape and np.array_equal(ta, tb)
            first = None if same else int(np.argmax(np.any(ta != tb, axis=1)))
            print(f"SWITCH {a} -> {b}: {'PASS identical' if same else f'FAIL first differs at step {first}'}", flush=True)
            ok &= same
    return ok


def control():
    env = make_env(); core = env._env.unwrapped
    apply_style(core, "gegen"); habits(core)
    step(env, PREFIX)
    snap = core.get_state({})
    core.set_state(snap); apply_style(core, "lowblock", clear=False)
    ta = step(env, STEPS)
    env2 = make_env(); c2 = env2._env.unwrapped
    c2.set_state(snap); apply_style(c2, "lowblock", clear=False); habits(c2)
    tb = step(env2, STEPS)
    differs = not np.array_equal(ta, tb)
    print(f"CONTROL gegen -> lowblock without clearing: {'PASS (differs, the check can see leftovers)' if differs else 'FAIL (identical: the check is blind)'}", flush=True)
    return differs


if __name__ == "__main__":
    r = [kickoff(), switch(), control()]
    print("ALL PASS" if all(r) else "NOT ALL PASS")
    sys.exit(0 if all(r) else 1)
