"""Snapshot pools for moment-policy training (outfield/env/moment.py, docs/policies/CONTRACT.md).

    PYTHONPATH=upstream:. python -m manager.moment_pool deep_regain --ours lowblock \\
        --seeds $(seq 14500 14599) --jobs 6 --out runs/pools/deep_regain_lowblock_train.pkl
    PYTHONPATH=upstream:. python -m manager.moment_pool lost_ball --ours gegen \\
        --seeds $(seq 13500 13599) --jobs 6 --out runs/pools/lost_ball_gegen_train.pkl

Whole matches, the game's hard AI on both sides (0.95), our side in one style (levers as the frozen
tests set them), theirs one habit per seed in rotation (HABITS, seed % 5). A snapshot is taken each
time the trigger fires, at least GAP_STEPS apart and HORIZON before the end. Each snapshot:
{state (zlib-compressed pickle of OutfieldEnv.get_state()), slots, theirs, seed, step}.

Triggers:
- deep_regain (C2 carrier): we win the ball in open play in our half; slots = (the carrier,)
  (manager.carrier_test.DeepRegain).
- lost_ball (B hunters): they win the ball from us in open play; slots = our 3 outfield players
  nearest their carrier (manager.policy_runner.CounterPress).

Keep training, evaluation and test seeds apart (docs/policies/REPORT.md, seeds table).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import multiprocessing
import pickle
import zlib
from pathlib import Path

import numpy as np

HABITS = ("short_passer", "long_baller", "dribbler", "quick_counter", "through_ball")
GAP_STEPS = 50
HORIZON = 100
TRIGGERS = ("deep_regain", "lost_ball", "set_piece")


def _trigger(name):
    if name == "deep_regain":
        from manager.carrier_test import DeepRegain
        t = DeepRegain()
        return lambda obs, raw: (lambda c: None if c is None else (c,))(t.start(raw))
    if name == "lost_ball":
        from manager.policy_runner import CounterPress
        t = CounterPress()
        return lambda obs, raw: t.start(obs, raw)
    if name == "set_piece":
        from manager.set_piece_moments import SetPieceTrigger
        t = SetPieceTrigger()
        return lambda obs, raw: t.start(raw)
    raise ValueError(f"trigger: one of {TRIGGERS}")


def harvest(job) -> list[dict]:
    trigger, ours, seed, max_snaps = job
    from manager.policy_runner import match_config, setup_ours, setup_theirs
    from outfield.env import HEADS, OutfieldEnv
    theirs = HABITS[seed % len(HABITS)]
    env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_slots=range(1, 11),
                      ai_on_ball=False, config=match_config(ours, shadow=False))
    obs = env.reset(seed=seed)
    u = env._env.unwrapped
    setup_ours(u, ours)
    setup_theirs(u, theirs)
    fire = _trigger(trigger)
    idle = {h: np.zeros(11, int) for h in HEADS}
    idle["power"] = np.zeros(11)
    snaps, last = [], -GAP_STEPS
    try:
        while True:
            obs, _, term, trunc, _ = env.step(idle)
            if term or trunc:
                break
            slots = fire(obs, env.raw_list[0])
            if slots and env.steps - last >= GAP_STEPS and env.steps < 3000 - HORIZON:
                snaps.append({"state": zlib.compress(pickle.dumps(env.get_state()), 3), "slots": tuple(slots),
                              "theirs": theirs, "seed": seed, "step": env.steps})
                last = env.steps
                if max_snaps and len(snaps) >= max_snaps:
                    break
    finally:
        env.close()
    return snaps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trigger", choices=TRIGGERS)
    p.add_argument("--ours", required=True, choices=("default", "gegen", "lowblock", "gegen2"))
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--max-snaps", type=int, default=0, help="per match, 0 = all")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from manager.policy_runner import match_config
    ctx = multiprocessing.get_context("spawn")
    snaps = []
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as ex:
        for s in ex.map(harvest, [(a.trigger, a.ours, seed, a.max_snaps) for seed in a.seeds]):
            snaps += s
    meta = {"trigger": a.trigger, "ours": a.ours, "scenario": "11_vs_11_stochastic",
            "config": match_config(a.ours, shadow=False), "seeds": list(a.seeds), "habits": list(HABITS),
            "created": dt.datetime.now().isoformat(timespec="seconds")}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"meta": meta, "snaps": snaps}, f)
    by = {h: sum(s["theirs"] == h for s in snaps) for h in HABITS}
    print(f"{out}: {len(snaps)} moments from {len(a.seeds)} matches ({out.stat().st_size / 1e6:.0f} MB); "
          f"by habit {by}")


if __name__ == "__main__":
    main()
