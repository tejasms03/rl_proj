"""Piece B: what the game's AI does on a lost-ball pool, as the hunter task counts it.

Every moment of the pool once, the hunters deferring every step (the engine's own counter-press),
through MomentEnv (task "hunter"): the shares of each ending, the reward terms, the return under
the B_hunters weights. This is the number a trained policy's evaluation on the same pool is read
against (and the gate is set from).

    PYTHONPATH=upstream:. python -m manager.hunter_pool_check --pool runs/pools/lost_ball_gegen_eval.pkl

--write: store each moment's engine outcome in the pool file (snap["engine"]), for the paired
hunter reward (HunterTask(paired=True)) and for reading an evaluation as policy minus engine.

--verify N (default 20): on the first N moments, also replay the moment in the same env with no
policy slots (the AI alone) and compare the ending and its step with the deferring hunters'.
They must be identical: deferring is the residual default.
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np


def verify(env, snaps, act) -> int:
    """Moments where deferring hunters and the AI alone end differently (ending, step)."""
    from outfield.env.env import OutfieldEnv
    from outfield.env.moment import HunterTask, snapshot_state
    idle = {k: v for k, v in act.items() if k != "defer"}
    bad = 0
    for i, snap in enumerate(snaps):
        env.snaps = [snap]
        env.reset()
        while True:
            _, _, term, trunc, info = env.step(act)
            if term or trunc:
                break
        a = (info["outcome"], info["moment"]["window_steps"])
        env.set_state(snapshot_state(snap))
        env._levers(snap["theirs"])
        env.set_policy_slots(())
        t, k = HunterTask(env.task.window_steps), 0
        t.reset(env, snap)
        while True:
            _, _, term, trunc, _ = OutfieldEnv.step(env, idle)
            k += 1
            raw = env.raw_list[0]
            t.observe(raw)
            why = "match_end" if (term or trunc) else t.window_end(raw, k)
            if why:
                break
        b = (t.outcome()[1] if why != "match_end" else "match_end", k)
        if a != b:
            bad += 1
            print(f"  distinto, momento {i} (seed {snap['seed']}, paso {snap['step']}): defer {a} vs IA sola {b}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", type=int, default=20, help="moments to compare defer vs the AI alone")
    ap.add_argument("--pool", default="runs/pools/lost_ball_gegen_eval.pkl")
    ap.add_argument("--limit", type=int, default=0, help="first N moments only, 0 = all")
    ap.add_argument("--write", action="store_true", help="save each moment's engine outcome into the pool")
    a = ap.parse_args()
    from mappo.presets import HUNTER
    from outfield.env import HEADS
    from outfield.env.moment import HunterTask, MomentEnv

    env = MomentEnv(seed=0, moment={"pool": a.pool, "task": "hunter"})
    snaps = env.snaps[:a.limit] if a.limit else list(env.snaps)
    act = {h: np.zeros(11, int) for h in HEADS}
    act["power"] = np.zeros(11)
    act["defer"] = np.ones(11, int)
    ends, rets, secs, third, by = Counter(), [], [], [], {}
    try:
        if a.verify:
            n_v = min(a.verify, len(snaps))
            bad = verify(env, snaps[:n_v], act)
            print(f"Defer vs the AI alone, same env: {n_v - bad} of {n_v} moments identical.\n")
        for snap in snaps:
            env.snaps = [snap]
            env.reset()
            while True:
                _, r, term, trunc, info = env.step(act)
                if term or trunc:
                    break
            m = info["moment"]
            ends[info["outcome"]] += 1
            snap["engine"] = {"won_back": float(m["won_back"]), "foul_ours": float(m["foul_ours"]),
                              "our_third": float(m["our_third"]), "end": info["outcome"]}
            rets.append(sum(HUNTER[k] * m[k] for k in ("won_back", "foul_ours", "our_third")))
            secs.append(m["window_steps"] / 10.0)
            third.append(m["our_third"])
            w = by.setdefault(snap["theirs"], [0, 0])
            w[0] += info["outcome"] == "won_back"
            w[1] += 1
    finally:
        env.close()
    if a.write:
        assert not a.limit, "--write needs the whole pool"
        import pickle
        with open(a.pool, "wb") as f:
            pickle.dump({"meta": env.pool["meta"], "snaps": snaps}, f)
        print(f"Engine outcomes written into {a.pool}.\n")
    n = len(snaps)
    se = lambda p: (p * (1 - p) / n) ** 0.5
    print(f"# Hunters: the engine on `{a.pool}` (always defer), n = {n} moments\n")
    print("| Ending | Share ± SE |\n|---|---|")
    for e in HunterTask.ENDS:
        p = ends[e] / n
        print(f"| {e} | {p:.3f} ± {se(p):.3f} |")
    print(f"\nTheirs on the ball in our third: {np.mean(third):.3f}. Window length, median: "
          f"{np.median(secs):.1f} s. Return under B_hunters weights: {np.mean(rets):.3f} ± "
          f"{np.std(rets) / n ** 0.5:.3f}.")
    print("Won back by habit: " + ", ".join(f"{h} {w[0] / w[1]:.2f} (n {w[1]})" for h, w in sorted(by.items())) + ".")


if __name__ == "__main__":
    main()
