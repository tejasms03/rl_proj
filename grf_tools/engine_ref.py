"""Engine identity check: record reference traces, or compare against them (2026-12-03).

    PYTHONPATH=upstream:. python -m grf_tools.engine_ref record runs/engine_ref/before.npz
    PYTHONPATH=upstream:. python -m grf_tools.engine_ref compare runs/engine_ref/before.npz

All ten outfield players and the keeper left to the game's AI (OutfieldEnv ai_slots=1..10), engine
defaults (no difficulty or tactics options), 500 steps per case. Used before/after an engine rebuild:
with nothing new set, every position must be identical.
"""
import sys
import numpy as np

CASES = [("11_vs_11_stochastic", 1), ("11_vs_11_stochastic", 2),
         ("academy_3_vs_1_with_keeper", 1), ("11_vs_11_hard_stochastic", 3)]
STEPS = 500


def trace(scenario, seed):
    from outfield.env import OutfieldEnv
    env = OutfieldEnv(scenario, seed=seed, sampler=None, ai_slots=range(1, 11))
    obs = env.reset(seed=seed)
    out = []
    for _ in range(STEPS):
        a = {h: np.zeros(11, int) for h in obs["masks"]}
        a["power"] = np.zeros(11)
        obs, _, term, trunc, _ = env.step(a)
        r = env.raw_list[0]
        out.append(np.concatenate([np.asarray(r["ball"], np.float64).ravel(),
                                   np.asarray(r["left_team"], np.float64).ravel(),
                                   np.asarray(r["right_team"], np.float64).ravel(),
                                   np.asarray(r["score"], np.float64)]))
        if term or trunc:
            break
    env.close()
    return np.array(out)


def main():
    mode, path = sys.argv[1], sys.argv[2]
    got = {f"{s}_{k}": trace(s, k) for s, k in CASES}
    if mode == "record":
        np.savez(path, **got)
        print("recorded", {k: v.shape for k, v in got.items()})
        return
    ref = dict(np.load(path))
    ok = True
    for k, v in got.items():
        same = ref[k].shape == v.shape and np.array_equal(ref[k], v)
        diff = "" if same else f" max diff {np.abs(ref[k][:len(v)] - v[:len(ref[k])]).max():.3g}"
        print(f"{k}: {'IDENTICAL' if same else 'DIFFERENT'}{diff}")
        ok &= same
    print("ALL IDENTICAL" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
