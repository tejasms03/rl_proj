"""Checks for the shadow-AI engine patch (DAgger labels), 2026-12-05.

    PYTHONPATH=upstream:. python -m grf_tools.shadow_check --seeds 1 2 --steps 500

The patch asks a throwaway copy of each player's AI controller what it would choose, at the
moments the player makes a choice, and records the copy's first command
(`env.get_shadow_commands(side)`, config `shadow_commands`: 0 off, 1 agent players, 2 all).

  A  shadow off by default: no config key -> get_shadow_commands stays all zero.
  B  no side effects, AI players: all-AI match with shadow 0 and with shadow 2 -> every
     position identical, and the copy's whole command list equals the real AI's at every check
     (agree == checks), both teams.
  C  no side effects, agent players: random legal actions for slots 1-10 with shadow 0 and 1
     -> identical positions; agent slots get shadow answers (n_choices grows, external = 1).
  D  how well "the copy's first command" matches what the AI then executed (AI players, mode 2):
     function type agreement and direction cosine at each new choice. Not pass/fail: it says
     how close a DAgger label is to the executed command the first labels use.
The engine-identity check against the pre-patch reference is grf_tools/engine_ref.py compare.
"""
from __future__ import annotations

import argparse

import numpy as np

CFG = {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}


def run(seed: int, steps: int, shadow: int | None, agents: bool):
    """One match prefix. Returns positions [T, 2, 11, 2], shadow [T, 2, 11, 9], last [T, 2, 11, 7]."""
    from outfield.env import OutfieldEnv
    cfg = dict(CFG)
    if shadow is not None:
        cfg["shadow_commands"] = shadow
    env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_on_ball=False,
                      ai_slots=() if agents else range(1, 11), config=cfg)
    obs = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    u = env._env.unwrapped
    pos, sh, last = [], [], []
    for _ in range(steps):
        a = {}
        for h, m in obs["masks"].items():
            a[h] = np.array([rng.choice(np.flatnonzero(row)) for row in m]) if agents else np.zeros(11, int)
        a["power"] = rng.uniform(0, 1, 11) if agents else np.zeros(11)
        obs, *_ = env.step(a)
        r = env.raw_list[0]
        pos.append(np.stack([np.asarray(r["left_team"])[:, :2], np.asarray(r["right_team"])[:, :2]]))
        sh.append(np.stack([u.get_shadow_commands("left"), u.get_shadow_commands("right")]))
        last.append(np.stack([u.get_last_commands("left"), u.get_last_commands("right")]))
    env.close()
    return np.array(pos), np.array(sh), np.array(last)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    p.add_argument("--steps", type=int, default=500)
    a = p.parse_args()
    ok = True
    for seed in a.seeds:
        # A: default off
        pos0, sh0, last0 = run(seed, a.steps, None, agents=False)
        a_ok = not sh0.any()
        # B: AI players, shadow 2
        pos2, sh2, last2 = run(seed, a.steps, 2, agents=False)
        same_b = np.array_equal(pos0, pos2)
        checks, agree = sh2[-1, :, :, 7].sum(), sh2[-1, :, :, 8].sum()
        b_ok = same_b and checks > 0 and agree == checks
        # C: agent players, shadow 0 vs 1
        posc0, _, _ = run(seed, a.steps, 0, agents=True)
        posc1, shc1, _ = run(seed, a.steps, 1, agents=True)
        same_c = np.array_equal(posc0, posc1)
        agent_answers = shc1[-1, 0, 1:, 5]
        ext = shc1[-1, 0, 1:, 6]
        c_ok = same_c and (agent_answers > 0).all() and (ext == 1).all() and not shc1[-1, 1, :, 5].any()
        # D: first command of the copy vs the executed command, AI players (mode 2 run)
        new = np.zeros(last2.shape[:3], bool)
        new[1:] = last2[1:, ..., 5] > last2[:-1, ..., 5]
        ft_s, ft_e = sh2[..., 0][new], last2[..., 0][new]
        ds, de = sh2[..., 2:4][new], last2[..., 2:4][new]
        mv = (np.linalg.norm(ds, axis=1) > 1e-6) & (np.linalg.norm(de, axis=1) > 1e-6)
        cos = (ds[mv] * de[mv]).sum(1) / (np.linalg.norm(ds[mv], axis=1) * np.linalg.norm(de[mv], axis=1))
        kick = np.isin(ft_e, (4, 5, 6, 8))
        print(f"seed {seed}:")
        print(f"  A default off, shadow all zero:            {'🟢' if a_ok else '🔴'}")
        print(f"  B AI players, positions identical:         {'🟢' if same_b else '🔴'}; "
              f"copy == real AI at {int(agree)}/{int(checks)} checks {'🟢' if b_ok else '🔴'}")
        print(f"  C agent players, positions identical:      {'🟢' if same_c else '🔴'}; "
              f"AI answers per agent slot {agent_answers.min():.0f}-{agent_answers.max():.0f}, "
              f"external all 1: {(ext == 1).all()}, right team untouched: {not shc1[-1, 1, :, 5].any()} "
              f"{'🟢' if c_ok else '🔴'}")
        print(f"  D first command vs executed (n={new.sum()}): type same {np.mean(ft_s == ft_e):.0%}; "
              f"on executed kicks (n={kick.sum()}) {np.mean(ft_s[kick] == ft_e[kick]) if kick.any() else float('nan'):.0%}; "
              f"direction cos median {np.median(cos):.2f}, share > 0.9 {np.mean(cos > 0.9):.0%}")
        ok &= a_ok and b_ok and c_ok
    print(f"\nPatch checks A-C: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
