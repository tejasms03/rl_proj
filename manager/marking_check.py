"""Marking check (2026-12-07): does a forced man-marking order change what the player does?
Pass mark: runs/marking/PREREGISTERED.md.

    PYTHONPATH=upstream/third_party:upstream:. python -m manager.marking_check --jobs 2      # behaviour check
    PYTHONPATH=<engine dir>:upstream:. python -m manager.marking_check --inert-trace out.npz  # inert control

Behaviour check: compact all match, keeper v3, AI outfield 0.95 vs AI 0.95 (opponent style from the
seed), seeds 4001-4032, each played twice: no order vs our centre-back (left slot 4) ordered to
mark their striker (right slot 2, the only CF) for the whole match (`set_marking`). Measured while
they have the ball in open play: the marker's mean distance to the striker, and the share of those
steps within 3 m. Paired by seed, mean ± SE over matches.

Inert control: with every player AI (no agent), 1500 steps of seeds 1 and 2, all positions saved;
run once with the unpatched engine and once with the patched one, then `--compare a.npz b.npz`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/marking")
SEEDS = list(range(4001, 4033))
MARKER, TARGET = 4, 2        # left CB (scenario slot 4) -> right CF (slot 2)
NEAR_M = 3.0


def inert_trace(path: str, steps: int = 1500):
    import gfootball.env as football_env
    out = {}
    for seed in (1, 2):
        env = football_env.create_environment(
            "11_vs_11_stochastic", representation="raw", number_of_left_players_agent_controls=0,
            number_of_right_players_agent_controls=0, other_config_options={"game_engine_random_seed": seed,
                                  "left_team_difficulty": 0.95, "right_team_difficulty": 0.95})
        env.reset()
        rows = []
        for _ in range(steps):
            _, _, done, _ = env.step([])
            o = env.unwrapped._env._observation
            rows.append(np.concatenate([np.ravel(o["left_team"]), np.ravel(o["right_team"]),
                                        np.ravel(o["ball"]), np.ravel(o["score"])]))
            if done:
                break
        env.close()
        out[f"seed{seed}"] = np.array(rows, np.float64)
    np.savez(path, **out)
    print(path, {k: v.shape for k, v in out.items()})


def compare(a: str, b: str):
    A, B = np.load(a), np.load(b)
    ok = True
    for k in A.files:
        x, y = A[k], B[k]
        same = x.shape == y.shape and np.array_equal(x, y)
        first = None if same else int(np.argmax(np.any(x[:len(y)] != y[:len(x)], axis=1)))
        print(f"{k}: {len(x)} vs {len(y)} steps, identical={same}" + ("" if same else f", first diff at step {first}"))
        ok &= same
    print("INERT: identical" if ok else "INERT: DIFFERENT")
    return ok


def _run(job):
    seed, forced = job
    from manager.ai_env import NAMES, AIManagerEnv
    from value.xg import MX, MY

    class Env(AIManagerEnv):
        def _track(self, raw):
            super()._track(raw)
            if int(raw["game_mode"]) == 0 and int(raw["ball_owned_team"]) == 1:
                d = (np.asarray(raw["left_team"][MARKER]) - np.asarray(raw["right_team"][TARGET])) * (MX, MY)
                self.dist.append(float(np.hypot(*d)))

    env = Env(seed=seed)
    env.reset(seed=seed)
    env.dist = []
    u = env.env._env.unwrapped
    if forced:
        u.set_marking("left", MARKER, TARGET)
    k = NAMES.index("compact")
    while True:
        _, _, term, trunc, info = env.step({"tactic": np.array([k])})
        if term or trunc:
            break
    env.close()
    d = np.array(env.dist)
    return {"seed": seed, "forced": forced, "score": info["score"],
            "gd": info["score"][0] - info["score"][1], "opponent": info["opponent"],
            "steps_they_have_ball": len(d), "mean_dist_m": float(d.mean()) if len(d) else None,
            "share_within_3m": float((d < NEAR_M).mean()) if len(d) else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--inert-trace")
    p.add_argument("--compare", nargs=2)
    a = p.parse_args()
    if a.inert_trace:
        return inert_trace(a.inert_trace)
    if a.compare:
        return compare(*a.compare)
    OUT.mkdir(parents=True, exist_ok=True)
    done = {}
    log = OUT / "matches.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            done[(r["seed"], r["forced"])] = r
    jobs = [(s, f) for s in SEEDS for f in (False, True) if (s, f) not in done]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            done[(r["seed"], r["forced"])] = r
            with open(log, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(r, flush=True)
    by = done
    se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
    L = ["# Marking check: result", "",
         f"Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Paired over {len(SEEDS)} seeds, "
         "mean ± SE over matches. Left CB (slot 4) ordered onto right CF (slot 2) all match, vs no order.", "",
         "| | no order | CB on striker | forced - none |", "|---|---|---|---|"]
    res = {}
    for name, key in (("CB-striker distance while they have the ball (m)", "mean_dist_m"),
                      ("share of those steps within 3 m", "share_within_3m"),
                      ("goal difference / match", "gd"),
                      ("goals against / match", None)):
        f = (lambda r: r["score"][1]) if key is None else (lambda r, k=key: r[k])
        x0 = np.array([f(by[(s, False)]) for s in SEEDS], float)
        x1 = np.array([f(by[(s, True)]) for s in SEEDS], float)
        d = x1 - x0
        res[key or "ga"] = d
        L.append(f"| {name} | {x0.mean():.3f} ± {se(x0):.3f} | {x1.mean():.3f} ± {se(x1):.3f} | "
                 f"{d.mean():+.3f} ± {se(d):.3f} |")
    d = res["mean_dist_m"]
    ok = -d.mean() > 2 * se(d)
    L += ["", f"Distance, forced - none: {d.mean():+.2f} ± {se(d):.2f} m -> "
          f"**{'PASS 🟢' if ok else 'FAIL 🔴'}** (pass: lower by > 2 SE)",
          f"Goal difference, forced - none: {res['gd'].mean():+.3f} ± {se(res['gd']):.3f} (no pass mark)"]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
