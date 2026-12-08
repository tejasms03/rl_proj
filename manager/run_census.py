"""Attacking-run census (2026-12-08): how often does the game AI make a run in behind, and who?

    PYTHONPATH=<engine>:upstream:. python -m manager.run_census --seeds 4101 4102 ... --jobs 2

Descriptive only (no pass mark). Compact all match, keeper v3, AI 0.95 v 0.95 (opponent style from
the seed), our team (left). From the engine oracle each step:
  assigned   a player is the team's attacking runner (TeamAIController::ApplyAttackingRun, 4 s)
  effective  ... and his own fading possession > 0.95, the condition under which the off-the-ball
             strategy actually uses the run (default_off/mid.cpp: attackBias > 0.7)
Reported per match: steps we own the ball (open play), share of those steps with an assigned /
effective run, number of runs started, and which slots were chosen.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import multiprocessing

import numpy as np


def _run(seed):
    from gfootball.env.football_env_core import FootballEnvCore
    from manager.ai_env import NAMES, AIManagerEnv
    C = {n: i for i, n in enumerate(FootballEnvCore.ORACLE_COLUMNS)}

    class Env(AIManagerEnv):
        def _track(self, raw):
            super()._track(raw)
            o = self.env._env.unwrapped.get_oracle("left")
            run = o[:, C["attacking_run"]] > 0
            eff = run & (o[:, C["ctrl_fading_possession"]] > 0.95)
            ours = int(raw["ball_owned_team"]) == 0 and int(raw["game_mode"]) == 0
            r = self.rc
            r["steps"] += 1
            r["ours"] += ours
            r["assigned"] += bool(run.any())
            r["effective"] += bool(eff.any())
            r["assigned_ours"] += ours and bool(run.any())
            r["effective_ours"] += ours and bool(eff.any())
            who = int(np.argmax(run)) if run.any() else -1
            if who >= 0 and who != r["last"]:
                r["starts"] += 1
                r["who"][who] += 1
            r["last"] = who

    env = Env(seed=seed)
    env.reset(seed=seed)
    env.rc = collections.Counter()
    env.rc["who"] = collections.Counter()
    env.rc["last"] = -1
    k = NAMES.index("compact")
    while True:
        _, _, term, trunc, info = env.step({"tactic": np.array([k])})
        if term or trunc:
            break
    env.close()
    r = env.rc
    return {"seed": seed, "score": info["score"], "opponent": info["opponent"],
            "steps": r["steps"], "ours": r["ours"], "assigned": r["assigned"],
            "effective": r["effective"], "assigned_ours": r["assigned_ours"],
            "effective_ours": r["effective_ours"], "starts": r["starts"],
            "who": {int(k): v for k, v in r["who"].items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--out", default="runs/attack_run/census.jsonl")
    a = p.parse_args()
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rows = []
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, a.seeds):
            rows.append(r)
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(r, flush=True)
    se = lambda x: np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
    for key in ("ours", "starts"):
        x = np.array([r[key] for r in rows], float)
        print(f"{key} per match: {x.mean():.1f} ± {se(x):.1f}")
    for key in ("assigned_ours", "effective_ours"):
        x = np.array([r[key] / max(r["ours"], 1) for r in rows])
        print(f"share of our open-play possession with a run {key.split('_')[0]}: {x.mean():.3f} ± {se(x):.3f}")
    who = collections.Counter()
    for r in rows:
        who.update({int(k): v for k, v in r["who"].items()})
    print("runs started by slot:", dict(sorted(who.items())))


if __name__ == "__main__":
    main()
