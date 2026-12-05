"""Record matches for the situation-value function (reward redesign, 2026-12-02).

    PYTHONPATH=. python -m value.record --matches 600 --jobs 8 --out runs/value_data

Value(situation) = P(we score next) - P(they score next). This records what is needed to fit it:
per step, a compact description of the situation (from the raw observation, so it doesn't depend
on the wrapper's layout) plus the events the labels are made from (score, shots, game mode).

Variety, so the value isn't fitted to one style: our side is either the game's AI (all ten
outfield players) or the rule-based team on a random preset; the opponent level is drawn from
easy / normal / hard. Match k uses seed SEED0 + k (fresh seeds, never used in other runs).

Per match: <out>/m<k>.npz with
  x      float16[T, F]  features (FEATURES below), left team = "us", attacking +x
  score  int8[T, 2]     score after the step
  shot   int8[T, 2]     a loose ball travelling as a shot toward their goal (0) / ours (1)
  mode   int8[T]        game mode (0 = open play)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

SCENARIOS = ("11_vs_11_easy_stochastic", "11_vs_11_stochastic", "11_vs_11_hard_stochastic")
TEAMS = ("ai", "high_press", "low_block", "possession", "counter", "wing_play", "false_nine")
SEED0 = 5000
# ball xyz + direction xyz, owner one-hot (nobody / us / them), 11 + 11 players x (x, y, dx, dy),
# game mode one-hot (7), steps left fraction, score difference
FEATURES = 3 + 3 + 3 + 22 * 4 + 7 + 1 + 1


def features(raw) -> np.ndarray:
    ball = np.asarray(raw["ball"], np.float32)
    bdir = np.asarray(raw["ball_direction"], np.float32) * 10.0  # per 0.1 s -> per s, raw units
    owner = np.zeros(3, np.float32)
    owner[int(raw["ball_owned_team"]) + 1] = 1.0
    players = []
    for side in ("left", "right"):
        pos = np.asarray(raw[f"{side}_team"], np.float32)[:, :2]
        vel = np.asarray(raw[f"{side}_team_direction"], np.float32)[:, :2] * 10.0
        block = np.zeros((11, 4), np.float32)
        block[:len(pos)] = np.concatenate([pos, vel], axis=1)
        players.append(block.ravel())
    mode = np.zeros(7, np.float32)
    mode[int(raw["game_mode"])] = 1.0
    s = raw["score"]
    return np.concatenate([ball, bdir, owner, *players, mode,
                           [raw["steps_left"] / 3000.0, np.clip((s[0] - s[1]) / 3.0, -1, 1)]])


def play(k: int, out: str) -> dict:
    from grf_tools.matchstats import _is_shot
    from manager.scripted_team import FixedPlan, ScriptedTeam
    from outfield.env.env import OutfieldEnv

    rng = np.random.default_rng(SEED0 + k)
    scenario = SCENARIOS[int(rng.integers(len(SCENARIOS)))]
    team = TEAMS[0] if rng.random() < 0.5 else TEAMS[1 + int(rng.integers(6))]
    seed = SEED0 + k
    config = {"ball_magnet": True}
    if team == "ai":
        env = OutfieldEnv(scenario, seed=seed, sampler=None, ai_slots=range(1, 11), config=config)
        policy = None
    else:
        env = OutfieldEnv(scenario, seed=seed, sampler=FixedPlan(team), config=config)
        policy = ScriptedTeam()
    obs, info = env.reset(seed=seed), None
    t0 = time.time()
    xs, scores, shots, modes = [], [], [], []
    owner, shot_open = None, False
    while True:
        if policy is None:
            a = {h: np.zeros(11, int) for h in obs["masks"]}
            a["power"] = np.zeros(11)
        else:
            a = policy.act(env, obs, info)
        obs, _, term, trunc, info = env.step(a)
        raw = env.raw_list[0]
        shot = [0, 0]
        t = int(raw["ball_owned_team"])
        if t == -1:
            if owner is not None and not shot_open and _is_shot(raw, owner):
                shot[owner] = 1
                shot_open = True
        else:
            shot_open, owner = False, t
        xs.append(features(raw))
        scores.append(raw["score"])
        shots.append(shot)
        modes.append(int(raw["game_mode"]))
        if term or trunc:
            break
    env.close()
    np.savez_compressed(Path(out) / f"m{k:05d}.npz", x=np.asarray(xs, np.float16),
                        score=np.asarray(scores, np.int8), shot=np.asarray(shots, np.int8),
                        mode=np.asarray(modes, np.int8))
    s = scores[-1]
    return {"k": k, "seed": seed, "scenario": scenario, "team": team, "steps": len(xs),
            "goals_for": int(s[0]), "goals_against": int(s[1]),
            "shots": [int(np.sum(np.asarray(shots)[:, i])) for i in (0, 1)],
            "secs": round(time.time() - t0, 1)}


def _run(job):
    return play(*job)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matches", type=int, default=600)
    p.add_argument("--start", type=int, default=0, help="first match index (to extend a run)")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", default="runs/value_data")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(k, str(out)) for k in range(args.start, args.start + args.matches)
            if not (out / f"m{k:05d}.npz").exists()]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(args.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            print(json.dumps(r), flush=True)
            with open(out / "matches.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
