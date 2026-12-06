"""Probe our six tactics with the hardest game AI (2026-12-03).

    PYTHONPATH=upstream:. nice -n 19 python -m manager.probe_hard --seeds $(seq 1 32) --jobs 6 \\
        --out runs/probe_hard

Our rule-based team (`ScriptedTeam(dials=True)`, one preset for the whole match) against the
game's AI at its hardest (`11_vs_11_hard_stochastic`: right team difficulty 0.95). Our side's AI
parts (keeper, ball carrier) are set to 0.6 (`left_team_difficulty`), as in TwoTeamEnv, so the
result is our team's play and not the hard AI's skill lent to our carrier (GRF's default for the
left team is 1.0).

Every step is saved (runs/probe_hard/m_<tactic>_<seed>.npz) so the pros/cons cards and the gap
list (manager.probe_report) can be computed afterwards without replaying:
  ball [T,3], owned_team / owned_player [T] (engine's), mem_team [T] (possession memory),
  left / right [T,11,2] (raw, left = us), left_dir / right_dir [T,11,2], roles_left / roles_right
  [11], game_mode [T], score [T,2], shots [k,4] = (step, side, x, y) with x, y = the ball where the
  shooting side last had it (raw, our frame).
One summary line per match goes to matches.jsonl.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

TACTICS = ("high_press", "low_block", "possession", "counter", "wing_play", "false_nine")


def play(tactic: str, seed: int, scenario: str, out: str, our_ai: float) -> dict:
    from grf_tools.matchstats import _is_shot
    from manager.scripted_team import FixedPlan, ScriptedTeam
    from outfield.env import OutfieldEnv
    from value.xg import MX, MY, Table

    xg = Table.load(Path(__file__).resolve().parent.parent / "value" / "xg_table.json")
    env = OutfieldEnv(scenario, seed=seed, sampler=FixedPlan(tactic),
                      config={"ball_magnet": True, "left_team_difficulty": our_ai})
    team = ScriptedTeam(dials=True)
    obs, info = env.reset(seed=seed), None
    t0 = time.time()
    rec = {k: [] for k in ("ball", "owned_team", "owned_player", "mem_team", "left", "right",
                           "left_dir", "right_dir", "game_mode", "score")}
    shots, owner, shot_open, last_ball = [], None, False, [None, None]
    roles = None
    while True:
        obs, _, term, trunc, info = env.step(team.act(env, obs, info))
        raw = env.raw_list[0]
        if roles is None:
            roles = (np.asarray(raw["left_team_roles"]), np.asarray(raw["right_team_roles"]))
        t = int(raw["ball_owned_team"])
        if t == -1:
            if owner is not None and not shot_open and _is_shot(raw, owner) and last_ball[owner] is not None:
                shots.append([len(rec["ball"]), owner, *last_ball[owner]])
                shot_open = True
        else:
            shot_open, owner = False, t
            last_ball[t] = (float(raw["ball"][0]), float(raw["ball"][1]))
        rec["ball"].append(np.asarray(raw["ball"], np.float32))
        rec["owned_team"].append(t)
        rec["owned_player"].append(int(raw["ball_owned_player"]))
        rec["mem_team"].append(int(env.possession.team) if env.possession.team is not None else -1)
        rec["left"].append(np.asarray(raw["left_team"], np.float32)[:, :2])
        rec["right"].append(np.asarray(raw["right_team"], np.float32)[:, :2])
        rec["left_dir"].append(np.asarray(raw["left_team_direction"], np.float32)[:, :2])
        rec["right_dir"].append(np.asarray(raw["right_team_direction"], np.float32)[:, :2])
        rec["game_mode"].append(int(raw["game_mode"]))
        rec["score"].append([int(x) for x in raw["score"]])
        if term or trunc:
            break
    env.close()
    arr = {k: np.asarray(v) for k, v in rec.items()}
    arr["shots"] = np.asarray(shots, np.float32).reshape(-1, 4)
    arr["roles_left"], arr["roles_right"] = roles
    np.savez_compressed(Path(out) / f"m_{tactic}_{seed}.npz", **arr)
    s = arr["score"][-1]
    sh = arr["shots"]
    xgs = [sum(xg((1 if side == 0 else -1) * x * MX, (1 if side == 0 else -1) * y * MY)
               for _, sd, x, y in sh if sd == side) for side in (0, 1)]
    owned = arr["owned_team"]
    return {"tactic": tactic, "seed": seed, "goals_for": int(s[0]), "goals_against": int(s[1]),
            "shots_for": int((sh[:, 1] == 0).sum()), "shots_against": int((sh[:, 1] == 1).sum()),
            "xg_for": round(xgs[0], 3), "xg_against": round(xgs[1], 3),
            "possession": float((owned == 0).sum() / max(1, (owned >= 0).sum())),
            "steps": len(owned), "secs": round(time.time() - t0, 1)}


def _run(job):
    return play(*job)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tactics", nargs="+", default=list(TACTICS))
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 33)))
    p.add_argument("--scenario", default="11_vs_11_hard_stochastic")
    p.add_argument("--our-ai", type=float, default=0.6, help="our keeper / carrier AI strength")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", default="runs/probe_hard")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    if (out / "matches.jsonl").exists():
        done = {(r["tactic"], r["seed"]) for r in map(json.loads, open(out / "matches.jsonl"))}
    jobs = [(t, s, a.scenario, str(out), a.our_ai) for s in a.seeds for t in a.tactics
            if (t, s) not in done]
    print(f"{len(jobs)} matches to play ({len(done)} already done)", flush=True)
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            print(json.dumps(r), flush=True)
            with open(out / "matches.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
