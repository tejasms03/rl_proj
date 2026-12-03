"""H1 go/no-go: does switching tactic change how the scripted team plays?

    PYTHONPATH=. python -m manager.tactic_check --seeds 1 2 3 4 5 6 7 8 --jobs 8

Each of the six presets is fixed for a whole 11v11 match (`FixedPlan`), played by the
rule-based team (`ScriptedTeam`) against the game's AI, on the same seeds. "ai" is the
reference: all ten outfield players left to the game's AI, no instructions.

Pass marks (set before the first run, 2026-12-02):
  1. high_press wins the ball back >= 10 m further from our goal than low_block;
  2. high_press defends higher (team centre while they have the ball) than low_block;
  3. wing_play is wider than possession when we have the ball;
  each difference larger than twice its standard error over matches.
If they fail, the manager has nothing to choose between: fix the team before building it.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

TEAMS = ("ai", "high_press", "low_block", "possession", "counter", "wing_play", "false_nine")
_TO_M = np.array([54.4, -83.6])
BACK = (1, 2, 3)  # GRF roles CB, LB, RB
WINDOW = 100  # steps (10 s): the manager's decision interval, for the per-window log


def play(team: str, seed: int, scenario: str, magnet: bool) -> dict:
    from grf_tools.matchstats import _is_shot
    from manager.scripted_team import FixedPlan, ScriptedTeam
    from outfield.env import OutfieldEnv

    config = {"ball_magnet": True} if magnet else {}
    if team == "ai":
        env = OutfieldEnv(scenario, seed=seed, sampler=None, ai_slots=range(1, 11), config=config)
        policy = None
    else:
        env = OutfieldEnv(scenario, seed=seed, sampler=FixedPlan(team), config=config)
        policy = ScriptedTeam()
    obs, info = env.reset(seed=seed), None
    t0 = time.time()
    owned = [0, 0]
    last_team = None
    regain_x, block_x, line_x, width, duty = [], [], [], [], []
    shots = [0, 0]
    shot_open = False
    owner = None
    roles = None
    steps = 0
    windows = []  # per 10 s: [score diff at its start, goals for, goals against]
    win_start = [0, 0]
    while True:
        if policy is None:
            a = {h: np.zeros(11, int) for h in obs["masks"]}
            a["power"] = np.zeros(11)
        else:
            a = policy.act(env, obs, info)
        obs, _, term, trunc, info = env.step(a)
        steps += 1
        raw = env.raw_list[0]
        if roles is None:
            roles = np.asarray(raw["left_team_roles"])
        pos = np.asarray(raw["left_team"])[1:, :2] * _TO_M  # outfield, metres, y up
        team_now = int(raw["ball_owned_team"])
        if team_now == -1:
            if owner is not None and not shot_open and _is_shot(raw, owner):
                shots[owner] += 1
                shot_open = True
        else:
            shot_open = False
            owner = team_now
            owned[team_now] += 1
            if last_team == 1 and team_now == 0:
                regain_x.append(float(raw["ball"][0] * 54.4 + 54.4))
            last_team = team_now
        mem = env.possession.team
        if mem == 1:
            block_x.append(float(pos[:, 0].mean() + 54.4))
            back = [i - 1 for i in range(1, 11) if roles[i] in BACK]
            if back:
                line_x.append(float(pos[back, 0].mean() + 54.4))
        elif mem == 0:
            width.append(float(pos[:, 1].max() - pos[:, 1].min()))
        ok = info["duty_ok"][1:]
        if not np.isnan(ok).all():
            duty.append(float(np.nanmean(ok)))
        if steps % WINDOW == 0 or term or trunc:
            now = [int(x) for x in raw["score"]]
            windows.append([win_start[0] - win_start[1], now[0] - win_start[0], now[1] - win_start[1]])
            win_start = now
        if term or trunc:
            break
    env.close()
    score = [int(s) for s in raw["score"]]
    mean = lambda v: float(np.mean(v)) if v else float("nan")
    return {"team": team, "seed": seed, "goals_for": score[0], "goals_against": score[1],
            "shots_for": shots[0], "shots_against": shots[1],
            "possession": owned[0] / max(sum(owned), 1),
            "regain_m": mean(regain_x), "regains": len(regain_x),
            "block_m": mean(block_x), "line_m": mean(line_x), "width_m": mean(width),
            "duty_met": mean(duty), "steps": steps, "secs": round(time.time() - t0, 1), "windows": windows}


def _run(args):
    return play(*args)


def summarize(rows: list[dict]) -> str:
    keys = ("goals_for", "goals_against", "shots_for", "shots_against", "possession",
            "regains", "regain_m", "block_m", "line_m", "width_m", "duty_met")
    out = ["| team | n | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    stats = {}
    for team in TEAMS:
        rs = [r for r in rows if r["team"] == team]
        if not rs:
            continue
        cells = []
        for k in keys:
            v = np.array([r[k] for r in rs], float)
            v = v[~np.isnan(v)]
            m = float(v.mean()) if len(v) else float("nan")
            se = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
            stats[(team, k)] = (m, se, v)
            cells.append(f"{m:.2f} ± {se:.2f}" if k in ("possession", "duty_met") else f"{m:.1f} ± {se:.1f}")
        out.append(f"| {team} | {len(rs)} | " + " | ".join(cells) + " |")

    def diff(a, b, k):
        ma, sa, _ = stats.get((a, k), (np.nan, np.nan, None))
        mb, sb, _ = stats.get((b, k), (np.nan, np.nan, None))
        d, se = ma - mb, float(np.hypot(sa, sb))
        return d, se

    out.append("")
    checks = [("high_press", "low_block", "regain_m", 10.0, "wins the ball >= 10 m higher"),
              ("high_press", "low_block", "block_m", 0.0, "defends higher"),
              ("wing_play", "possession", "width_m", 0.0, "is wider in possession")]
    for a, b, k, margin, what in checks:
        d, se = diff(a, b, k)
        ok = d >= margin and d > 2 * se
        out.append(f"- {a} vs {b}, {k}: {d:+.1f} m (± {se:.1f}); pass mark: {what} and > 2 SE → "
                   f"**{'PASS' if ok else 'FAIL'}**")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teams", nargs="+", default=list(TEAMS))
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 9)))
    p.add_argument("--scenario", default="11_vs_11_stochastic")
    p.add_argument("--no-magnet", action="store_true")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", default="runs/tactic_check")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(t, s, args.scenario, not args.no_magnet) for s in args.seeds for t in args.teams]
    rows = []
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(args.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            rows.append(r)
            print(json.dumps(r), flush=True)
            with open(out / "matches.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
    table = summarize(rows)
    (out / "summary.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
