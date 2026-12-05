"""Where does the scripted team lose goals to the game's AI team? (diagnostic, 2026-12-02)

    PYTHONPATH=. python -m manager.loss_diag --teams ai high_press counter --seeds $(seq 1 16)

Per match, from raw observations (metres from our goal, x):
  ball losses: how (tackled on the ball / pass that never reached ours / out of play) and where
  our passes: attempted, completed; open team-mates near the carrier while we have it
  their attacks: spells that reach our third, shots against, and for every goal against how
  the spell started (where we lost it, seconds to the goal, how many of ours were goal-side)
  pressure: distance from their carrier to our nearest player once he is in our half
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

M = np.array([54.4, 83.6])
OPEN_M = 3.0      # a team-mate is "open" with no opponent this close
NEAR_M = 30.0     # ... and he is within this of our carrier


def play(team: str, seed: int) -> dict:
    from grf_tools.matchstats import _is_shot
    from manager.scripted_team import FixedPlan, ScriptedTeam
    from outfield.env import OutfieldEnv

    cfg = {"ball_magnet": True}
    if team == "ai":
        env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_slots=range(1, 11), config=cfg)
        pol = None
    else:
        env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=FixedPlan(team), config=cfg)
        pol = ScriptedTeam()
    obs, info = env.reset(seed=seed), None
    owner = None              # (team, player) last owner
    loose_from = None         # step the ball went loose from a player of ours
    losses = {"tackled": 0, "pass_lost": 0, "out": 0}
    loss_x = []
    passes = completed = 0
    open_mates = []
    spell_start = None        # (step, x where they got it, ours goal-side then)
    their_spells_third = 0
    in_third = False
    goals_against = []
    shots = [0, 0]
    shot_open = False
    press_d = []
    score = [0, 0]
    mode_prev = 0
    step = 0
    while True:
        a = pol.act(env, obs, info) if pol else {**{h: np.zeros(11, int) for h in obs["masks"]}, "power": np.zeros(11)}
        obs, _, term, trunc, info = env.step(a)
        step += 1
        raw = env.raw_list[0]
        bx = float(raw["ball"][0] * 54.4 + 54.4)
        us = np.asarray(raw["left_team"])[:, :2] * M
        them = np.asarray(raw["right_team"])[:, :2] * M
        t, p = int(raw["ball_owned_team"]), int(raw["ball_owned_player"])
        mode = int(raw["game_mode"])
        # out of play while we last had it: a restart for them
        if mode != 0 and mode_prev == 0 and owner and owner[0] == 0 and mode in (2, 3, 4, 5):
            # 2 goal kick, 3 free kick, 4 corner, 5 throw-in (GRF e_GameMode)
            losses["out"] += 1
            loss_x.append(bx)
        mode_prev = mode
        if t == -1:
            if owner and owner[0] == 0 and loose_from is None:
                loose_from = step
            if owner is not None and not shot_open and _is_shot(raw, owner[0]):
                shots[owner[0]] += 1
                shot_open = True
        else:
            shot_open = False
            if owner and owner[0] == 0 and loose_from is not None and (t, p) != owner:
                passes += 1  # the ball left one of ours and reached someone else (own dribble touches excluded)
                if t == 0:
                    completed += 1
            if owner and owner[0] == 0 and t == 1:
                kind = "pass_lost" if loose_from is not None and step - loose_from >= 3 else "tackled"
                losses[kind] += 1
                loss_x.append(bx)
                goal_side = int(np.sum(us[1:, 0] < them[p, 0]))
                spell_start = (step, bx, goal_side)
            elif t == 1 and (owner is None or owner[0] != 1) and spell_start is None:
                spell_start = (step, bx, int(np.sum(us[1:, 0] < them[p, 0])))
            if t == 0:
                spell_start = None
                in_third = False
            loose_from = None if t != -1 else loose_from
            owner = (t, p)
            if t == 0:
                c = us[p]
                near = [j for j in range(1, 11) if j != p and np.linalg.norm(us[j] - c) <= NEAR_M]
                n_open = sum(1 for j in near if np.min(np.linalg.norm(them - us[j], axis=1)) > OPEN_M)
                open_mates.append(n_open)
            if t == 1:
                if them[p, 0] < 0:  # in our half
                    press_d.append(float(np.min(np.linalg.norm(us[1:] - them[p], axis=1))))
                if bx < 36.3 and not in_third:
                    their_spells_third += 1
                    in_third = True
        new = [int(s) for s in raw["score"]]
        if new[1] > score[1] and spell_start is not None:
            goals_against.append({"lost_at_m": round(spell_start[1], 1),
                                  "secs_to_goal": round((step - spell_start[0]) * 0.1, 1),
                                  "ours_goal_side": spell_start[2]})
        elif new[1] > score[1]:
            goals_against.append({"lost_at_m": None, "secs_to_goal": None, "ours_goal_side": None})
        score = new
        if term or trunc:
            break
    env.close()
    mean = lambda v: float(np.mean(v)) if v else float("nan")
    return {"team": team, "seed": seed, "score": score, "shots": shots, "losses": losses,
            "loss_x": mean(loss_x), "loss_own_half": int(sum(1 for x in loss_x if x < 52.5)),
            "passes": passes, "completed": completed, "open_mates": mean(open_mates),
            "their_attacks_into_third": their_spells_third, "press_d_own_half": mean(press_d),
            "goals_against": goals_against}


def _run(a):
    return play(*a)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teams", nargs="+", default=["ai", "high_press", "counter"])
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 17)))
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", default="runs/loss_diag")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")
    rows = []
    with concurrent.futures.ProcessPoolExecutor(args.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, [(t, s) for s in args.seeds for t in args.teams]):
            rows.append(r)
            with open(out / "matches.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
    lines = ["| team | n | goals | shots | losses tackled / pass lost / out | loss x (m) | losses own half | "
             "pass completion | open mates near carrier | their attacks into our third | "
             "nearest of ours to their carrier, own half (m) |", "|---" * 11 + "|"]
    for team in args.teams:
        rs = [r for r in rows if r["team"] == team]
        m = lambda f: float(np.nanmean([f(r) for r in rs]))
        lines.append(
            f"| {team} | {len(rs)} | {m(lambda r: r['score'][0]):.1f}-{m(lambda r: r['score'][1]):.1f} | "
            f"{m(lambda r: r['shots'][0]):.1f}-{m(lambda r: r['shots'][1]):.1f} | "
            f"{m(lambda r: r['losses']['tackled']):.1f} / {m(lambda r: r['losses']['pass_lost']):.1f} / "
            f"{m(lambda r: r['losses']['out']):.1f} | {m(lambda r: r['loss_x']):.1f} | "
            f"{m(lambda r: r['loss_own_half']):.1f} | "
            f"{100 * sum(r['completed'] for r in rs) / max(sum(r['passes'] for r in rs), 1):.0f}% "
            f"({m(lambda r: r['passes']):.0f}/match) | {m(lambda r: r['open_mates']):.2f} | "
            f"{m(lambda r: r['their_attacks_into_third']):.1f} | {m(lambda r: r['press_d_own_half']):.1f} |")
    lines.append("")
    for team in args.teams:
        g = [x for r in rows if r["team"] == team for x in r["goals_against"]]
        lines.append(f"**{team}: {len(g)} goals against.** " + "; ".join(
            f"lost at {x['lost_at_m']} m, {x['secs_to_goal']} s, {x['ours_goal_side']} goal-side" for x in g))
    text = "\n".join(lines)
    (out / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
