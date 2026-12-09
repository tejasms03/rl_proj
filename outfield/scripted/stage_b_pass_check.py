"""Does pass_done pay for a pass our action interface can actually make? A scripted check, no training.

    python -m outfield.scripted.stage_b_pass_check [--seeds 20]

Scene academy_pass_and_shoot_with_keeper through OutfieldEnv (our heads, our adapter, no AI on
the ball). The script copies what the game's AI does there (traced 2026-12-07 with
get_last_commands): the passer walks at the loose ball and presses short pass, aimed at the
receiver, as soon as the ball is within reach (a first-time pass); the receiver waits.
Conditions:
    ai_first_time   power for the receiver's distance, (d - 3) / 32 (about 0.68 here); the
                    receiver shoots first time when the ball comes within reach
    ai_trap         same power; the receiver lets the ball reach him, then shoots
    init_trap       power 0.2 (run 6's starting short-pass power, about 9.4 m); receiver as ai_trap
Per condition: completed passes by pass_done and by the older pass / pass_first terms, goals,
and how the episodes ended.
"""

from __future__ import annotations

import argparse
import warnings
from collections import Counter

import numpy as np

warnings.filterwarnings("ignore")

SCENE = "academy_pass_and_shoot_with_keeper"
SEED0 = 910000
N = 11
SCALE = np.array([54.4, -83.6])   # pitch units -> metres, team frame (+y up)
GOAL = np.array([54.4, 0.0])
REACH_M = 1.8
CONDITIONS = ("ai_first_time", "ai_trap", "init_trap")


def _m(xy) -> np.ndarray:
    return np.asarray(xy[:2], np.float64) * SCALE


def episode(env, condition: str, seed: int) -> dict:
    from outfield.env.actions import direction_index
    env.reset(seed=seed)
    raw = env.raw_list[0]
    ball0 = _m(raw["ball"])
    passer = min((1, 2), key=lambda i: float(np.linalg.norm(_m(raw["left_team"][i]) - ball0)))
    receiver = 3 - passer
    totals, pressed, steps, info = Counter(), False, 0, {}
    while True:
        raw = env.raw_list[0]
        a = {"move": np.zeros(N, np.int64), "speed": np.zeros(N, np.int64), "ball": np.zeros(N, np.int64),
             "defend": np.zeros(N, np.int64), "power": np.zeros(N, np.float32)}
        ball = _m(raw["ball"])
        me, mate = _m(raw["left_team"][passer]), _m(raw["left_team"][receiver])
        owner = (int(raw["ball_owned_team"]), int(raw["ball_owned_player"]))
        if not pressed:
            to_mate = mate - me
            if np.linalg.norm(ball - me) <= REACH_M:
                a["ball"][passer] = 1                                      # short pass
                a["move"][passer] = direction_index(*to_mate)
                d = float(np.linalg.norm(to_mate))
                a["power"][passer] = 0.2 if condition == "init_trap" else float(np.clip((d - 3.0) / 32.0, 0, 1))
                pressed = True
            else:
                a["move"][passer] = direction_index(*(ball - me))
        r_ball = float(np.linalg.norm(ball - mate))
        shoot = owner == (0, receiver) or (condition == "ai_first_time" and owner[0] == -1 and pressed
                                            and r_ball <= REACH_M and raw["ball"][2] < 0.5)
        if shoot:
            a["ball"][receiver] = 4                                        # shot
            a["move"][receiver] = direction_index(*(GOAL - mate))
            a["power"][receiver] = 0.9
        _, rewards, term, trunc, info = env.step(a)
        steps += 1
        for k in ("pass_done", "pass_bonus", "pass", "pass_fail", "pass_first", "goal"):
            totals[k] += float(rewards[k][1])
        if term or trunc:
            break
    t = env.reward_terms
    return dict(condition=condition, seed=seed, outcome=info.get("outcome"), steps=steps,
                pass_done=totals["pass_done"], pass_old=totals["pass"], pass_first=totals["pass_first"],
                goal=totals["goal"] > 0, received_first_time=t.pd["first_time_received"],
                pd_failed=t.pd["failed"], pd_attempted=t.pd["attempted"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    from outfield.env.env import OutfieldEnv
    env = OutfieldEnv(SCENE, seed=SEED0, ai_on_ball=False, fetch_first_touch=0.0, sampler=None)
    print(f"{'condition':<14} {'pass struck':>11} {'pass_done':>9} {'of which 1st-time':>17} {'old pass':>8} "
          f"{'pass_first +1':>13} {'goals':>5}  endings")
    try:
        for cond in CONDITIONS:
            rows = [episode(env, cond, SEED0 + s) for s in range(args.seeds)]
            n = len(rows)
            print(f"{cond:<14} {sum(r['pd_attempted'] > 0 for r in rows):>8}/{n} "
                  f"{sum(r['pass_done'] > 0 for r in rows):>6}/{n} "
                  f"{sum(r['received_first_time'] > 0 for r in rows):>14}/{n} "
                  f"{sum(r['pass_old'] > 0 for r in rows):>5}/{n} "
                  f"{sum(r['pass_first'] > 0 for r in rows):>10}/{n} "
                  f"{sum(r['goal'] for r in rows):>2}/{n}  "
                  + ", ".join(f"{k} {v}" for k, v in Counter(r["outcome"] for r in rows).most_common()))
    finally:
        env.close()


if __name__ == "__main__":
    main()
