"""One-match smoke of the low-block outlet variants on identical engine snapshots."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from grf_tools.matchstats import _is_shot
from manager.low_block_test import DEEP
from manager.oracle_env import XG_TABLE
from outfield.env import OutfieldEnv
from outfield.env.actions import STICKY, _hand_to_ai
from value.xg import MX, MY, Table


def restore(env, snapshot, habit):
    env.set_state(snapshot)
    env.set_team_tactics("left", DEEP)
    env.set_marking("left", 2, 9)
    env.set_counter("left", -1, 0.0)
    for slot in (8, 9, 10):
        env.set_position_offset("left", slot, defend=(15, 0))
        env.set_counter("left", slot, 4.0)
    for slot in range(1, 11):
        env.set_on_ball_style("right", slot, habit)


def play_regain(env, snapshot, shot_table, habit):
    restore(env, snapshot, habit)
    observations = env.observation()
    start = observations[0]
    assert start["ball_owned_team"] == 0 and start["ball_owned_player"] > 0
    assert start["game_mode"] == 0 and start["ball"][0] < 0
    carrier = int(start["ball_owned_player"])
    result = {
        "carrier": carrier, "first_teammate": None, "forward_reception": False,
        "lost_within_2s": False, "lost_within_10s": False, "final_third": False,
        "shots_for": 0, "shots_against": 0, "xg_for": 0.0, "xg_against": 0.0,
    }
    previous_team = 0
    last_position = np.array(start["ball"][:2])
    source_x = float(start["ball"][0])
    shot_open = False
    same_spell = True
    timeline = []
    for step in range(1, 101):
        actions = [_hand_to_ai({name for name, active in zip(STICKY, raw["sticky_actions"]) if active})
                   for raw in observations]
        observations, _, done, _ = env.step(actions)
        raw = observations[0]
        team = int(raw["ball_owned_team"])
        slot = int(raw["ball_owned_player"])
        ball = np.asarray(raw["ball"])
        timeline.append([team, slot, int(raw["game_mode"]), *map(float, ball)])
        if team >= 0:
            previous_team = team
            last_position = ball[:2]
            shot_open = False
        elif not shot_open and _is_shot(raw, previous_team):
            shot_open = True
            direction = 1 if previous_team == 0 else -1
            side = "for" if previous_team == 0 else "against"
            result[f"shots_{side}"] += 1
            result[f"xg_{side}"] += float(shot_table(direction * last_position[0] * MX,
                                                     direction * last_position[1] * MY))
        if same_spell and (team == 1 or raw["game_mode"] != 0):
            same_spell = False
            result["lost_within_2s"] = step <= 20
            result["lost_within_10s"] = True
        if same_spell and team == 0:
            result["final_third"] |= bool(ball[0] > 1 / 3)
            if result["first_teammate"] is None and slot != carrier:
                result["first_teammate"] = slot
                result["forward_reception"] = bool((ball[0] - source_x) * MX >= 5.0)
        if done:
            break
    return result, np.asarray(timeline)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=11124)
    parser.add_argument("--habit", default="quick_counter")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    with args.snapshots.open("rb") as f:
        snapshots = pickle.load(f)
    env = OutfieldEnv("11_vs_11_stochastic", seed=args.seed, sampler=None, ai_slots=range(1, 11),
                      config={"left_team_difficulty": 0.5, "right_team_difficulty": 0.95,
                              "left_team_tactics": DEEP})
    env.reset(seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    shots = Table.load(XG_TABLE)
    try:
        with (args.output / "regains.jsonl").open("w") as f:
            for completed, (frame, snapshot) in enumerate(snapshots.items(), start=1):
                result, trace = play_regain(env._env.unwrapped, snapshot, shots, args.habit)
                np.save(args.output / f"frame_{frame}.npy", trace)
                print(json.dumps({"frame": frame, **result}), file=f, flush=True)
                if not args.quiet:
                    print(f"{args.output.name}: {completed}/{len(snapshots)} regains", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
