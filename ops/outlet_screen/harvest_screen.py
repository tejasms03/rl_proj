"""Collect engine snapshots from one original low-block match."""
import argparse
import pickle
from pathlib import Path

import numpy as np

from manager import style_gap_screen
from outfield.env import OutfieldEnv


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("habit")
    arg.add_argument("seed", type=int)
    arg.add_argument("output", type=Path)
    opts = arg.parse_args()
    snapshots = {}
    original_step = OutfieldEnv.step
    previous_team = -1
    frame = -1

    def harvest_step(env, *args, **kwargs):
        nonlocal previous_team, frame
        result = original_step(env, *args, **kwargs)
        raw = env.raw_list[0]
        frame += 1
        if raw["game_mode"] != 0:
            previous_team = -1
            return result
        owner = int(raw["ball_owned_team"])
        if owner == 0 and previous_team == 1 and raw["ball_owned_player"] > 0 and raw["ball"][0] < 0:
            if raw["steps_left"] >= 100:
                snapshots[frame] = env._env.unwrapped.get_state({})
        if owner >= 0:
            previous_team = owner
        return result

    OutfieldEnv.step = harvest_step
    style_gap_screen.ROOT = opts.output
    style_gap_screen._run((opts.seed, "lowblock", opts.habit, "weaker"))
    trace_name = f"npz/m_lowblock-{opts.habit}_{opts.seed}.npz"
    reference = Path("runs/style_gap_screen/weaker") / trace_name
    if reference.exists():
        with np.load(reference) as before, np.load(opts.output / "weaker" / trace_name) as after:
            mismatch = [k for k in before.files if not np.array_equal(before[k], after[k])]
        if mismatch:
            raise ValueError(f"Source match differs from archived trace: {mismatch}")
    if not snapshots:
        raise ValueError("No eligible outfield regains in source match")
    temporary = opts.output / "regains.pending"
    with temporary.open("wb") as f:
        pickle.dump(snapshots, f)
    temporary.replace(opts.output / "regains.pkl")
    print(f"{opts.habit} seed {opts.seed}: {len(snapshots)} regains")


if __name__ == "__main__":
    main()
