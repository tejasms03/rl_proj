"""How predictable is the game AI's move choice at all? (2026-12-06)

    PYTHONPATH=upstream:. nice -n 19 python -m grf_tools.dice_ceiling --seeds 1 2 3 4 5 6 --jobs 6

Each match (AI vs AI, 0.95 both, all outfield players AI) is played twice from the same seed:
  shadow 2: at every choice, a copy of the player's AI is asked with the SAME random numbers
            (control: must agree with the real AI 100%).
  shadow 3: the copy is asked with DIFFERENT random numbers (engine patch 2026-12-06).
Play is identical in both runs (checked: positions equal). So mode 3 gives, at every choice, two
answers from the same AI in exactly the same state, controller memory included, differing only
in its dice. How often they agree is the best top-1 any predictor can reach, however much it
knows.

Move labels as in O1's mappo/imitate_labels.py: 0 if velocity < 1.0, else direction_index of the
command's (dir_x, dir_y) (left team, no flip). Rows as O1's: every open-play step, left outfield
players, label = the executed command after the step. Reproduced baselines (O1, near their
carrier: keep moving 0.49, previous command 0.77) are checked before the new number is read.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/dice_ceiling")
CFG = {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}
MX, MY = 54.4, 83.6
V_IDLE = 1.0
NEAR_M = 15.0


def move_label(cmd):
    """cmd [..., >=5] (function_type, use_movement, dir_x, dir_y, velocity) -> move class."""
    from outfield.env.actions import direction_index
    out = np.zeros(cmd.shape[:-1], int)
    for idx in np.ndindex(*cmd.shape[:-1]):
        c = cmd[idx]
        out[idx] = 0 if c[4] < V_IDLE else direction_index(float(c[2]), float(c[3]))
    return out


def play(seed: int, mode: int, steps: int):
    from outfield.env import OutfieldEnv
    env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_on_ball=False,
                      ai_slots=range(1, 11), config={**CFG, "shadow_commands": mode})
    obs = env.reset(seed=seed)
    u = env._env.unwrapped
    rec = {k: [] for k in ("pos", "dir", "last", "shadow", "mode", "owner_team", "owner")}
    for _ in range(steps):
        a = {h: np.zeros(11, int) for h in obs["masks"]}
        a["power"] = np.zeros(11)
        obs, _, term, trunc, _ = env.step(a)
        r = env.raw_list[0]
        rec["pos"].append(np.stack([np.asarray(r["left_team"])[:, :2], np.asarray(r["right_team"])[:, :2]]))
        rec["dir"].append(np.asarray(r["left_team_direction"])[:, :2])
        rec["last"].append(u.get_last_commands("left"))
        rec["shadow"].append(u.get_shadow_commands("left"))
        rec["mode"].append(int(r["game_mode"]))
        rec["owner_team"].append(int(r["ball_owned_team"]))
        rec["owner"].append(int(r["ball_owned_player"]))
        if term or trunc:
            break
    env.close()
    return {k: np.asarray(v) for k, v in rec.items()}


def _job(args):
    seed, steps = args
    OUT.mkdir(parents=True, exist_ok=True)
    m2, m3 = play(seed, 2, steps), play(seed, 3, steps)
    np.savez_compressed(OUT / f"s{seed}.npz", **{f"m2_{k}": v for k, v in m2.items()},
                        **{f"m3_{k}": v for k, v in m3.items()})
    return seed


def analyse(seed: int) -> dict:
    d = np.load(OUT / f"s{seed}.npz")
    T = min(len(d["m2_pos"]), len(d["m3_pos"]))
    same_play = bool(np.array_equal(d["m2_pos"][:T], d["m3_pos"][:T]))
    last, s2, s3 = d["m2_last"][:T], d["m2_shadow"][:T], d["m3_shadow"][:T]
    # control: engine's own whole-queue check, shadow (same dice) vs real
    ctrl = (float(s2[-1, :, 8].sum()), float(s2[-1, :, 7].sum()))
    dice_queue = (float(s3[-1, :, 8].sum()), float(s3[-1, :, 7].sum()))
    L = move_label(last)                       # [T, 11] executed move label after step t
    M2, M3 = move_label(s2), move_label(s3)    # copy's first command, same / different dice
    new = np.zeros((T, 11), bool)
    new[1:] = s2[1:, :, 5] > s2[:-1, :, 5]     # a choice was made during step t
    new3 = np.zeros((T, 11), bool)
    new3[1:] = s3[1:, :, 5] > s3[:-1, :, 5]
    choice_sync = float((new == new3).mean())
    # rows: open play before and after, outfield slots 1-10, t >= 1
    rows = np.zeros((T, 11), bool)
    op = (d["m2_mode"][:T] == 0)
    rows[1:, 1:] = (op[1:] & op[:-1])[:, None]
    # near their carrier: before the step, our player within 15 m of the opponent on the ball
    pos = d["m2_pos"][:T] * np.array([MX, MY])
    near = np.zeros((T, 11), bool)
    for t in range(1, T):
        if d["m2_owner_team"][t - 1] == 1 and d["m2_owner"][t - 1] >= 0:
            c = pos[t - 1, 1, d["m2_owner"][t - 1]]
            near[t] = np.linalg.norm(pos[t - 1, 0] - c, axis=1) <= NEAR_M
    # predictors for row t (obs before the step = index t-1)
    from outfield.env.actions import direction_index
    vel = d["m2_dir"][:T] * np.array([MX, -MY]) * 10.0       # m/s, team frame y-up
    keep = np.zeros((T, 11), int)
    for t in range(1, T):
        for i in range(11):
            v = vel[t - 1, i]
            keep[t, i] = 0 if np.hypot(*v) < V_IDLE else direction_index(float(v[0]), float(v[1]))
    prev = np.zeros((T, 11), int)
    prev[1:] = L[:-1]
    # dice: for each row, the agreement of the choice currently in force (most recent choice)
    agree_choice = (M2 == M3)
    in_force = np.full((T, 11), -1)
    cur = np.full(11, -1)
    for t in range(T):
        cur = np.where(new[t], t, cur)
        in_force[t] = cur
    dice_row = np.zeros((T, 11), bool)
    valid = in_force >= 0
    ti, pi = np.nonzero(valid)
    dice_row[ti, pi] = agree_choice[in_force[ti, pi], pi]

    def sector1(a, b):
        diff = np.abs(((a - 1) - (b - 1)) % 16)
        return (a == b) | ((a > 0) & (b > 0) & (np.minimum(diff, 16 - diff) <= 1))

    out = {"seed": seed, "steps": T, "same_play": same_play, "control_queue_agree": ctrl,
           "dice_queue_agree": dice_queue, "choice_timing_same": choice_sync}
    for name, R in (("all", rows), ("near", rows & near)):
        R = R & valid
        C = new & R
        out[name] = {
            "rows": int(R.sum()), "choice_rows": int(C.sum()),
            "keep_moving": float((keep == L)[R].mean()),
            "previous_command": float((prev == L)[R].mean()),
            "previous_command_on_choice_rows": float((prev == L)[C].mean()),
            "label_changed_share": float((prev != L)[R].mean()),
            "dice_ceiling_rows": float(dice_row[R].mean()),
            "dice_ceiling_choices": float(agree_choice[C].mean()),
            "dice_ceiling_choices_pm1": float(sector1(M2, M3)[C].mean()),
            "copy_vs_executed_choices": float((M2 == L)[C].mean()),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--analyse-only", action="store_true")
    a = p.parse_args()
    if not a.analyse_only:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
            for s in pool.map(_job, [(s, a.steps) for s in a.seeds]):
                print(f"seed {s} played", flush=True)
    res = [analyse(s) for s in a.seeds]
    with open(OUT / "results.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    for r in res:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
