"""Can the game AI's move choice be learned from the physical state? (2026-12-06)

    PYTHONPATH=upstream:. nice -n 19 python -m grf_tools.move_learnability record --seeds $(seq 101 116) --jobs 6
    PYTHONPATH=upstream:. nice -n 19 python -m grf_tools.move_learnability train

Independent of O1's pipeline (his observation rows, model and DAgger loop): AI vs AI at 0.95 both,
all outfield players AI, shadow 2 (play unchanged). Rows and move labels as O1's (every open-play step, left
outfield players; label = executed command after the step: 0 if velocity < 1, else
direction_index). A plain MLP is trained on the raw physical state seen from the player:
  F1  current frame: all 22 players' positions (relative to the player) and velocities, the
      ball's position, height and velocity, who owns it, the player's own slot
  F4  F1 for the current and the 3 previous frames
  F4P F4 + the AI's own previous executed command for this player (NOT a usable input when our
      network plays; measures how much the AI's memory carries)
Labels: "executed" (get_last_commands, O1's) or "shadow" (the AI's first choice, shadow mode 2,
which leaves play unchanged). Train seeds 101-112, test seeds 113-116 (split by match). Reports top-1, within one sector, on all
rows, on choice rows (the AI made a new choice that step) and near their carrier (<= 15 m).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/move_learnability")
CFG = {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}
M = np.array([54.4, -83.6])          # raw -> metres, y up (team frame of the left team)
V_IDLE = 1.0
NEAR_M = 15.0
TRAIN = list(range(101, 113))
TEST = list(range(113, 117))


def record(seed: int) -> int:
    from outfield.env import OutfieldEnv
    env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_on_ball=False,
                      ai_slots=range(1, 11), config={**CFG, "shadow_commands": 2})
    obs = env.reset(seed=seed)
    u = env._env.unwrapped
    keys = ("lp", "rp", "ld", "rd", "ball", "bdir", "own_t", "own_p", "mode", "cmd", "shadow")
    rec = {k: [] for k in keys}
    r = env.raw_list[0]
    while True:
        # obs BEFORE the step
        rec["lp"].append(np.asarray(r["left_team"])[:, :2]); rec["rp"].append(np.asarray(r["right_team"])[:, :2])
        rec["ld"].append(np.asarray(r["left_team_direction"])[:, :2]); rec["rd"].append(np.asarray(r["right_team_direction"])[:, :2])
        rec["ball"].append(np.asarray(r["ball"])); rec["bdir"].append(np.asarray(r["ball_direction"]))
        rec["own_t"].append(int(r["ball_owned_team"])); rec["own_p"].append(int(r["ball_owned_player"]))
        rec["mode"].append(int(r["game_mode"]))
        a = {h: np.zeros(11, int) for h in obs["masks"]}
        a["power"] = np.zeros(11)
        obs, _, term, trunc, _ = env.step(a)
        rec["cmd"].append(u.get_last_commands("left"))      # commands that step returned
        rec["shadow"].append(u.get_shadow_commands("left"))  # the AI's first choice (same dice)
        r = env.raw_list[0]
        if term or trunc:
            break
    env.close()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"m{seed}.npz", **{k: np.asarray(v) for k, v in rec.items()})
    return seed


def labels(cmd):
    from outfield.env.actions import direction_index
    T = len(cmd)
    L = np.zeros((T, 11), int)
    for t in range(T):
        for i in range(11):
            c = cmd[t, i]
            L[t, i] = 0 if c[4] < V_IDLE else direction_index(float(c[2]), float(c[3]))
    return L


def frame_feats(d, t, i):
    lp, rp = d["lp"][t] * M, d["rp"][t] * M
    lv, rv = d["ld"][t] * M * 10, d["rd"][t] * M * 10
    me = lp[i]
    b = d["ball"][t]
    bp = np.array([b[0] * M[0], b[1] * M[1]])
    bv = d["bdir"][t]
    bvel = np.array([bv[0] * M[0] * 10, bv[1] * M[1] * 10, bv[2] * 10])
    own = np.zeros(3); own[d["own_t"][t] + 1] = 1
    owner = np.zeros(22)
    if d["own_t"][t] >= 0 and d["own_p"][t] >= 0:
        owner[d["own_p"][t] + 11 * d["own_t"][t]] = 1
    return np.concatenate([((lp - me) / 55).ravel(), ((rp - me) / 55).ravel(), (lv / 10).ravel(),
                           (rv / 10).ravel(), me / 55, (bp - me) / 55, [b[2] / 5], bvel / 30,
                           own, owner])


def build(seeds, variant, label="executed"):
    X, Y, C, N = [], [], [], []
    for s in seeds:
        d = dict(np.load(OUT / f"m{s}.npz"))
        L = labels(d["cmd"] if label == "executed" else d["shadow"])
        T = len(L)
        new = np.zeros((T, 11), bool)
        new[1:] = d["cmd"][1:, :, 5] > d["cmd"][:-1, :, 5]
        mode = d["mode"]
        for t in range(4, T):
            if mode[t] != 0 or mode[t - 1] != 0:
                continue
            near_c = None
            if d["own_t"][t] == 1 and d["own_p"][t] >= 0:
                near_c = d["rp"][t][d["own_p"][t]] * M
            for i in range(1, 11):
                f = [frame_feats(d, t, i)]
                if variant in ("F4", "F4P"):
                    f += [frame_feats(d, t - k, i) for k in (1, 2, 3)]
                slot = np.zeros(11); slot[i] = 1
                f.append(slot)
                if variant == "F4P":
                    pc = np.zeros(17); pc[L[t - 1, i]] = 1
                    f.append(pc)
                X.append(np.concatenate(f)); Y.append(L[t, i]); C.append(new[t, i])
                N.append(near_c is not None and np.linalg.norm(d["lp"][t][i] * M - near_c) <= NEAR_M)
    return (np.asarray(X, np.float32), np.asarray(Y), np.asarray(C), np.asarray(N))


def sector1(a, b):
    diff = np.abs(((a - 1) - (b - 1)) % 16)
    return (a == b) | ((a > 0) & (b > 0) & (np.minimum(diff, 16 - diff) <= 1))


def train(variant, label="executed", epochs=12, seed=0):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    Xtr, Ytr, _, _ = build(TRAIN, variant, label)
    Xte, Yte, Cte, Nte = build(TEST, variant, label)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 512), torch.nn.ReLU(),
                              torch.nn.Linear(512, 512), torch.nn.ReLU(), torch.nn.Linear(512, 17))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    xt, yt = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    xe = torch.from_numpy(Xte)
    best = None
    for ep in range(epochs):
        perm = torch.randperm(len(xt))
        net.train()
        for k in range(0, len(xt), 1024):
            idx = perm[k:k + 1024]
            loss = torch.nn.functional.cross_entropy(net(xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            P = net(xe).argmax(1).numpy()
            tl = float(torch.nn.functional.cross_entropy(net(xe), torch.from_numpy(Yte)))
        r = {"variant": variant, "label": label, "epoch": ep, "test_loss": tl, "train_rows": len(Ytr), "test_rows": len(Yte)}
        for name, m in (("all", np.ones(len(Yte), bool)), ("choice", Cte), ("near", Nte), ("near_choice", Nte & Cte)):
            r[name] = {"n": int(m.sum()), "top1": float((P == Yte)[m].mean()), "pm1": float(sector1(P, Yte)[m].mean())}
        print(json.dumps(r), flush=True)
        if best is None or tl < best["test_loss"]:
            best = r
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("record", "train"))
    p.add_argument("--seeds", type=int, nargs="+", default=TRAIN + TEST)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--runs", nargs="+", default=["F1:executed", "F4:executed", "F4P:executed", "F1:shadow", "F4:shadow"])
    a = p.parse_args()
    if a.phase == "record":
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
            for s in pool.map(record, a.seeds):
                print(f"seed {s} recorded", flush=True)
        return
    res = [train(*r.split(":")) for r in a.runs]
    with open(OUT / "results.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    for r in res:
        print("BEST", json.dumps(r))


if __name__ == "__main__":
    main()
