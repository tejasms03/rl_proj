"""Oracle-value test: which of the game AI's internal values make its move predictable? (2026-12-06)

    PYTHONPATH=upstream:. nice -n 19 python -m grf_tools.oracle_test record --jobs 6
    PYTHONPATH=upstream:. nice -n 19 python -m grf_tools.oracle_test check
    PYTHONPATH=upstream:. nice -n 19 python -m grf_tools.oracle_test train

Pass marks frozen first in runs/oracle_test/PREREGISTERED.md. The AI's open-play move is a fixed
function of engine state (runs/dice_ceiling). `env.get_oracle(side)` (engine patch 2026-12-06,
read only, play unchanged) reports per player what the AI reads when it chooses: its formation
spot (static and moving), whom it marks, its time to the ball, whether it is the player sent to
the ball / the presser / the runner, the team's smoothed possession, the offside line, and the
ball's average position over the last 3 and 3.5 s.

record  AI vs AI at 0.95 both, seeds 201-230: obs, executed commands, shadow, oracle per step
check   no model: how often the AI's move points straight at each target
train   the same MLP on BASE, BASE + each oracle group, and ALL; test seeds 225-230
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/oracle_test")
CFG = {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95, "shadow_commands": 2}
M = np.array([54.4, -83.6])      # raw -> metres, y up (= engine metres for the left team)
V_IDLE = 1.0
NEAR_M = 15.0
TRAIN = list(range(201, 223))
VAL = [223, 224]
TEST = list(range(225, 231))
OC = {n: k for k, n in enumerate((
    'form_static_x', 'form_static_y', 'form_dyn_x', 'form_dyn_y', 'dyn_role', 'marking',
    'marked_x', 'marked_y', 'time_to_ball_ms', 'designated', 'team_designated', 'team_pressure',
    'attacking_run', 'team_fading_possession', 'ctrl_fading_possession', 'offside_trap_x',
    'ball_avg3000_x', 'ball_avg3000_y', 'ball_avg3500_x', 'ball_avg3500_y', 'pos_x', 'pos_y'))}
GROUPS = ("form", "mark", "ball_role", "poss", "ball_hist")


# ----- recording --------------------------------------------------------------------------------

def record(seed: int) -> int:
    from outfield.env import OutfieldEnv
    env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_on_ball=False,
                      ai_slots=range(1, 11), config=CFG)
    obs = env.reset(seed=seed)
    u = env._env.unwrapped
    keys = ("lp", "rp", "ld", "rd", "ball", "bdir", "own_t", "own_p", "mode", "oracle", "cmd", "shadow")
    rec = {k: [] for k in keys}
    r = env.raw_list[0]
    while True:
        rec["lp"].append(np.asarray(r["left_team"])[:, :2]); rec["rp"].append(np.asarray(r["right_team"])[:, :2])
        rec["ld"].append(np.asarray(r["left_team_direction"])[:, :2]); rec["rd"].append(np.asarray(r["right_team_direction"])[:, :2])
        rec["ball"].append(np.asarray(r["ball"])); rec["bdir"].append(np.asarray(r["ball_direction"]))
        rec["own_t"].append(int(r["ball_owned_team"])); rec["own_p"].append(int(r["ball_owned_player"]))
        rec["mode"].append(int(r["game_mode"]))
        rec["oracle"].append(u.get_oracle("left"))          # same moment as the obs
        a = {h: np.zeros(11, int) for h in obs["masks"]}
        a["power"] = np.zeros(11)
        obs, _, term, trunc, _ = env.step(a)
        rec["cmd"].append(u.get_last_commands("left"))
        rec["shadow"].append(u.get_shadow_commands("left"))
        r = env.raw_list[0]
        if term or trunc:
            break
    env.close()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"m{seed}.npz", **{k: np.asarray(v) for k, v in rec.items()})
    return seed


# ----- features (vectorised per match) ----------------------------------------------------------

def dir_index(dx, dy, speed=None):
    """Vectorised outfield.env.actions.direction_index; 0 where speed < V_IDLE (if given) or dx=dy=0."""
    k = 1 + (np.round(np.arctan2(dy, dx) / (2 * np.pi / 16)).astype(int) % 16)
    zero = (dx == 0) & (dy == 0)
    if speed is not None:
        zero |= speed < V_IDLE
    return np.where(zero, 0, k)


def move_labels(cmd):
    return dir_index(cmd[..., 2], cmd[..., 3], cmd[..., 4])


def one_hot(idx, n):
    out = np.zeros(idx.shape + (n,), np.float32)
    np.put_along_axis(out, idx[..., None], 1.0, axis=-1)
    return out


def match_rows(d, label):
    """X blocks per group, y, flags for open-play rows of left outfield players."""
    T = len(d["mode"])
    lp, rp = d["lp"] * M, d["rp"] * M                    # [T, 11, 2] metres
    lv, rv = d["ld"] * M * 10, d["rd"] * M * 10           # m/s
    bp = d["ball"][:, :2] * M
    bz = d["ball"][:, 2:3]
    bv = np.concatenate([d["bdir"][:, :2] * M * 10, d["bdir"][:, 2:3] * 10], 1)
    own = one_hot(d["own_t"] + 1, 3)
    owner = np.zeros((T, 22), np.float32)
    has = (d["own_t"] >= 0) & (d["own_p"] >= 0)
    owner[np.nonzero(has)[0], (d["own_p"] + 11 * d["own_t"])[has]] = 1
    L = move_labels(d["cmd"] if label == "executed" else d["shadow"])
    new = np.zeros((T, 11), bool)
    new[1:] = d["cmd"][1:, :, 5] > d["cmd"][:-1, :, 5]
    ok = (d["mode"] == 0)
    ok[1:] &= d["mode"][:-1] == 0
    ok[:1] = False
    O = d["oracle"]
    blocks = {g: [] for g in ("base",) + GROUPS}
    Y, C, N, S = [], [], [], []
    ts = np.nonzero(ok)[0]
    car = np.where((d["own_t"] == 1) & (d["own_p"] >= 0), d["own_p"], 0)
    carrier = rp[np.arange(T), car]                       # [T, 2]
    their_ball = (d["own_t"] == 1) & (d["own_p"] >= 0)
    for i in range(1, 11):
        me = lp[:, i]
        v = lv[:, i]
        keep = dir_index(v[:, 0], v[:, 1], np.hypot(v[:, 0], v[:, 1]))
        base = np.concatenate([
            ((lp - me[:, None]) / 55).reshape(T, -1), ((rp - me[:, None]) / 55).reshape(T, -1),
            (lv / 10).reshape(T, -1), (rv / 10).reshape(T, -1), me / 55, (bp - me) / 55, bz / 5,
            bv / 30, own, owner, one_hot(keep, 17), one_hot(np.full(T, i), 11)], 1)
        o = O[:, i]
        rel = lambda x, y: (np.stack([o[:, OC[x]], o[:, OC[y]]], 1) - me) / 55
        blocks["base"].append(base[ts])
        blocks["form"].append(np.concatenate([rel('form_static_x', 'form_static_y'), rel('form_dyn_x', 'form_dyn_y'),
                                              one_hot(o[:, OC['dyn_role']].astype(int).clip(0, 9), 10)], 1)[ts])
        blocks["mark"].append(np.concatenate([o[:, [OC['marking']]], rel('marked_x', 'marked_y') * o[:, [OC['marking']]]], 1)[ts])
        blocks["ball_role"].append(np.concatenate([np.log1p(o[:, [OC['time_to_ball_ms']]]) / 10,
                                                   o[:, [OC['designated'], OC['team_designated'], OC['team_pressure'], OC['attacking_run']]]], 1)[ts])
        blocks["poss"].append(o[:, [OC['team_fading_possession'], OC['ctrl_fading_possession']]][ts])
        blocks["ball_hist"].append(np.concatenate([rel('ball_avg3000_x', 'ball_avg3000_y'), rel('ball_avg3500_x', 'ball_avg3500_y'),
                                                   (o[:, [OC['offside_trap_x']]] - me[:, :1]) / 55], 1)[ts])
        Y.append(L[ts, i]); C.append(new[ts, i])
        N.append(their_ball[ts] & (np.linalg.norm(me[ts] - carrier[ts], axis=1) <= NEAR_M))
        S.append(np.full(len(ts), 0))
    return ({g: np.concatenate(b).astype(np.float32) for g, b in blocks.items()},
            np.concatenate(Y), np.concatenate(C), np.concatenate(N))


def load(seeds, label="executed"):
    parts = []
    for s in seeds:
        B, Y, C, N = match_rows(dict(np.load(OUT / f"m{s}.npz")), label)
        parts.append((B, Y, C, N, np.full(len(Y), s)))
    B = {g: np.concatenate([p[0][g] for p in parts]) for g in parts[0][0]}
    return B, *(np.concatenate([p[k] for p in parts]) for k in range(1, 5))


# ----- no-model check ---------------------------------------------------------------------------

def check():
    res = {}
    for s in TRAIN:
        d = dict(np.load(OUT / f"m{s}.npz"))
        L = move_labels(d["cmd"])
        T = len(L)
        new = np.zeros((T, 11), bool)
        new[1:] = d["cmd"][1:, :, 5] > d["cmd"][:-1, :, 5]
        ok = d["mode"] == 0
        O = d["oracle"]
        me = d["lp"] * M
        for name, (x, y) in {"form_static": ("form_static_x", "form_static_y"), "form_dyn": ("form_dyn_x", "form_dyn_y"),
                             "marked": ("marked_x", "marked_y"), "ball_avg3000": ("ball_avg3000_x", "ball_avg3000_y"),
                             "ball_now": (None, None)}.items():
            if x is None:
                tgt = (d["ball"][:, None, :2] * M).repeat(11, 1)
            else:
                tgt = np.stack([O[..., OC[x]], O[..., OC[y]]], -1)
            dv = tgt - me
            k = dir_index(dv[..., 0], dv[..., 1])
            sel = ok[:, None] & new & (np.arange(11) >= 1)[None]
            if name == "marked":
                sel &= O[..., OC['marking']] > 0
            res.setdefault(name, []).append(((k == L) & (L > 0))[sel].sum() / max(1, ((L > 0) & sel).sum()))
    return {k: float(np.mean(v)) for k, v in res.items()}


# ----- training ---------------------------------------------------------------------------------

def sector1(a, b):
    diff = np.abs(((a - 1) - (b - 1)) % 16)
    return (a == b) | ((a > 0) & (b > 0) & (np.minimum(diff, 16 - diff) <= 1))


def fit(name, groups, data, epochs=15, seed=0):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    (Btr, Ytr, _, _, _), (Bva, Yva, _, _, _), (Bte, Yte, Cte, Nte, Ste) = data
    X = lambda B: np.concatenate([B[g] for g in ("base",) + groups], 1)
    Xtr, Xva, Xte = X(Btr), X(Bva), X(Bte)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva, Xte = [(x - mu) / sd for x in (Xtr, Xva, Xte)]
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, 17))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    xt, yt = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    best, best_state = None, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        for k in range(0, len(xt), 1024):
            idx = perm[k:k + 1024]
            loss = torch.nn.functional.cross_entropy(net(xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(torch.nn.functional.cross_entropy(net(torch.from_numpy(Xva)), torch.from_numpy(Yva)))
        if best is None or vl < best:
            best, best_ep = vl, ep
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        P = net(torch.from_numpy(Xte)).argmax(1).numpy()
    r = {"name": name, "groups": list(groups), "val_loss": best, "epoch": best_ep, "test_rows": len(Yte)}
    for sub, m in (("all", np.ones(len(Yte), bool)), ("choice", Cte), ("near", Nte), ("near_choice", Nte & Cte)):
        per = [float((P == Yte)[m & (Ste == s)].mean()) for s in TEST if (m & (Ste == s)).any()]
        r[sub] = {"n": int(m.sum()), "top1": float((P == Yte)[m].mean()), "pm1": float(sector1(P, Yte)[m].mean()),
                  "per_match": per}
    keep = Bte["base"][:, -28:-11].argmax(1)
    r["keep_moving_near"] = float((keep == Yte)[Nte].mean())
    print(json.dumps(r), flush=True)
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("record", "check", "train"))
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--label", default="executed", choices=("executed", "shadow"))
    a = p.parse_args()
    if a.phase == "record":
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
            for s in pool.map(record, TRAIN + VAL + TEST):
                print(f"seed {s} recorded", flush=True)
        return
    if a.phase == "check":
        r = check()
        (OUT / "check.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
        return
    data = (load(TRAIN, a.label), load(VAL, a.label), load(TEST, a.label))
    runs = [("BASE", ())] + [(g, (g,)) for g in GROUPS] + [("ALL", GROUPS)]
    res = [fit(n, g, data) for n, g in runs]
    with open(OUT / f"results_{a.label}.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
