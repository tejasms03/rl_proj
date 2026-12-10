"""Human-bot checks (2026-12-09): does the bot play like Tejas, and how do Barca's tactics fare against it.

    # 1. his numbers (from logs/match_*.npz) and the bot's, one yardstick
    PYTHONPATH=ops/local/engine_jockey7:upstream:. nice -n 19 python -m manager.human_bot_screen \\
        --mode fit --seeds $(seq 19101 19110) --jobs 6
    # 2. validation on fresh seeds (marks in docs/human_bot/PREREGISTERED.md)
    ... --mode validate --seeds $(seq 19001 19020)
    # 3. every Barca tactic vs the bot and vs the default opponent
    ... --mode tactics --seeds $(seq 19201 19240)

One measure function for both: his recordings (50 steps / s) are measured at 10 steps / s by keeping
every 5th frame; button-hold shares are taken at the native rate first (presses are one-frame events).
"""
import argparse
import concurrent.futures
import glob
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

MX, MY = 54.4, 81.0
FPS = 10
OUT = Path("runs/human_bot")
TACTICS = ("default", "gegen", "lowblock", "lowblock_cp", "gegen2", "lb_trap", "gegen2_keep", "gegen2_chase", "gegen2_last")
HELD = ("sprint", "team_pressure", "sliding", "pressure", "dribble")   # dribble = L2 = jockey when defending


def _names():
    from gfootball.env import football_action_set as FA
    return [str(a) for a in FA.get_action_set({"action_set": "full"})]


def measure(d, k=1):
    """d: arrays ball [T,3], left/right [T,11,2], owned_team, owned_player, game_mode, score [T,2],
    optional action (full-set index of the controlled player's action) and active. k: keep every kth
    frame for the movement measures (5 for 50-steps-per-second recordings)."""
    from manager.habit_check import habit_measures
    from manager.probe_report import frame
    m = {}
    T0 = len(d["owned_team"])
    if "action" in d and d["action"] is not None:   # button holds at the native rate, while Barca has the ball
        names = _names()
        on = {h: False for h in HELD}
        held = {h: 0 for h in HELD}
        presses = {"sliding": 0, "switch": 0, "team_pressure": 0, "pressure": 0}
        tot = 0
        prev = ""
        for t in range(T0):
            a = int(d["action"][t])
            n = names[a] if 0 <= a < len(names) else ""
            new_press = n != prev
            prev = n
            if n in on:
                if not on[n] and n in presses:
                    presses[n] += 1
                on[n] = True
            if n == "switch" and new_press:
                presses["switch"] += 1
            if n.startswith("release_") and n[8:] in on:
                on[n[8:]] = False
            if d["owned_team"][t] == 1:
                tot += 1
                for h in HELD:
                    held[h] += on[h]
        for h in ("sprint", "team_pressure", "pressure", "dribble"):
            m[f"held_{h}"] = held[h] / max(1, tot)
        scale_full = 3000.0 * k / T0
        m["slides_per_match"] = presses["sliding"] * scale_full
        m["switches_per_match"] = presses["switch"] * scale_full
        m["rushes_per_match"] = presses["pressure"] * scale_full
    s = {key: np.asarray(d[key])[::k] for key in ("ball", "left", "right", "owned_team", "owned_player", "game_mode", "score")}
    if "active" in d and d["active"] is not None:
        s["active"] = np.asarray(d["active"])[::k]
    ot = s["owned_team"]
    T = len(ot)
    scale = 3000.0 / T
    mem = ot.copy()
    for t in range(1, T):
        if mem[t] < 0:
            mem[t] = mem[t - 1]
    s["mem_team"] = mem
    hm = habit_measures(s, side=0)
    ball = frame(s["ball"][:, :2], 0)
    own = [(t, ot[t], s["owned_player"][t]) for t in range(T) if ot[t] >= 0]
    plen, fwd = [], []
    for (t1, a1, p1), (t2, a2, p2) in zip(own, own[1:]):
        if a1 == a2 == 0 and p1 != p2 and t2 - t1 < 40:
            dv = ball[t2] - ball[t1]
            plen.append(float(np.linalg.norm(dv)))
            fwd.append(dv[0] > 2.0)
    m["possession"] = float((ot == 0).sum() / max(1, (ot >= 0).sum()))
    m["pass_len_m"] = float(np.mean(plen)) if plen else np.nan
    m["pass_forward_share"] = float(np.mean(fwd)) if fwd else np.nan
    m["through_share"] = hm["through_passes"] / max(1, len(plen))
    m["crosses"] = hm["crosses"] * scale
    m["carry_per_spell_m"] = hm["carry_per_spell_m"]
    m["passes_per_spell"] = hm["passes_per_spell"]
    # shots: a kick toward goal from within 35 m by a player of that team (10 steps / s sampling)
    b = s["ball"]
    sp = np.r_[0, np.hypot(np.diff(b[:, 0]) * MX, np.diff(b[:, 1]) * MY) * FPS]
    from manager.oracle_env import XG_TABLE
    from value.xg import MX as XMX, MY as XMY, Table
    xgt = Table.load(XG_TABLE)
    for team, T_, gx, key in ((0, s["left"], 1.0, "us"), (1, s["right"], -1.0, "them")):
        dists, xg = [], 0.0
        t = 1
        while t < T - 1:
            dist = float(np.hypot((gx - b[t][0]) * MX, b[t][1] * MY))
            vx = (b[t + 1][0] - b[t][0]) * MX * FPS
            near = np.hypot((T_[t - 1][:, 0] - b[t - 1][0]) * MX, (T_[t - 1][:, 1] - b[t - 1][1]) * MY).min()
            if dist < 35 and sp[t] > 12 and sp[t - 1] < 8 and vx * gx > 8 and near < 2.0:
                dists.append(dist)
                xg += float(xgt(gx * b[t][0] * XMX, gx * b[t][1] * XMY))   # project xG table (value/xg.py), shooter attacks +x
                t += 12
            else:
                t += 1
        m[f"shots_{key}"] = len(dists) * scale
        m[f"xg_{key}"] = xg * scale   # added 2026-12-09: xG of the detected shots
        if key == "us":
            m["long_shot_share"] = float(np.mean(np.array(dists) > 20)) if dists else np.nan
    if "active" in s:   # our controlled player's distance to their carrier, while they have it
        dd = []
        for t in range(T):
            if ot[t] == 1 and s["owned_player"][t] >= 0 and s["active"][t] >= 0:
                p = s["left"][t][s["active"][t]]
                c = s["right"][t][s["owned_player"][t]]
                dd.append(np.hypot((p[0] - c[0]) * MX, (p[1] - c[1]) * MY))
        m["dist_to_carrier_m"] = float(np.median(dd)) if dd else np.nan
    m["goals_for"] = float(s["score"][-1][0]) * scale
    m["goals_against"] = float(s["score"][-1][1]) * scale
    return m


def his_games(min_steps=2500 * 5):
    """His full games (11 v 11, as Madrid, 2026-12-09). Recordings at 50 steps / s."""
    files = sorted(glob.glob("logs/match_*.npz")) + sorted(glob.glob("../rl_aicut/logs/match_*.npz"))
    rows = []
    for f in files:
        raw = np.load(f, allow_pickle=True)
        if len(raw["ball"]) < min_steps or "action" not in raw:
            continue
        d = {key: raw[key] for key in raw.files}
        m = measure(d, k=5)
        m["file"] = f
        rows.append(m)
    return rows


def run_match(job):
    """One headless demo-setup match; left = the human bot (or default AI), right = Barca tactic."""
    seed, tactic, opp, knobs = job
    import warnings
    warnings.filterwarnings("ignore")
    from gfootball.env import config as gconfig, football_env
    import manager.human_bot as hb
    from manager.style_registry import apply_style
    for kk, vv in (knobs or {}).items():
        setattr(hb, kk, vv)
    cfg = hb.demo_config(seed)
    if opp == "default":
        cfg["players"] = []
    env = football_env.FootballEnv(gconfig.Config(cfg))
    obs = env.reset()
    core = env.unwrapped

    def barca():
        if tactic != "default":
            apply_style(core, tactic, side="right")
        for s_ in range(11):
            core.set_jockey("right", s_, True)
        core.set_open_goal_shot("right", True)
    barca()
    bot = hb.HumanBot(seed) if opp == "bot" else None
    idx = {n: i for i, n in enumerate(_names())}
    keys = ("ball", "left", "right", "owned_team", "owned_player", "game_mode", "score", "action", "active")
    rec = {k_: [] for k_ in keys}
    done = False
    while not done:
        o = obs[0] if opp == "bot" else core.observation()
        a = bot.act(o) if bot else None
        if bot:
            obs, _, done, _ = env.step([a])
        else:
            _, _, done, _ = env.step([])
        o2 = obs[0] if bot else core.observation()
        rec["ball"].append(o2["ball"]); rec["left"].append(o2["left_team"]); rec["right"].append(o2["right_team"])
        rec["owned_team"].append(o2["ball_owned_team"]); rec["owned_player"].append(o2["ball_owned_player"])
        rec["game_mode"].append(o2["game_mode"]); rec["score"].append(o2["score"])
        rec["action"].append(idx[str(a[0])] if bot else -1)
        rec["active"].append(int(o2["active"]) if bot else -1)
    d = {k_: np.asarray(v) for k_, v in rec.items()}
    if not bot:
        d.pop("action"); d.pop("active")
    m = measure(d, k=1)
    m.update(seed=seed, tactic=tactic, opp=opp)
    return m


def ms(v):
    v = np.asarray([x for x in v if x == x], float)
    return (v.mean(), v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("his", "fit", "validate", "tactics"), required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--tactics", nargs="*", default=list(TACTICS))
    ap.add_argument("--opps", nargs="*", default=["bot", "default"])
    ap.add_argument("--out", default=None, help="output file name (default <mode>.jsonl)")
    ap.add_argument("--knobs", default="{}", help="JSON overrides of manager.human_bot knobs (fit only)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "his":
        rows = his_games()
        json.dump(rows, open(OUT / "his.json", "w"))
        print("his games:", len(rows))
        return
    knobs = json.loads(args.knobs)
    if args.mode in ("fit", "validate"):
        jobs = [(s, "gegen2_last", opp, knobs) for s in args.seeds for opp in ("bot", "default")]
    else:
        jobs = [(s, t, opp, None) for t in args.tactics for s in args.seeds for opp in args.opps]
    out = OUT / (args.out or f"{args.mode}.jsonl")
    done_keys = set()
    if out.exists() and args.mode == "tactics":
        for line in open(out):
            r = json.loads(line)
            done_keys.add((r["seed"], r["tactic"], r["opp"]))
    jobs = [j for j in jobs if (j[0], j[1], j[2]) not in done_keys]
    n_done = len(done_keys)
    total = n_done + len(jobs)
    mode = "a" if args.mode == "tactics" else "w"
    with open(out, mode) as fh, concurrent.futures.ProcessPoolExecutor(args.jobs) as ex:
        for m in ex.map(run_match, jobs):
            fh.write(json.dumps(m) + "\n")
            fh.flush()
            n_done += 1
            print(f"{n_done} of {total} matches done", flush=True)


if __name__ == "__main__":
    main()
