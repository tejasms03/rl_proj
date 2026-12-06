"""Do the six tactics play differently? (2026-12-03)

    PYTHONPATH=upstream:. python -m manager.tactic_shape --seeds $(seq 1 8) --out runs/tactic_shape

Our rule-based team on each preset against the game's AI (normal), with the old team
(dials off) and the dial-shaped team (dials on). Per match, from the raw observations:
  height_def / height_att  mean x of our ten outfield players (m, our goal at -54.4) without / with the ball
  width_att                mean |y| of our outfield players with the ball (m)
  press                    share of their-half possession steps with one of ours within 3 m of their carrier
  possession, shots_for, shots_against, gd
Pass mark (written before the run): with dials on, every pair of presets differs by > 2 SE on at
least one of height_def, height_att, width_att, press (unpaired, over seeds); with dials off,
report how many pairs do, for comparison.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import multiprocessing
from pathlib import Path

import numpy as np

TACTICS = ("high_press", "low_block", "possession", "counter", "wing_play", "false_nine")
STATS = ("height_def", "height_att", "width_att", "press")


def play(tactic, seed, dials, scenario="11_vs_11_stochastic"):
    from grf_tools.matchstats import _is_shot
    from manager.scripted_team import FixedPlan, ScriptedTeam
    from outfield.env.env import OutfieldEnv

    env = OutfieldEnv(scenario, seed=seed, sampler=FixedPlan(tactic), config={"ball_magnet": True})
    obs, info = env.reset(seed=seed), None
    team = ScriptedTeam(dials=dials)
    h = {0: [], 1: []}
    width, press_n, press_d, owned = [], 0, 0, [0, 0]
    shots, owner, shot_open = [0, 0], None, False
    while True:
        obs, _, term, trunc, info = env.step(team.act(env, obs, info))
        raw = env.raw_list[0]
        t = env.possession.owner[0]
        us = np.asarray(raw["left_team"])[1:, :2] * np.array([54.4, -83.6])
        if raw["game_mode"] == 0 and t in (0, 1):
            owned[t] += 1
            h[t].append(us[:, 0].mean())
            if t == 0:
                width.append(np.abs(us[:, 1]).mean())
            else:
                c = int(env.possession.owner[1])
                cp = np.asarray(raw["right_team"])[c, :2] * np.array([54.4, -83.6])
                if cp[0] > 0:
                    press_d += 1
                    press_n += int(np.min(np.linalg.norm(us - cp, axis=1)) < 3.0)
        bt = int(raw["ball_owned_team"])
        if bt == -1:
            if owner is not None and not shot_open and _is_shot(raw, owner):
                shots[owner] += 1
                shot_open = True
        else:
            shot_open, owner = False, bt
        if term or trunc:
            break
    env.close()
    s = raw["score"]
    return {"tactic": tactic, "seed": seed, "dials": dials,
            "height_def": float(np.mean(h[1])), "height_att": float(np.mean(h[0])),
            "width_att": float(np.mean(width)), "press": press_n / max(press_d, 1),
            "possession": owned[0] / max(sum(owned), 1), "shots_for": shots[0],
            "shots_against": shots[1], "gd": int(s[0] - s[1])}


def _run(job):
    return play(*job)


def summarize(rows):
    out = []
    for dials in (False, True):
        rs = [r for r in rows if r["dials"] == dials]
        if not rs:
            continue
        out.append(f"\n### dials {'ON (new team)' if dials else 'OFF (old team)'}\n")
        cols = STATS + ("possession", "shots_for", "shots_against", "gd")
        out.append("| tactic | n | " + " | ".join(cols) + " |\n|---|---|" + "---|" * len(cols))
        by = {t: [r for r in rs if r["tactic"] == t] for t in TACTICS}
        for t, v in by.items():
            if not v:
                continue
            cells = []
            for c in cols:
                x = np.array([r[c] for r in v], float)
                se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
                cells.append(f"{x.mean():.2f} ± {se:.2f}" if c in ("press", "possession") else f"{x.mean():+.1f} ± {se:.1f}")
            out.append(f"| {t} | {len(v)} | " + " | ".join(cells) + " |")
        same = []
        for a, b in itertools.combinations(TACTICS, 2):
            if len(by[a]) < 2 or len(by[b]) < 2:
                continue
            diff = False
            for c in STATS:
                xa, xb = np.array([r[c] for r in by[a]]), np.array([r[c] for r in by[b]])
                se = np.hypot(xa.std(ddof=1) / np.sqrt(len(xa)), xb.std(ddof=1) / np.sqrt(len(xb)))
                diff |= abs(xa.mean() - xb.mean()) > 2 * se
            if not diff:
                same.append(f"{a}/{b}")
        out.append(f"\nPairs NOT distinguishable on any shape stat (> 2 SE): {len(same)} of 15 {same}")
        if dials:
            out.append(f"Pass mark (every pair differs): **{'PASS' if not same else 'FAIL'}**")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 9)))
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", default="runs/tactic_shape")
    p.add_argument("--summary", default=None)
    a = p.parse_args()
    if a.summary:
        print(summarize([json.loads(l) for l in open(Path(a.summary) / "matches.jsonl")]))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "matches.jsonl"
    done = {(r["tactic"], r["seed"], r["dials"]) for r in map(json.loads, open(f))} if f.exists() else set()
    jobs = [(t, s, d) for s in a.seeds for d in (True, False) for t in TACTICS if (t, s, d) not in done]
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        for r in pool.map(_run, jobs):
            print(json.dumps(r), flush=True)
            with open(f, "a") as fh:
                fh.write(json.dumps(r) + "\n")
    table = summarize([json.loads(l) for l in open(f)])
    (out / "summary.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
