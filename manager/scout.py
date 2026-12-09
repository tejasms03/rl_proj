"""Scout (2026-12-09): play every human habit against our styles and log every ball they lose.

    PYTHONPATH=ops/local/engine_scout:upstream:. nice -n 19 python -m manager.scout --seeds 20001 20010 --jobs 6

One job = (seed, our style, their habit, gap); each seed plays all 36 jobs (2 styles x 6 habits x 3 gaps).
Writes (appends; a restart skips jobs already in matches.jsonl):
  runs/scout/matches.jsonl  one row per match  (schema: MATCH_KEYS)
  runs/scout/losses.jsonl   one row per ball they lose  (schema: LOSS_KEYS)
No match traces are saved (about 1 MB a match).
Coordinates: metres in THEIR attacking frame (x = 0 at their own goal line, 105 at ours; y from -34 to 34).
Time: "s" = seconds of play, 10 engine steps = 1 s (players sprint at most about 0.9 m per step). A match is 3000
steps = 300 s of play; the match clock shows 90 min, so "minute" = step / 3000 * 90.
Entries into our third: within one of their possession spells (loose-ball gaps included), the first step they
own the ball at x >= 70 m after owning it at x < 70 m, credited to the cell where they last owned it before.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

ROOT = Path("runs/scout")
OUR_STYLES = ("gegen2", "lowblock_cp")
HABITS = ("short_passer", "long_baller", "dribbler", "quick_counter", "through_ball", "crosser")
GAPS = ("weaker", "equal", "stronger")
XB = ("their third", "middle", "our third")      # x: 0-35, 35-70, 70-105 m
YB = ("left", "centre", "right")                 # y: > 14, -14..14, < -14 m (their view)
CELLS = [f"{x} {y}" for x in XB for y in YB]
MATCH_KEYS = ("seed", "style", "habit", "gap", "goals_for", "goals_against", "losses", "their_poss_s",
              "poss_s_by_cell", "losses_by_cell", "entries_into_our_third_by_cell", "seconds")
LOSS_KEYS = ("seed", "style", "habit", "gap", "step", "minute", "x_m", "y_m", "cell", "how", "pass_len_m",
             "press_m", "ours_within_5m", "spell_s", "our_shot_15s")


def cell(x, y):
    return f"{XB[0 if x < 35 else 1 if x < 70 else 2]} {YB[0 if y > 14 else 1 if y >= -14 else 2]}"


def analyse(d, shots, side=1):
    """d = ManagerEnv.trace(); shots = list of (step, owner, raw x, raw y). Returns (loss rows, match counts)."""
    from manager.probe_report import frame
    ball = frame(np.asarray(d["ball"])[:, :2], side)
    them = frame(np.asarray(d["right"]), side)
    us = frame(np.asarray(d["left"]), side)
    ot, op, gm = np.asarray(d["owned_team"]), np.asarray(d["owned_player"]), np.asarray(d["game_mode"])
    our_shots = [int(s[0]) for s in shots if int(s[1]) == 1 - side]
    poss = {c: 0 for c in CELLS}
    into = {c: 0 for c in CELLS}
    rows, last, last_t, spell_t, prev_xy = [], None, None, None, None
    for t in range(len(ot)):
        if gm[t] != 0:
            last, spell_t, prev_xy = None, None, None
            continue
        bx, by = ball[t]
        if ot[t] == side:
            poss[cell(bx, by)] += 1
            if spell_t is None:
                spell_t = t
            if prev_xy is not None and prev_xy[0] < 70 <= bx:
                into[cell(*prev_xy)] += 1
            last, last_t, prev_xy = int(op[t]), t, (bx, by)
        elif ot[t] == 1 - side:
            if last is not None:
                x, y = ball[last_t]
                travel = float(np.linalg.norm(ball[t] - ball[last_t]))
                dists = np.linalg.norm(us[last_t, 1:] - them[last_t, last], axis=1)
                passed = t - last_t > 2 and travel > 5
                rows.append({"step": int(last_t), "minute": round(last_t / 3000 * 90, 1), "x_m": round(float(x), 1),
                             "y_m": round(float(y), 1), "cell": cell(x, y), "how": "pass cut out" if passed else "dispossessed",
                             "pass_len_m": round(travel, 1) if passed else None, "press_m": round(float(dists.min()), 1),
                             "ours_within_5m": int((dists < 5).sum()), "spell_s": round((last_t - spell_t) / 10, 1),
                             "our_shot_15s": any(t <= s <= t + 150 for s in our_shots)})
            last, spell_t, prev_xy = None, None, None
    by_cell = {c: sum(r["cell"] == c for r in rows) for c in CELLS}
    return rows, {"losses": len(rows), "their_poss_s": round(sum(poss.values()) / 10, 1),
                  "poss_s_by_cell": {c: round(v / 10, 1) for c, v in poss.items()},
                  "losses_by_cell": by_cell, "entries_into_our_third_by_cell": into}


def play(job):
    import time
    t0 = time.time()
    seed, style, habit, gap = job
    from manager.v2.env import CHOICES, ManagerEnv
    env = ManagerEnv(seed, habit, gap)
    env.reset()
    done = False
    while not done:
        _, _, done, _ = env.step(CHOICES.index("gegen2"), style)
    rows, m = analyse(env.trace(), env.shot_list)
    key = {"seed": seed, "style": style, "habit": habit, "gap": gap}
    match = {**key, "goals_for": int(env.score[0]), "goals_against": int(env.score[1]), **m, "seconds": round(time.time() - t0, 1)}
    return match, [{**key, **r} for r in rows]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", default=str(ROOT))
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fm, fl = out / "matches.jsonl", out / "losses.jsonl"
    done = set()
    if fm.exists():
        done = {(r["seed"], r["style"], r["habit"], r["gap"]) for r in map(json.loads, fm.read_text().splitlines())}
    if fl.exists():  # a crash between the two writes leaves losses without a match row: drop them (that match reruns)
        keep = [l for l in fl.read_text().splitlines()
                if (lambda r: (r["seed"], r["style"], r["habit"], r["gap"]) in done)(json.loads(l))]
        fl.write_text("".join(l + "\n" for l in keep))
    jobs = [(s, st, h, g) for s in range(a.seeds[0], a.seeds[1] + 1) for st in OUR_STYLES for h in HABITS for g in GAPS
            if (s, st, h, g) not in done]
    print(f"{len(jobs)} matches to play", flush=True)
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = [pool.submit(play, j) for j in jobs]
        for n, f in enumerate(concurrent.futures.as_completed(futs), 1):
            match, rows = f.result()
            with open(fl, "a") as h:      # losses first: a match row means its losses are written
                for r in rows:
                    h.write(json.dumps(r) + "\n")
            with open(fm, "a") as h:
                h.write(json.dumps(match) + "\n")
            print(f"{n} of {len(jobs)} done", flush=True)


if __name__ == "__main__":
    main()
