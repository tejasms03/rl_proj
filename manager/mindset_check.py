"""Mindset check (2026-12-08): does a per-player mindset change what that player does?
Pass mark: runs/mindset/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.mindset_check --jobs 4 [--stall-breaker]

Compact all match, keeper v3, AI 0.95 v 0.95 (opponent style from the seed), seeds 4501-4532,
each played twice: both centre-backs (slots 4, 5; engine mindset 0) as the engine gives them vs
both set to mindset 0.5 (`set_mindset`, a "ball-playing" centre-back) for the whole match.

A centre-back pass: the ball leaves a centre-back (last owner) and the next owner is one of our
players. Its forward gain is the receiver's x when he gets it minus the centre-back's x at his
last touch (m, toward their goal). Lost: the next owner is theirs. Paired by seed, mean ± SE
over matches.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/mindset")
SEEDS = list(range(4501, 4533))
CBS = (4, 5)
VALUE = 0.5


def _run(job):
    seed, on, breaker = job
    from manager.ai_env import NAMES, AIManagerEnv
    from value.xg import MX

    class Env(AIManagerEnv):
        def _track(self, raw):
            super()._track(raw)
            m = self.m
            team, pl = int(raw["ball_owned_team"]), int(raw["ball_owned_player"])
            if team < 0:
                return
            x = float(np.asarray(raw["left_team"] if team == 0 else raw["right_team"])[pl, 0]) * MX
            last = m["last"]
            if last is not None and (team, pl) != last[:2]:
                lt, lp, lx = last
                if lt == 0 and lp in CBS and int(raw["game_mode"]) == 0:
                    if team == 0:
                        m["passes"] += 1
                        m["gain"] += x - lx
                        m["forward"] += x - lx > 5.0
                    else:
                        m["lost"] += 1
            if team == 0 and pl in CBS:
                m["cb_steps"] += 1
            m["last"] = (team, pl, x)
            if int(raw["ball_owned_team"]) == 1:
                us = np.asarray(raw["left_team"])
                m["def_n"] += 1
                m["cb_x_def"] += float(us[list(CBS), 0].mean()) * MX

    env = Env(seed=seed, stall_breaker=breaker)
    env.reset(seed=seed)
    env.m = {"last": None, "passes": 0, "gain": 0.0, "forward": 0, "lost": 0, "cb_steps": 0,
             "def_n": 0, "cb_x_def": 0.0}
    if on:
        for s in CBS:
            env.env._env.unwrapped.set_mindset("left", s, VALUE)
    k = NAMES.index("compact")
    while True:
        _, _, term, trunc, info = env.step({"tactic": np.array([k])})
        if term or trunc:
            break
    env.close()
    m = env.m
    return {"seed": seed, "on": on, "score": info["score"], "gd": info["score"][0] - info["score"][1],
            "xg": info["xg"], "shots": env.match_shots, "opponent": info["opponent"],
            "stall": bool(info.get("stalled", False)), "breaker": breaker,
            "cb_passes": m["passes"], "cb_lost": m["lost"], "cb_steps_on_ball": m["cb_steps"],
            "gain_per_pass_m": m["gain"] / m["passes"] if m["passes"] else None,
            "forward_share": m["forward"] / m["passes"] if m["passes"] else None,
            "cb_x_defending_m": m["cb_x_def"] / m["def_n"] if m["def_n"] else None}


def _table(by, seeds, title):
    se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
    L = [title, "", "| | CBs as given (0) | CBs at 0.5 | 0.5 - given |", "|---|---|---|---|"]
    res = {}
    for name, f in (("forward gain per completed CB pass (m)", lambda r: r["gain_per_pass_m"]),
                    ("share of CB passes gaining > 5 m", lambda r: r["forward_share"]),
                    ("completed CB passes / match", lambda r: r["cb_passes"]),
                    ("CB balls lost to them / match", lambda r: r["cb_lost"]),
                    ("CB steps on the ball / match", lambda r: r["cb_steps_on_ball"]),
                    ("CB mean x while they have the ball (m)", lambda r: r["cb_x_defending_m"]),
                    ("shots for / match", lambda r: r["shots"][0]),
                    ("xG for / match", lambda r: r["xg"][0]),
                    ("xG against / match", lambda r: r["xg"][1]),
                    ("goals for / match", lambda r: r["score"][0]),
                    ("goals against / match", lambda r: r["score"][1]),
                    ("goal difference / match", lambda r: r["gd"])):
        a = np.array([f(by[(s, False)]) for s in seeds], float)
        b = np.array([f(by[(s, True)]) for s in seeds], float)
        d = b - a
        res[name] = d
        L.append(f"| {name} | {a.mean():.3f} ± {se(a):.3f} | {b.mean():.3f} ± {se(b):.3f} | {d.mean():+.3f} ± {se(d):.3f} |")
    return L, res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--stall-breaker", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    by = {}
    log = OUT / "matches.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            by[(r["seed"], r["on"])] = r
    jobs = [(s, o, a.stall_breaker) for s in SEEDS for o in (False, True) if (s, o) not in by]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            by[(r["seed"], r["on"])] = r
            with open(log, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(r, flush=True)
    stalled = [s for s in SEEDS if by[(s, False)]["stall"] or by[(s, True)]["stall"]]
    has = lambda s: by[(s, False)]["cb_passes"] and by[(s, True)]["cb_passes"]
    keep = [s for s in SEEDS if s not in stalled and has(s)]
    L, res = _table(by, keep, f"## Main test: {len(keep)} pairs (stall pairs left out: {stalled})")
    d = res["forward gain per completed CB pass (m)"]
    se = d.std(ddof=1) / np.sqrt(len(d))
    ok = d.mean() > 2 * se
    head = ["# Mindset check: result", "",
            "Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Both centre-backs (slots 4, 5) at "
            f"mindset {VALUE} vs as the engine gives them (0); mean ± SE over matches. Stall breaker "
            f"{'on' if a.stall_breaker else 'off'}.", "",
            f"Forward gain per completed CB pass, 0.5 - given: {d.mean():+.3f} ± {se:.3f} m "
            f"-> **{'PASS 🟢' if ok else 'FAIL 🔴'}** (pass: higher by > 2 SE)", ""]
    all_seeds = [s for s in SEEDS if has(s)]
    L2, _ = _table(by, all_seeds, f"## All {len(all_seeds)} pairs (stalls in)")
    text = "\n".join(head + L + [""] + L2) + "\n"
    (OUT / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
