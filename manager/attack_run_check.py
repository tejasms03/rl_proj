"""Attacking-run check (2026-12-08): does naming the runner change what that player does?
Pass mark: runs/attack_run/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.attack_run_check --jobs 2

Compact all match, keeper v3, AI 0.95 v 0.95 (opponent style from the seed), seeds 4201-4232,
each played twice: no runner named vs our left winger (slot 10, LM) named as the attacking
runner for the whole match (`set_runner`). Measured while we have the ball in open play
(game_mode 0, ball owned by us): the share of those steps with the winger level with or beyond
their last outfield defender (within 2 m), his mean x (m), the runs he starts (engine oracle).
Also shots, xG and goals for and against. Paired by seed, mean ± SE over matches.

Stall rule (written before the run): a match is a stall if at any point the ball's path over 300
consecutive open-play steps is under 3 m. Pairs with a stall in either match are left out of the
main test and counted; the table with them in is reported too.

Inert control: `python -m manager.marking_check --inert-trace` with the unpatched and the patched
engine, then `--compare` (positions identical, seeds 1 and 2, 1500 steps, every player AI).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/attack_run")
SEEDS = list(range(4201, 4233))
RUNNER = 10                  # left winger (LM) in 11_vs_11_stochastic
LEVEL_M = 2.0
STALL_STEPS, STALL_M = 300, 3.0


def _run(job):
    seed, named = job
    from gfootball.env.football_env_core import FootballEnvCore
    from manager.ai_env import NAMES, AIManagerEnv
    from value.xg import MX, MY
    C = {n: i for i, n in enumerate(FootballEnvCore.ORACLE_COLUMNS)}

    class Env(AIManagerEnv):
        def _track(self, raw):
            super()._track(raw)
            m = self.m
            b = np.asarray(raw["ball"][:2]) * (MX, MY)
            if int(raw["game_mode"]) == 0:
                if m["prev_ball"] is not None:
                    m["path"].append(float(np.hypot(*(b - m["prev_ball"]))))
                    if len(m["path"]) > STALL_STEPS:
                        m["path"].popleft()
                    if len(m["path"]) == STALL_STEPS and sum(m["path"]) < STALL_M:
                        m["stall"] = True
                m["prev_ball"] = b
            else:
                m["path"].clear()
                m["prev_ball"] = None
            o = self.env._env.unwrapped.get_oracle("left")
            run = o[:, C["attacking_run"]] > 0
            who = int(np.argmax(run)) if run.any() else -1
            if who >= 0 and who != m["last"]:
                m["starts"] += 1
                m["starts_named"] += who == RUNNER
            m["last"] = who
            if int(raw["game_mode"]) == 0 and int(raw["ball_owned_team"]) == 0:
                us = np.asarray(raw["left_team"])
                them = np.asarray(raw["right_team"])
                last_def = float(them[1:, 0].max()) * MX
                x = float(us[RUNNER, 0]) * MX
                m["n"] += 1
                m["level"] += x >= last_def - LEVEL_M
                m["x"] += x

    env = Env(seed=seed)
    env.reset(seed=seed)
    env.m = {"n": 0, "level": 0, "x": 0.0, "starts": 0, "starts_named": 0, "last": -1,
             "path": collections.deque(), "prev_ball": None, "stall": False}
    if named:
        env.env._env.unwrapped.set_runner("left", RUNNER)
    k = NAMES.index("compact")
    while True:
        _, _, term, trunc, info = env.step({"tactic": np.array([k])})
        if term or trunc:
            break
    env.close()
    m = env.m
    return {"seed": seed, "named": named, "score": info["score"],
            "gd": info["score"][0] - info["score"][1], "xg": info["xg"],
            "shots": env.match_shots, "opponent": info["opponent"], "stall": m["stall"],
            "steps_our_ball": m["n"],
            "level_share": m["level"] / m["n"] if m["n"] else None,
            "runner_x_m": m["x"] / m["n"] if m["n"] else None,
            "runs": m["starts"], "runs_by_winger": m["starts_named"]}


def _table(by, seeds, title):
    se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
    L = [title, "", "| | no runner named | winger named | named - none |", "|---|---|---|---|"]
    res = {}
    for name, f in (("winger level with / beyond their last defender (share of our ball)", lambda r: r["level_share"]),
                    ("winger mean x while we have the ball (m)", lambda r: r["runner_x_m"]),
                    ("runs started / match", lambda r: r["runs"]),
                    ("runs started by the winger / match", lambda r: r["runs_by_winger"]),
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
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    by = {}
    log = OUT / "matches.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            by[(r["seed"], r["named"])] = r
    jobs = [(s, n) for s in SEEDS for n in (False, True) if (s, n) not in by]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            by[(r["seed"], r["named"])] = r
            with open(log, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(r, flush=True)
    stalled = [s for s in SEEDS if by[(s, False)]["stall"] or by[(s, True)]["stall"]]
    keep = [s for s in SEEDS if s not in stalled and by[(s, False)]["steps_our_ball"] and by[(s, True)]["steps_our_ball"]]
    L, res = _table(by, keep, f"## Main test: {len(keep)} pairs (stall pairs left out: {stalled})")
    d = res["winger level with / beyond their last defender (share of our ball)"]
    se = d.std(ddof=1) / np.sqrt(len(d))
    ok = d.mean() > 2 * se
    head = ["# Attacking-run check: result", "",
            "Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Left winger (slot 10) named as the "
            "attacking runner all match vs no runner named; mean ± SE over matches.", "",
            f"Winger level with / beyond their last defender, named - none: {d.mean():+.4f} ± {se:.4f} "
            f"-> **{'PASS 🟢' if ok else 'FAIL 🔴'}** (pass: higher by > 2 SE)", ""]
    all_seeds = [s for s in SEEDS if by[(s, False)]["steps_our_ball"] and by[(s, True)]["steps_our_ball"]]
    L2, _ = _table(by, all_seeds, f"## All {len(all_seeds)} pairs (stalls in)")
    text = "\n".join(head + L + [""] + L2) + "\n"
    (OUT / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
