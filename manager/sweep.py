"""Sweeping rule for our keeper (2026-12-08): a hand-written layer on top of keeper v3.

When a loose ball is in behind our outfield line and the keeper can reach its path clearly before
their nearest player, the rule takes the keeper's controls: sprint to where the ball will be, then
clear it long upfield. Every other step is keeper v3's own choice.

    PYTHONPATH=upstream:. python -m manager.sweep test --jobs 4      # on vs off, paired seeds
    PYTHONPATH=upstream:. python -m manager.sweep report

Frame: our team is the left side, we attack +x, our goal line is at x = -54.4 m.
Speeds from the engine (gamedefines.hpp): sprint 8 m/s.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

from manager.ai_env import NAMES, AIManagerEnv
from outfield.env.actions import BALL, SPEED, direction_index

M = np.array([54.4, -83.6])        # raw pitch units -> metres, y up (outfield.env.actions.METRES)
GOAL_X = -54.4
SPRINT = 8.0                       # m/s, engine sprintVelocity
START_S = 0.3                      # keeper start-up from standing
MARGIN_S = 0.3                     # keeper must win the race by this much
HORIZON_S = 2.5                    # how far ahead the ball path is predicted
STEP = 0.1
BALL_DECAY = 0.97                  # per-step slowdown of a rolling ball (rough)
MAX_OUT_M = 35.0                   # never chase further than this from our goal line
HIGH_M = 2.0                       # balls above this are not swept (keeper v3 handles crosses)
REACH_M = 2.0                      # close enough to play the ball
RUSH_MAX_M = 25.0                  # 1v1 rush: their carrier within this of our goal line...
RUSH_LEAD_S = 0.3                  # ...run at where he will be this far ahead
RUSH_STOP_M = 1.5                  # this close: hand back to keeper v3 (saves, smothering)
OUT = Path("runs/sweep")


def sweep_target(raw) -> np.ndarray | None:
    """Point (metres) the keeper should run to, or None to leave him to keeper v3."""
    if int(raw["ball_owned_team"]) != -1:
        return None
    us = np.asarray(raw["left_team"])[:, :2] * M
    them = np.asarray(raw["right_team"])[:, :2] * M
    ball = np.asarray(raw["ball"])
    if ball[2] > HIGH_M:
        return None
    b = ball[:2] * M
    v = np.asarray(raw["ball_direction"])[:2] * M          # metres per step
    last_line = us[1:, 0].min()                            # deepest outfield player of ours
    k = us[0]
    for i in range(1, int(HORIZON_S / STEP) + 1):
        b = b + v
        v = v * BALL_DECAY
        t = i * STEP
        if b[0] > last_line or b[0] - GOAL_X > MAX_OUT_M or b[0] < GOAL_X:
            continue                                        # not in behind, too far out, or over the line
        t_keeper = START_S + np.linalg.norm(b - k) / SPRINT
        t_them = np.linalg.norm(them - b, axis=1).min() / SPRINT
        if t_keeper <= t + 0.2 and t_keeper + MARGIN_S < t_them:
            return b
    return None


def rush_target(raw) -> np.ndarray | None:
    """1v1 rush (added 2026-12-08): their player has the ball in our half, none of our outfield
    players is closer to our goal than he is, and he is within RUSH_MAX_M of our goal line.
    Returns where to run (his position RUSH_LEAD_S ahead), or None."""
    if int(raw["ball_owned_team"]) != 1:
        return None
    us = np.asarray(raw["left_team"])[:, :2] * M
    p = int(raw["ball_owned_player"])
    c = np.asarray(raw["right_team"])[p, :2] * M
    cv = np.asarray(raw["right_team_direction"])[p, :2] * M          # metres per step
    if c[0] - GOAL_X > RUSH_MAX_M or c[0] >= 0:
        return None
    goal = np.array([GOAL_X, 0.0])
    if (np.linalg.norm(us[1:] - goal, axis=1) < np.linalg.norm(c - goal)).any():
        return None                                         # a defender is still goal-side
    t = c + cv * (RUSH_LEAD_S / STEP)
    if np.linalg.norm(t - us[0]) <= RUSH_STOP_M:
        return None
    return t


class SweepEnv(AIManagerEnv):
    """AIManagerEnv with the sweeping rule on our keeper (sweep=False: plain keeper v3)."""

    def __init__(self, *a, sweep: bool = True, rush: bool = False, **kw):
        super().__init__(*a, **kw)
        self.sweep, self.sweep_steps, self.sweeps = sweep, 0, 0
        self.rush, self.rushes, self._rushing = rush, 0, False
        self._was = False

    def _keeper_actions(self) -> dict:
        a = super()._keeper_actions()
        if not self.sweep:
            return a
        raw = self.env.raw_list[0]
        k = np.asarray(raw["left_team"])[0, :2] * M
        ball = np.asarray(raw["ball"])
        owned = (int(raw["ball_owned_team"]), int(raw["ball_owned_player"]))
        if owned == (0, 0) and self._was:                  # won it: clear long upfield
            a["move"][0] = direction_index(1.0, 0.0)
            a["ball"][0] = BALL.index("long_pass")
            a["power"][0] = 1.0
            self._was = False
            return a
        target = sweep_target(raw)
        if target is None:
            self._was = False
            r = rush_target(raw) if self.rush else None
            if r is None:
                self._rushing = False
                return a
            if not self._rushing:
                self.rushes += 1
            self._rushing = True
            d = r - k
            a["move"][0] = direction_index(float(d[0]), float(d[1]))
            a["speed"][0] = SPEED.index("sprint")
            a["ball"][0] = 0
            return a
        if not self._was:
            self.sweeps += 1
        self._was = True
        self.sweep_steps += 1
        d = target - k
        a["move"][0] = direction_index(float(d[0]), float(d[1]))
        a["speed"][0] = SPEED.index("sprint")
        a["ball"][0] = 0
        if np.linalg.norm(ball[:2] * M - k) <= REACH_M:   # at the ball: clear it first time
            a["move"][0] = direction_index(1.0, 0.0)
            a["ball"][0] = BALL.index("long_pass")
            a["power"][0] = 1.0
        return a


# --- test: rule on vs off, same seeds ----------------------------------------------------

SEEDS = list(range(8001, 8033))
STYLES = tuple(NAMES)                # all 7, so "does sweeping change the answer from compact" can be read


def _play(job):
    seed, style, on = job[:3]
    rush = len(job) > 3 and job[3]
    env = SweepEnv(seed=seed, sweep=on, rush=rush)
    env.reset(seed=seed)
    k = NAMES.index(style)
    while True:
        _, _, term, trunc, _ = env.step({"tactic": np.array([k])})
        if term or trunc:
            break
    s = [int(x) for x in env.raw["score"]]
    behind = [x for x in env.shots_against if x["goal_side"] <= 1]
    return {"seed": seed, "style": style, "sweep": on, "score": s, "gd": s[0] - s[1],
            "against": s[1], "shots_against": len(env.shots_against),
            "behind_shots": len(behind), "behind_goals": sum(x["goal"] for x in behind),
            "sweeps": env.sweeps, "sweep_steps": env.sweep_steps, "rush": rush, "rushes": env.rushes}


def test(jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "matches.jsonl"
    done = set()
    if f.exists():
        done = {(r["seed"], r["style"], r["sweep"]) for r in map(json.loads, f.read_text().splitlines())}
    todo = [(s, st, on) for st in STYLES for s in SEEDS for on in (False, True) if (s, st, on) not in done]
    print(f"{len(todo)} matches to play", flush=True)
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(jobs, mp_context=ctx) as pool:
        for i, fut in enumerate(concurrent.futures.as_completed([pool.submit(_play, j) for j in todo]), 1):
            with open(f, "a") as fh:
                fh.write(json.dumps(fut.result()) + "\n")
            if i % 16 == 0:
                print(f"{i}/{len(todo)}", flush=True)


def report():
    rows = [json.loads(l) for l in open(OUT / "matches.jsonl")]
    by = {(r["seed"], r["style"], r["sweep"]): r for r in rows}
    L = ["# Sweeping rule: on vs off (keeper v3 underneath), paired seeds 8001-8032", "",
         "| our style | measure | off | on | on - off (paired) |", "|---|---|---|---|---|"]
    for st in STYLES:
        seeds = [s for s in SEEDS if (s, st, True) in by and (s, st, False) in by]
        for key in ("gd", "against", "behind_shots", "behind_goals", "sweeps"):
            a = np.array([by[(s, st, False)][key] for s in seeds], float)
            b = np.array([by[(s, st, True)][key] for s in seeds], float)
            d = b - a
            se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
            L.append(f"| {st} | {key} | {a.mean():.2f} | {b.mean():.2f} | {d.mean():+.2f} ± {se:.2f} |")
        L.append(f"| {st} | matches | {len(seeds)} | | |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("test", "report", "rush", "rush_report"))
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.phase == "rush":
        rush_test(a.jobs)
    if a.phase in ("rush", "rush_report"):
        rush_report()
        return
    if a.phase == "test":
        test(a.jobs)
    report()



# --- rush test (2026-12-08): sweep + 1v1 rush, compared with the sweep test's off/on arms -------

RUSH_OUT = Path("runs/sweep_rush")


def rush_test(jobs):
    RUSH_OUT.mkdir(parents=True, exist_ok=True)
    f = RUSH_OUT / "matches.jsonl"
    done = set()
    if f.exists():
        done = {(r["seed"], r["style"]) for r in map(json.loads, f.read_text().splitlines())}
    todo = [(s, st, True, True) for st in STYLES for s in SEEDS if (s, st) not in done]
    print(f"{len(todo)} matches to play", flush=True)
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(jobs, mp_context=ctx) as pool:
        for i, fut in enumerate(concurrent.futures.as_completed([pool.submit(_play, j) for j in todo]), 1):
            with open(f, "a") as fh:
                fh.write(json.dumps(fut.result()) + "\n")
            if i % 16 == 0:
                print(f"{i}/{len(todo)}", flush=True)


def rush_report():
    base = {(r["seed"], r["style"], r["sweep"]): r for r in map(json.loads, open(OUT / "matches.jsonl"))}
    rush = {(r["seed"], r["style"]): r for r in map(json.loads, open(RUSH_OUT / "matches.jsonl"))}

    def diff(a, b, key):
        d = np.array([a[k][key] - b[k][key] for k in a if k in b], float)
        return f"{d.mean():+.2f} ± {d.std(ddof=1) / np.sqrt(len(d)):.2f}"

    L = ["# Sweep + 1v1 rush vs keeper v3 alone (off arm from runs/sweep), paired seeds 8001-8032", "",
         "| our style | GD off | GD rush | against: rush - off | behind goals: rush - off | rushes/match | GD vs compact (rush on) |",
         "|---|---|---|---|---|---|---|"]
    for st in STYLES:
        on = {s: rush[(s, st)] for s in SEEDS if (s, st) in rush}
        off = {s: base[(s, st, False)] for s in on if (s, st, False) in base}
        comp = {s: rush[(s, "compact")] for s in on if (s, "compact") in rush}
        L.append(f"| {st} | {np.mean([off[s]['gd'] for s in off]):+.2f} | {np.mean([on[s]['gd'] for s in on]):+.2f} | "
                 f"{diff(on, off, 'against')} | {diff(on, off, 'behind_goals')} | "
                 f"{np.mean([on[s]['rushes'] for s in on]):.2f} | {diff(on, comp, 'gd') if st != 'compact' else '-'} |")
    (RUSH_OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
