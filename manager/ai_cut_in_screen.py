"""SCREEN 2026-12-09, branch ai-cut-in (seeds 18101-18140, paired): RL_ALL_CUT_IN=1 lets every AI player break
off his animation into a kick (carrier, after the touch) or a slide (within 3 m of their ball). Does it work?

    PYTHONPATH=runs/local/engine_aicut:upstream:. nice -n 19 python -m manager.ai_cut_in_screen --jobs 6

Set-up = Tejas's game minus the human: right (Barca) plays gegen2_last + jockey all + open-goal shot,
both teams difficulty 1.0, no injury time; the left team is the plain game AI. Arms: off (RL_OFFSIDE_AWARE=0)
and on (RL_ALL_CUT_IN=1, both teams). Pass marks: docs/ai_cut_in/PREREGISTERED.md (frozen before the run).
"""
from __future__ import annotations

import argparse, concurrent.futures, json, os, re, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path("runs/ai_cut_in")
SEEDS = list(range(18101, 18141))
ARMS = {"off": "0", "on": "1"}
MX = 54.4

CHILD = r'''
import json, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
from gfootball.env import config as gconfig, football_env
from manager.style_registry import apply_style
seed = int(sys.argv[1])
env = football_env.FootballEnv(gconfig.Config({"level": "11_vs_11_stochastic", "players": [], "real_time": False,
      "left_team_difficulty": 1.0, "right_team_difficulty": 1.0, "game_engine_random_seed": seed,
      "end_episode_on_score": False}))
o = env.reset()
assert env.unwrapped._config["left_team_difficulty"] == 1.0 and env.unwrapped._config["right_team_difficulty"] == 1.0
apply_style(env.unwrapped, "gegen2_last", side="right")
for s in range(11): env.set_jockey("right", s, True)
env.set_open_goal_shot("right", True)
near = 0; done = False
while not done:
    o, r, done, info = env.step([])
    ob = env.unwrapped.observation()
    if ob["ball_owned_team"] == 1 and (ob["ball"][0] + 1.0) * 54.4 < 25.0: near += 1
print("RESULT " + json.dumps({"score": [int(x) for x in ob["score"]], "near_steps": near}), flush=True)
'''


def _run(job):
    seed, arm = job
    out = ROOT / f"{arm}_{seed}.json"
    if out.exists():
        return json.loads(out.read_text())
    env = dict(os.environ, RL_ALL_CUT_IN=ARMS[arm], GRF_LOG_OFFSIDE="1", GRF_LOG_CUT="1")
    import time
    t0 = time.time()
    p = subprocess.run([sys.executable, "-c", CHILD, str(seed)], env=env, capture_output=True, text=True)
    res = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    if not res:
        raise RuntimeError(f"seed {seed} arm {arm} failed:\n{p.stderr[-2000:]}")
    r = json.loads(res[-1][7:])
    wall = time.time() - t0
    cut = [l for l in p.stderr.splitlines() if l.startswith("CUTIN ")]
    calls = {}
    for l in p.stderr.splitlines():
        m = re.search(r"OFFSIDE t=(\d+) team=(\d)", l)
        if m:
            calls[m.group(1)] = int(m.group(2))
    r.update(wall_s=wall, cut_kick=sum("kind=kick" in l for l in cut), cut_slide=sum("kind=slide" in l for l in cut),
             seed=seed, arm=arm, offside_right=sum(v == 1 for v in calls.values()),
             offside_left=sum(v == 0 for v in calls.values()))
    out.write_text(json.dumps(r))
    return r


def summary():
    rows = {(r["arm"], r["seed"]): r for r in (json.loads(f.read_text()) for f in ROOT.glob("*_*.json"))}
    seeds = [s for s in SEEDS if ("off", s) in rows and ("on", s) in rows]
    keys = {"AI cut-in kicks per match (want ↑: it happens)": lambda r: r.get("cut_kick", 0),
            "AI cut-in slides per match (want ↑: it happens)": lambda r: r.get("cut_slide", 0),
            "Barca (right) goals per match (want ⚪ or ↑)": lambda r: r["score"][1],
            "left goals per match (want ⚪ or ↑)": lambda r: r["score"][0],
            "Barca seconds on the ball within 25 m of goal (want ⚪)": lambda r: r["near_steps"] / 10,
            "seconds of compute per match (want ⚪)": lambda r: r["wall_s"]}
    lines = [f"# AI cut-in screen: n = {len(seeds)} paired seeds\n", "| | off | on | on − off |", "|---|---|---|---|"]
    for k, f in keys.items():
        a = np.array([f(rows[("off", s)]) for s in seeds], float); b = np.array([f(rows[("on", s)]) for s in seeds], float)
        d = b - a; se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        se_a = a.std(ddof=1) / np.sqrt(len(a)); se_b = b.std(ddof=1) / np.sqrt(len(b))
        lines.append(f"| {k} | {a.mean():.2f} ± {se_a:.2f} | {b.mean():.2f} ± {se_b:.2f} | {d.mean():+.2f} ± {se:.2f} |")
    text = "\n".join(lines)
    (ROOT / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=6); ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if not a.summary:
        jobs = [(s, arm) for s in SEEDS for arm in ARMS]
        with concurrent.futures.ProcessPoolExecutor(a.jobs) as ex:
            for i, r in enumerate(ex.map(_run, jobs), 1):
                print(f"{i} of {len(jobs)} matches done", flush=True)
    summary()
