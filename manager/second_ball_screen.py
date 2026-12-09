"""SCREEN (spare seeds 11101-11124, counts nothing), 2026-12-08: does "second balls" help gegenpress
against every habit and when weaker, or only against the long ball?

    PYTHONPATH=ops/local/engine_habit5:upstream:. nice -n 19 python -m manager.second_ball_screen --jobs 6

Add-on (manager/addon_screen.py, arm gg_second): without the ball, slot 6 sits 10 m deeper and slots 5, 7
5 m deeper, to win knock-downs. Add-on screen: vs long ball at equal strength +0.71 ± 0.26 points,
net xG +0.52 ± 0.18 (n=24).
New matches: gg_second vs short_passer, dribbler, quick_counter, through_ball at equal; gg_second vs all 5
habits when weaker (0.5 v 0.95); gegen controls when weaker vs short_passer, long_baller (the others exist).
Controls: equal = runs/style_habit_screen (gegen); weaker = runs/style_gap_screen/weaker (gegen) + here.
Named before the run: MAIN = points, gg_second minus gegen, per habit and gap; also xG against, net xG.
Decision rule (proposal): keep it in gegenpress for good if no habit × gap is 🔴 on points or net xG;
otherwise it becomes a manager add-on for the habits where it helps.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

ROOT = Path("runs/second_ball_screen")
SEEDS = list(range(11101, 11125))
HABITS = ("short_passer", "long_baller", "dribbler", "quick_counter", "through_ball")
GAPS = {"equal": (0.95, 0.95), "weaker": (0.5, 0.95)}
JOBS = ([(s, "gg_second", h, "equal") for h in HABITS if h != "long_baller" for s in SEEDS]
        + [(s, "gg_second", h, "weaker") for h in HABITS for s in SEEDS]
        + [(s, "gegen", h, "weaker") for h in ("short_passer", "long_baller") for s in SEEDS])


def _run(job):
    seed, arm, habit, gap = job
    left, right = GAPS[gap]
    from outfield import env as oe
    from manager.style_registry import apply_style
    from manager.addon_screen import addon
    if not hasattr(oe.OutfieldEnv, "_init0"):
        oe.OutfieldEnv._init0 = oe.OutfieldEnv.__init__
        oe.OutfieldEnv._reset0 = oe.OutfieldEnv.reset

    def init(self, *a, config=None, **k):
        config = dict(config or {})
        config["left_team_difficulty"], config["right_team_difficulty"] = left, right
        oe.OutfieldEnv._init0(self, *a, config=config, **k)

    def reset(self, *a, **k):
        o = oe.OutfieldEnv._reset0(self, *a, **k)
        core = self._env.unwrapped
        assert (core._config["left_team_difficulty"], core._config["right_team_difficulty"]) == (left, right)
        apply_style(core, "gegen")
        if arm == "gg_second":
            addon(core, "gg_second")
        for p in range(1, 11):
            core.set_on_ball_style("right", p, habit)
        return o

    oe.OutfieldEnv.__init__ = init
    oe.OutfieldEnv.reset = reset
    from manager import engine_styles as es, high_line_check as h
    out = ROOT / gap
    name = f"{arm}-{habit}"
    es.STYLES[name] = {}
    (out / "npz").mkdir(parents=True, exist_ok=True)
    es.play(name, seed, str(out / "npz"))
    h.OUT = out
    r = h.measure(name, seed)
    r.update({"ours": arm, "theirs": habit, "gap": gap})
    return r


def summarise():
    rows = {}
    srcs = [(ROOT / "equal" / "matches.jsonl", "equal"), (ROOT / "weaker" / "matches.jsonl", "weaker"),
            (Path("runs/style_habit_screen/matches.jsonl"), "equal"), (Path("runs/style_gap_screen/weaker/matches.jsonl"), "weaker"),
            (Path("runs/addon_screen/matches.jsonl"), "equal")]
    for f, gap in srcs:
        if f.exists():
            for l in f.read_text().splitlines():
                r = json.loads(l)
                if r["ours"] in ("gegen", "gg_second"):
                    rows[(gap, r["ours"], r["theirs"], r["seed"])] = r
    pts = lambda g: 3 if g > 0 else 1 if g == 0 else 0

    def cell(v, want):
        v = np.asarray(v, float)
        if len(v) < 2:
            return "n/a"
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        mk = "⚪ " if abs(m) < 0.5 * se else ("🟢 " if m * want > 0 else "🔴 ") if abs(m) > 2 * se else ("↗🟢? " if m * want > 0 else "↘🔴? ")
        return f"{mk}{m:+.2f} ± {se:.2f} ({len(v)})"

    L = ["# Second balls on gegenpress, every habit and gap (SCREEN, spare seeds 11101-11124, counts nothing)", "",
         "gg_second minus gegen, paired by seed, mean ± SE over matches (n).", "",
         "| gap | their habit | points (MAIN, want ↑) | xG against (want ↓) | net xG (want ↑) | xG for (want ↑) |", "|---|---|---|---|---|---|"]
    for gap in GAPS:
        for hb in HABITS:
            pr = [(rows[(gap, "gg_second", hb, s)], rows[(gap, "gegen", hb, s)]) for s in SEEDS
                  if (gap, "gg_second", hb, s) in rows and (gap, "gegen", hb, s) in rows]
            L.append(f"| {gap} | {hb} | {cell([pts(a['gd']) - pts(b['gd']) for a, b in pr], 1)} | "
                     f"{cell([a['xg_against'] - b['xg_against'] for a, b in pr], -1)} | "
                     f"{cell([(a['xg_for'] - a['xg_against']) - (b['xg_for'] - b['xg_against']) for a, b in pr], 1)} | "
                     f"{cell([a['xg_for'] - b['xg_for'] for a, b in pr], 1)} |")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    done = set()
    for gap in GAPS:
        (ROOT / gap).mkdir(parents=True, exist_ok=True)
        f = ROOT / gap / "matches.jsonl"
        if f.exists():
            done |= {(json.loads(l)["seed"], json.loads(l)["ours"], json.loads(l)["theirs"], gap) for l in f.read_text().splitlines()}
    jobs = [j for j in JOBS if j not in done]
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        for r in pool.map(_run, jobs):
            with open(ROOT / r["gap"] / "matches.jsonl", "a") as fh:
                fh.write(json.dumps(r) + "\n")
    s = summarise()
    (ROOT / "summary.md").write_text(s + "\n")
    print(s)


if __name__ == "__main__":
    main()
