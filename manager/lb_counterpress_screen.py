"""SCREEN (spare seeds 11101-11124, counts nothing), 2026-12-08: low block + a short counter-press.

    PYTHONPATH=ops/local/engine_habit5:upstream:. nice -n 19 python -m manager.lb_counterpress_screen --jobs 6

Why: runs/attack_chain/zones.md: low block's deep counters are no worse than gegen's; the shot gap is balls
won in their third (gegen ~10 per match, low block 1.7 weaker / 4.4 equal). Idea (Tejas, 2026-12-08): keep
the deep shape, press only for 4 s after losing the ball.
Ours (new): lbcp = low block (exactly low_block_test's setters) + set_press(3, 50, 0) + set_press_window(4)
+ set_press_cover(0.3) + set_press_slide(False); lbcp_push = the same with push_m = 10.
Controls lowblock and gegen: the existing matches on the same seeds and engine pin (weaker:
runs/style_gap_screen/weaker, equal: runs/style_habit_screen), not rerun.
Named before the run (2026-12-08): MAIN = balls won in their third per match, new minus lowblock;
MUST NOT RISE = xG against vs lowblock; secondary: shots, xG for, net xG vs gegen.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import multiprocessing
import re
from pathlib import Path

import numpy as np

ROOT = Path("runs/lb_counterpress_screen")
SEEDS = list(range(11101, 11125))
HABITS = ("dribbler", "quick_counter", "through_ball")
GAPS = {"weaker": (0.5, 0.95), "equal": (0.95, 0.95)}
OURS = {"lbcp": 0.0, "lbcp_push": 10.0}
CONTROL = {"weaker": Path("runs/style_gap_screen/weaker"), "equal": Path("runs/style_habit_screen")}


def _run(job):
    seed, ours, theirs, gap = job
    left, right = GAPS[gap]
    from outfield import env as oe
    if not hasattr(oe.OutfieldEnv, "_init0"):
        oe.OutfieldEnv._init0 = oe.OutfieldEnv.__init__
        oe.OutfieldEnv._reset0 = oe.OutfieldEnv.reset

    def init(self, *a, config=None, **k):
        config = dict(config or {})
        config["left_team_difficulty"], config["right_team_difficulty"] = left, right
        oe.OutfieldEnv._init0(self, *a, config=config, **k)

    def reset(self, *a, **k):
        o = oe.OutfieldEnv._reset0(self, *a, **k)
        u = self._env.unwrapped
        u.set_marking("left", 2, 9)
        for s in (8, 9, 10):
            u.set_counter("left", s, 4.0)
            u.set_position_offset("left", s, defend=(15.0, 0.0))
        u.set_press("left", 3, 50.0, OURS[ours])
        u.set_press_window("left", 4.0)
        u.set_press_cover("left", 0.3)
        u.set_press_slide("left", False)
        for p in range(1, 11):
            u.set_on_ball_style("right", p, theirs)
        cfg = u._config
        assert (cfg["left_team_difficulty"], cfg["right_team_difficulty"]) == (left, right), "difficulty not applied"
        return o

    oe.OutfieldEnv.__init__ = init
    oe.OutfieldEnv.reset = reset
    from manager import engine_styles as es, high_line_check as h, low_block_test as t
    out = ROOT / gap
    name = f"{ours}-{theirs}"
    es.STYLES[name] = t.DEEP
    (out / "npz").mkdir(parents=True, exist_ok=True)
    es.play(name, seed, str(out / "npz"))
    h.OUT = out
    r = h.measure(name, seed)
    r.update({"ours": ours, "theirs": theirs, "gap": gap,
              "front_lead_m": t.front_lead(out / "npz" / f"m_{name}_{seed}.npz")})
    return r


def summarise():
    from manager.attack_zones import zones
    rows = {}
    for gap in GAPS:
        for folder in (ROOT / gap, CONTROL[gap]):
            f = folder / "matches.jsonl"
            if not f.exists():
                continue
            for l in f.read_text().splitlines():
                r = json.loads(l)
                if r["ours"] in ("lowblock", "gegen", *OURS) and r["theirs"] in HABITS:
                    npz = folder / "npz" / f"m_{r['ours']}-{r['theirs']}_{r['seed']}.npz"
                    if npz.exists():
                        z = zones(dict(np.load(npz)))
                        r.update({"reg_their3": z["reg2"], "shots": z["shots"], "poss": z["poss"]})
                    rows[(gap, r["ours"], r["theirs"], r["seed"])] = r
    M = [("reg_their3", "balls won in their third (MAIN)", 1), ("xg_against", "xG against (must not rise)", -1),
         ("xg_for", "xG for", 1), ("shots", "shots", 1), ("net", "net xG", 1), ("gd", "goal difference", 1),
         ("regains_their_half", "regains in their half", 1), ("line_height_def_m", "back line height, m", 0)]
    for r in rows.values():
        r["net"] = r["xg_for"] - r["xg_against"]

    def cell(gap, a, b, k, want):
        v = [rows[gap, a, h, s][k] - rows[gap, b, h, s][k] for h in HABITS for s in SEEDS
             if (gap, a, h, s) in rows and (gap, b, h, s) in rows and k in rows[gap, a, h, s] and k in rows[gap, b, h, s]]
        if len(v) < 2:
            return "n/a"
        v = np.asarray(v, float); m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        if want == 0:
            mk = ""
        elif abs(m) < 0.5 * se:
            mk = "⚪ "
        elif abs(m) > 2 * se:
            mk = "🟢 " if m * want > 0 else "🔴 "
        else:
            mk = "↗🟢? " if m * want > 0 else "↘🔴? "
        return f"{mk}{m:+.2f} ± {se:.2f} ({len(v)})"

    def lvl(gap, o, k):
        v = [r[k] for (g, oo, h, s), r in rows.items() if g == gap and oo == o and k in r]
        return f"{np.mean(v):.2f}" if v else "n/a"

    L = ["# Low block + short counter-press (SCREEN, spare seeds 11101-11124, counts nothing)", "",
         "Paired by seed and habit (dribbler, quick counter, through ball), mean ± SE over matches (n pairs).",
         "weaker = ours 0.5 v theirs 0.95; equal = 0.95 v 0.95. Controls: existing lowblock / gegen matches.", ""]
    for gap in GAPS:
        L += [f"## {gap}", "", "| measure | lowblock | gegen | lbcp | lbcp_push | lbcp − lowblock | lbcp_push − lowblock | lbcp − gegen | lbcp_push − gegen |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, lab, w in M:
            arrow = " (want ↑)" if w == 1 else " (want ↓)" if w == -1 else ""
            L.append(f"| {lab}{arrow} | {lvl(gap,'lowblock',k)} | {lvl(gap,'gegen',k)} | {lvl(gap,'lbcp',k)} | {lvl(gap,'lbcp_push',k)} | "
                     f"{cell(gap,'lbcp','lowblock',k,w)} | {cell(gap,'lbcp_push','lowblock',k,w)} | {cell(gap,'lbcp','gegen',k,w)} | {cell(gap,'lbcp_push','gegen',k,w)} |")
        L.append("")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    if not a.summary_only:
        done = set()
        for gap in GAPS:
            (ROOT / gap).mkdir(parents=True, exist_ok=True)
            f = ROOT / gap / "matches.jsonl"
            if f.exists():
                done |= {(json.loads(l)["seed"], json.loads(l)["ours"], json.loads(l)["theirs"], gap) for l in f.read_text().splitlines()}
        jobs = [(s, o, h, g) for g in GAPS for h in HABITS for s in a.seeds for o in OURS if (s, o, h, g) not in done]
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
            for r in pool.map(_run, jobs):
                with open(ROOT / r["gap"] / "matches.jsonl", "a") as f:
                    f.write(json.dumps(r) + "\n")
    s = summarise()
    (ROOT / "summary.md").write_text(s + "\n")
    print(s)


if __name__ == "__main__":
    main()
