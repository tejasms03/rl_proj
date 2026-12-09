"""SCREEN (spare seeds 11101-11124, equal strength 0.95 v 0.95, counts nothing), 2026-12-08:
per-player add-ons on top of a style, each against the habit that exposes that style's weak spot.

    PYTHONPATH=ops/local/engine_habit5:upstream:. nice -n 19 python -m manager.addon_screen --jobs 6

Weak spots (runs/style_habit_screen, 24 seeds each, points per match): lowblock − gegen −0.21 ± 0.32 vs
through_ball and −0.38 ± 0.33 vs dribbler; gegen − lowblock −0.42 ± 0.37 vs long_baller.
Arms (style + add-on vs habit; control = the base style's existing match on the same seed):
  lb_markwing  lowblock + full-backs mark their wingers (our 1 -> their 10, our 4 -> their 8;
               flanks checked from saved traces: both pairs on the same side)      vs through_ball
  lb_double    lowblock + midfielders 5, 6, 7 step out on their carrier within 8 m  vs dribbler
  gg_second    gegen + midfield sits deeper without the ball (6: -10 m, 5 and 7: -5 m) to win
               knock-downs                                                       vs long_baller
Named before the run: MAIN = xG against, add-on minus base (want ↓); also points, net xG; and a bite
measure per arm (does the add-on change what it should): marker-winger distance, press distance,
slot 6 depth when they have the ball.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

ROOT = Path("runs/addon_screen")
SEEDS = list(range(11101, 11125))
ARMS = {"lb_markwing": ("lowblock", "through_ball"), "lb_double": ("lowblock", "dribbler"),
        "gg_second": ("gegen", "long_baller")}
CONTROL = Path("runs/style_habit_screen")


def addon(core, arm):
    if arm == "lb_markwing":
        core.set_marking("left", 1, 10)
        core.set_marking("left", 4, 8)
    elif arm == "lb_double":
        for s in (5, 6, 7):
            core.set_step_out("left", s, 8.0)
    elif arm == "gg_second":
        core.set_position_offset("left", 6, defend=(-10.0, 0.0))
        for s in (5, 7):
            core.set_position_offset("left", s, defend=(-5.0, 0.0))


def _run(job):
    seed, arm = job
    base, habit = ARMS[arm]
    from outfield import env as oe
    from manager.style_registry import apply_style
    if not hasattr(oe.OutfieldEnv, "_reset0"):
        oe.OutfieldEnv._reset0 = oe.OutfieldEnv.reset

    def reset(self, *a, **k):
        o = oe.OutfieldEnv._reset0(self, *a, **k)
        core = self._env.unwrapped
        apply_style(core, base)
        addon(core, arm)
        for p in range(1, 11):
            core.set_on_ball_style("right", p, habit)
        return o

    oe.OutfieldEnv.reset = reset
    from manager import engine_styles as es, high_line_check as h
    name = f"{arm}-{habit}"
    es.STYLES[name] = {}
    (ROOT / "npz").mkdir(parents=True, exist_ok=True)
    es.play(name, seed, str(ROOT / "npz"))
    h.OUT = ROOT
    r = h.measure(name, seed)
    r.update({"arm": arm, "ours": arm, "theirs": habit, "base": base})
    return r


def bite(npz, arm):
    d = np.load(npz)
    them_ball = d["owned_team"] == 1
    L, R = d["left"], d["right"]
    if arm == "lb_markwing":
        dist = (np.linalg.norm(L[:, 1] - R[:, 10], axis=1) + np.linalg.norm(L[:, 4] - R[:, 8], axis=1)) / 2
        return "full-back to winger, m (want ↓)", float(dist[them_ball].mean() * 54.4)
    if arm == "gg_second":
        return "slot 6 x when they have the ball, m (want ↓)", float(L[them_ball, 6, 0].mean() * 54.4)
    return None, None


def summarise():
    rows = [json.loads(l) for l in (ROOT / "matches.jsonl").read_text().splitlines()]
    ctl = {(r["ours"], r["theirs"], r["seed"]): r for r in map(json.loads, (CONTROL / "matches.jsonl").read_text().splitlines())}
    pts = lambda g: 3 if g > 0 else 1 if g == 0 else 0
    L = ["# Add-on screen (SCREEN, spare seeds 11101-11124, equal strength, counts nothing)", "",
         "Add-on minus its base style on the same seed and habit, mean ± SE over matches (n).", "",
         "| arm (vs habit) | xG against (MAIN, want ↓) | points (want ↑) | net xG (want ↑) | xG for (want ↑) | press distance m (want ↓) | bite measure | bite: base → add-on |",
         "|---|---|---|---|---|---|---|---|"]

    def cell(v, want):
        v = np.asarray(v, float)
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        mk = "⚪ " if abs(m) < 0.5 * se else ("🟢 " if m * want > 0 else "🔴 ") if abs(m) > 2 * se else ("↗🟢? " if m * want > 0 else "↘🔴? ")
        return f"{mk}{m:+.2f} ± {se:.2f} ({len(v)})"

    for arm, (base, habit) in ARMS.items():
        pr = [(r, ctl[(base, habit, r["seed"])]) for r in rows if r["arm"] == arm and (base, habit, r["seed"]) in ctl]
        if len(pr) < 2:
            continue
        lab, bb, ba = None, [], []
        for r, c in pr:
            l1, a1 = bite(ROOT / "npz" / f"m_{arm}-{habit}_{r['seed']}.npz", arm)
            if l1:
                lab = l1
                ba.append(a1)
                bb.append(bite(CONTROL / "npz" / f"m_{base}-{habit}_{r['seed']}.npz", arm)[1])
        b = f"{np.mean(bb):.1f} → {np.mean(ba):.1f}" if lab else "see press distance"
        L.append(f"| {arm} ({habit}) | {cell([r['xg_against'] - c['xg_against'] for r, c in pr], -1)} | "
                 f"{cell([pts(r['gd']) - pts(c['gd']) for r, c in pr], 1)} | "
                 f"{cell([(r['xg_for'] - r['xg_against']) - (c['xg_for'] - c['xg_against']) for r, c in pr], 1)} | "
                 f"{cell([r['xg_for'] - c['xg_for'] for r, c in pr], 1)} | {cell([r['press_dist_m'] - c['press_dist_m'] for r, c in pr], -1)} | "
                 f"{lab or 'press distance'} | {b} |")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if not a.summary_only:
        f = ROOT / "matches.jsonl"
        done = {(json.loads(l)["seed"], json.loads(l)["arm"]) for l in f.read_text().splitlines()} if f.exists() else set()
        jobs = [(s, arm) for arm in ARMS for s in SEEDS if (s, arm) not in done]
        with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            for r in pool.map(_run, jobs):
                with open(f, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
    s = summarise()
    (ROOT / "summary.md").write_text(s + "\n")
    print(s)


if __name__ == "__main__":
    main()
