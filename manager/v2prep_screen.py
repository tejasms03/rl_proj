"""SCREEN (spare seeds 11101-11124, counts nothing), 2026-12-09: the fixes that can still make manager v2.

    PYTHONPATH=ops/local/engine_habit8:upstream:. nice -n 19 python -m manager.v2prep_screen --jobs 6

Every arm and its control run fresh on engine_habit8 (crosser v4 + double-team v2), paired by seed.
Rule (Tejas, 2026-12-09, the same one that put second balls into gegenpress; written before the extended run).
Each add-on / variant against its base style, every habit (all 6, with crosser v4) x gap (equal, weaker):
- no 🔴 beyond 2 SE on points or net xG in any cell -> it becomes part of its style for good;
- 🔴 somewhere -> it becomes a manager add-on, called only where it is 🟢 (points, net xG or xG against),
  with a situation card (score / time / strength where its edge pays, and what it costs; estimates);
- no 🟢 anywhere -> not in v2.
Safeguard (proposal): each arm has ~36 chances at a 🟢, ~1 by luck, so 🟢 cells are re-run on 24 fresh spare
seeds (11125-11148, `--confirm`); a manager add-on needs its cell 🟢 again.

A. crosser: gegen2 (= gegen + second balls, already agreed for v2) minus gegen vs the crosser, the one
   habit its no-harm screen did not have; plus gegen2 vs lowblock_cp vs the crosser (descriptive).
B. double2 (double-team v2: only the closest midfielder steps out, only with a team-mate goal-side of the
   carrier; engine RL_STEPOUT_COVER): lb_double2 minus lowblock.
D. markwing (full-backs mark their wingers): lb_markwing minus lowblock (screen 1: worse vs through balls).
C. trap (low block's attack gap): lb_trap = low block + the front three press only when the ball is in their
   third (set_press(3, 75, 0), no window), minus lowblock_cp; if it passes it replaces lowblock_cp in v2.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

ROOT = Path("runs/v2prep_screen")
SEEDS = list(range(11101, 11125))
GAPS = {"equal": (0.95, 0.95), "weaker": (0.5, 0.95)}
HABITS = ("short_passer", "long_baller", "dribbler", "quick_counter", "through_ball", "crosser")
JOBS = ([("A", s, a, "crosser", g) for a in ("gg_second", "lowblock_cp", "gegen") for g in GAPS for s in SEEDS]
        + [("B", s, a, h, g) for a in ("lb_double2", "lowblock") for h in HABITS for g in GAPS for s in SEEDS]
        + [("C", s, a, h, g) for a in ("lb_trap", "lowblock_cp") for h in HABITS for g in GAPS for s in SEEDS]
        + [("D", s, "lb_markwing", h, g) for h in HABITS for g in GAPS for s in SEEDS])
SEEDS2 = list(range(11125, 11149))  # confirmation seeds


def setup(core, arm):
    from manager.style_registry import apply_style
    from manager.addon_screen import addon
    if arm == "gg_second":
        apply_style(core, "gegen"); addon(core, "gg_second")
    elif arm in ("lowblock_cp", "lowblock", "gegen"):
        apply_style(core, arm)
    elif arm == "lb_markwing":
        apply_style(core, "lowblock"); addon(core, "lb_markwing")
    elif arm == "lb_double2":
        apply_style(core, "lowblock"); addon(core, "lb_double")
    elif arm == "lb_trap":
        apply_style(core, "lowblock")
        core.set_press("left", 3, 75.0, 0.0)
        core.set_press_window("left", 0.0)
        core.set_press_cover("left", 0.3)
        core.set_press_slide("left", False)


def _run(job):
    part, seed, arm, habit, gap = job
    left, right = GAPS[gap]
    from outfield import env as oe
    if not hasattr(oe.OutfieldEnv, "_init0"):
        oe.OutfieldEnv._init0, oe.OutfieldEnv._reset0 = oe.OutfieldEnv.__init__, oe.OutfieldEnv.reset

    def init(self, *a, config=None, **k):
        config = dict(config or {}); config["left_team_difficulty"], config["right_team_difficulty"] = left, right
        oe.OutfieldEnv._init0(self, *a, config=config, **k)

    def reset(self, *a, **k):
        o = oe.OutfieldEnv._reset0(self, *a, **k)
        core = self._env.unwrapped
        assert (core._config["left_team_difficulty"], core._config["right_team_difficulty"]) == (left, right)
        setup(core, arm)
        for p in range(1, 11):
            core.set_on_ball_style("right", p, habit)
        return o

    oe.OutfieldEnv.__init__, oe.OutfieldEnv.reset = init, reset
    from manager import engine_styles as es, high_line_check as h
    out = ROOT / part / gap
    name = f"{arm}-{habit}"
    es.STYLES[name] = {}
    (out / "npz").mkdir(parents=True, exist_ok=True)
    es.play(name, seed, str(out / "npz"))
    h.OUT = out
    r = h.measure(name, seed)
    r.update({"part": part, "ours": arm, "theirs": habit, "gap": gap})
    return r


def summarise():
    import numpy as np
    rows = {}
    for f in ROOT.glob("[ABCD]/*/matches.jsonl"):
        for l in f.read_text().splitlines():
            r = json.loads(l); rows[(r["part"], r["ours"], r["theirs"], r["gap"], r["seed"])] = r
            if r["part"] == "B" and r["ours"] == "lowblock":
                rows[("D", "lowblock", r["theirs"], r["gap"], r["seed"])] = r

    pts = lambda g: 3 if g > 0 else 1 if g == 0 else 0

    def cell(v, want):
        v = np.asarray(v, float)
        if len(v) < 2:
            return "n/a"
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        mk = "⚪ " if abs(m) < 0.5 * se else ("🟢 " if m * want > 0 else "🔴 ") if abs(m) > 2 * se else ("↗🟢? " if m * want > 0 else "↘🔴? ")
        return f"{mk}{m:+.2f} ± {se:.2f} ({len(v)})"

    L = ["# v2 prep screen (SCREEN, spare seeds 11101-11124, counts nothing; rules in manager/v2prep_screen.py)", "",
         "Arm minus control, paired by seed, mean ± SE over matches (n).", "",
         "| part | arm − control | their habit | gap | points (want ↑) | xG against (want ↓) | net xG (want ↑) | xG for (want ↑) | regains in their half (want ↑) |",
         "|---|---|---|---|---|---|---|---|---|"]
    comps = [("A", "gg_second", "gegen", ("crosser",), tuple(GAPS)),
             ("A", "lowblock_cp", "gg_second", ("crosser",), tuple(GAPS)),
             ("B", "lb_double2", "lowblock", HABITS + ("all",), tuple(GAPS)),
             ("C", "lb_trap", "lowblock_cp", HABITS + ("all",), tuple(GAPS)),
             ("D", "lb_markwing", "lowblock", HABITS + ("all",), tuple(GAPS))]
    for part, a, c, habits, gaps in comps:
        for g in gaps:
            for hb in habits:
                hs = HABITS if hb == "all" else (hb,)
                pr = [(rows[(part, a, x, g, s)], rows[(part, c, x, g, s)]) for x in hs for s in SEEDS
                      if (part, a, x, g, s) in rows and (part, c, x, g, s) in rows]
                L.append(f"| {part} | {a} − {c} | {hb} | {g} | {cell([pts(p['gd']) - pts(q['gd']) for p, q in pr], 1)} | "
                         f"{cell([p['xg_against'] - q['xg_against'] for p, q in pr], -1)} | "
                         f"{cell([(p['xg_for'] - p['xg_against']) - (q['xg_for'] - q['xg_against']) for p, q in pr], 1)} | "
                         f"{cell([p['xg_for'] - q['xg_for'] for p, q in pr], 1)} | "
                         f"{cell([p['regains_their_half'] - q['regains_their_half'] for p, q in pr], 1)} |")
    return "\n".join(L)


CONTROL = {"gg_second": "gegen", "lb_double2": "lowblock", "lb_trap": "lowblock_cp", "lb_markwing": "lowblock"}
PART = {"gg_second": "A", "lb_double2": "B", "lb_trap": "C", "lb_markwing": "D"}


def green_cells():
    """(arm, habit, gap) cells that are 🟢 beyond 2 SE on points, net xG or xG against on SEEDS."""
    import numpy as np
    rows = {}
    for f in ROOT.glob("[ABCD]/*/matches.jsonl"):
        for l in f.read_text().splitlines():
            r = json.loads(l); rows[(r["ours"], r["theirs"], r["gap"], r["seed"])] = r
    pts = lambda g: 3 if g > 0 else 1 if g == 0 else 0
    out = []
    for arm, ctl in CONTROL.items():
        for h in HABITS:
            for g in GAPS:
                pr = [(rows[(arm, h, g, s)], rows[(ctl, h, g, s)]) for s in SEEDS if (arm, h, g, s) in rows and (ctl, h, g, s) in rows]
                if len(pr) < 10:
                    continue
                for name, f, want in (("points", lambda p, q: pts(p["gd"]) - pts(q["gd"]), 1),
                                      ("net xG", lambda p, q: (p["xg_for"] - p["xg_against"]) - (q["xg_for"] - q["xg_against"]), 1),
                                      ("xG against", lambda p, q: p["xg_against"] - q["xg_against"], -1)):
                    v = np.array([f(p, q) for p, q in pr]); m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
                    if m * want > 2 * se:
                        out.append((arm, h, g, name))
    return out


def confirm_summary():
    import numpy as np
    pts = lambda g: 3 if g > 0 else 1 if g == 0 else 0
    rows = {}
    for f in ROOT.glob("K*/*/matches.jsonl"):
        for l in f.read_text().splitlines():
            r = json.loads(l); rows[(r["ours"], r["theirs"], r["gap"], r["seed"])] = r
    L = ["# Confirmation of every 🟢 cell on fresh spare seeds 11125-11148 (SCREEN, counts nothing)", "",
         "| arm − base | their habit | gap | measure 🟢 in the first screen | points (want ↑) | net xG (want ↑) | xG against (want ↓) | confirmed? |",
         "|---|---|---|---|---|---|---|---|"]
    for arm, h, g, name in green_cells():
        ctl = CONTROL[arm]
        pr = [(rows[(arm, h, g, s)], rows[(ctl, h, g, s)]) for s in SEEDS2 if (arm, h, g, s) in rows and (ctl, h, g, s) in rows]
        if len(pr) < 2:
            L.append(f"| {arm} − {ctl} | {h} | {g} | {name} | n/a | n/a | n/a | not run |"); continue
        res = {}
        for nm, f, want in (("points", lambda p, q: pts(p["gd"]) - pts(q["gd"]), 1),
                            ("net xG", lambda p, q: (p["xg_for"] - p["xg_against"]) - (q["xg_for"] - q["xg_against"]), 1),
                            ("xG against", lambda p, q: p["xg_against"] - q["xg_against"], -1)):
            v = np.array([f(p, q) for p, q in pr]); m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            mk = "⚪ " if abs(m) < 0.5 * se else ("🟢 " if m * want > 0 else "🔴 ") if abs(m) > 2 * se else ("↗🟢? " if m * want > 0 else "↘🔴? ")
            res[nm] = (f"{mk}{m:+.2f} ± {se:.2f} ({len(v)})", m * want > 2 * se)
        L.append(f"| {arm} − {ctl} | {h} | {g} | {name} | {res['points'][0]} | {res['net xG'][0]} | {res['xG against'][0]} | "
                 f"{'YES' if res[name][1] else 'no'} |")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--jobs", type=int, default=6); p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    if a.confirm:
        cells = sorted({(arm, h, g) for arm, h, g, _ in green_cells()})
        jobs = [("K" + PART[arm], s, x, h, g) for arm, h, g in cells for x in (arm, CONTROL[arm]) for s in SEEDS2]
        done = set()
        for f in ROOT.glob("K*/*/matches.jsonl"):
            done |= {(r["part"], r["seed"], r["ours"], r["theirs"], r["gap"]) for r in map(json.loads, f.read_text().splitlines())}
        jobs = [j for j in jobs if j not in done]
        print(f"confirming {len(cells)} cells, {len(jobs)} matches to play", flush=True)
        with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            for r in pool.map(_run, jobs):
                d = ROOT / r["part"] / r["gap"]; d.mkdir(parents=True, exist_ok=True)
                with open(d / "matches.jsonl", "a") as fh:
                    fh.write(json.dumps(r) + "\n")
        s = confirm_summary(); (ROOT / "confirm.md").write_text(s + "\n"); print(s)
        return
    done = set()
    for f in ROOT.glob("[ABCD]/*/matches.jsonl"):
        done |= {(r["part"], r["seed"], r["ours"], r["theirs"], r["gap"]) for r in map(json.loads, f.read_text().splitlines())}
    jobs = [j for j in JOBS if j not in done]
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        for r in pool.map(_run, jobs):
            d = ROOT / r["part"] / r["gap"]; d.mkdir(parents=True, exist_ok=True)
            with open(d / "matches.jsonl", "a") as fh:
                fh.write(json.dumps(r) + "\n")
    s = summarise(); (ROOT / "summary.md").write_text(s + "\n"); print(s)


if __name__ == "__main__":
    main()
