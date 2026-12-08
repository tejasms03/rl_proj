"""High-line lever screen (2026-12-08): can the team stand high WITHOUT stretching?

    PYTHONPATH=ops/local/engine_highline:upstream:. nice -n 19 python -m manager.high_line_check \\
        --seeds $(seq 10701 10724) --jobs 5

Why: the only high setting so far (`position_*_ownhalf_factor` 0.15 / 0.25, called "deep" in
manager/engine_styles.py) stretched the team to 46 m and lost -3.1 goals vs default
(docs/DECISIONS.md 2026-12-03). Engine cause (teamAIcontroller.cpp, CalculateSituation): the back
line is capped at the offside-trap line `deepestDanger`, which is never higher than
`startDistance` = 30-50 m from our own goal and drops 20-30 m behind the ball (`offsetX`), while the
formation centre moves up with the ownhalf factor. So the front goes up, the back stays: stretch.
Lever `set_high_line(side, hold_m, fallback, length_m)`: back line may hold up to hold_m from goal,
the drop-back is scaled by fallback, the formation span is capped at length_m.

Game AI vs game AI, both 0.95, `11_vs_11_stochastic`, engine keepers, as manager/engine_styles.py
(the left side gets the arm). Measures from manager.probe_report.side_metrics plus xG per side
from value/xg_table.json. Screen on spare seeds: picks a setting, counts nothing.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/high_line_screen")
UP = {"position_defense_ownhalf_factor": 0.30, "position_offense_ownhalf_factor": 0.35}
ARMS = {                                    # tactics, set_high_line(hold_m, fallback, length_m)
    "default": ({}, None),
    "stretch": ({"position_defense_ownhalf_factor": 0.15, "position_offense_ownhalf_factor": 0.25}, None),
    "up_only": (UP, None),
    "hl_hold": (UP, (60.0, 0.5, 0.0)),
    "hl_len35": (UP, (60.0, 0.5, 35.0)),
    "hl_len28": (UP, (65.0, 0.25, 28.0)),
    "hl_len22": (UP, (65.0, 0.25, 22.0)),
    "hl_len28_press": (UP, (65.0, 0.25, 28.0)),
    "hl_len22_press": (UP, (65.0, 0.25, 22.0)),
    "hl22p_release": (UP, (65.0, 0.25, 22.0)),   # lib_hl2: line released when ball within 35 m of our goal
    "hl22p_rel2": (UP, (65.0, 0.25, 22.0)),      # lib_hl3: + formation height back to upstream there
    "rel2_p4": (UP, (65.0, 0.25, 22.0)),         # lib_hl3, press 4 hunters, 50 m
    "rel2_p3l65": (UP, (65.0, 0.25, 22.0)),      # lib_hl3, press 3 hunters, 65 m
    "rel2_p4l65": (UP, (65.0, 0.25, 22.0)),      # lib_hl3, press 4 hunters, 65 m
    "rel2_slide": (UP, (65.0, 0.25, 22.0)),      # lib_hl3, press 3 hunters, 50 m, slides ON
}
SLIDE_ON = {"rel2_slide"}
PRESS_ARGS = {"rel2_p4": (4, 50.0, 10.0), "rel2_p3l65": (3, 65.0, 10.0), "rel2_p4l65": (4, 65.0, 10.0)}
# press as manager/slotfix_matches.py arm "press": set_press(3, 50, 10), cover 0.3, no slides
PRESS = {"hl_len28_press", "hl_len22_press", "hl22p_release", "hl22p_rel2", *PRESS_ARGS}
KEYS = ("won_back_10s", "regains_their_half", "line_height_def_m", "team_length_def_m", "regain_x_m", "press_dist_m", "xg_for",
        "xg_against", "gd", "shots_for", "possession")


def _run(job):
    arm, seed = job
    from manager import engine_styles as es
    from outfield import env as oe
    tactics, hl = ARMS[arm]
    if not hasattr(oe.OutfieldEnv, "_reset0"):
        oe.OutfieldEnv._reset0 = oe.OutfieldEnv.reset

    def reset(self, *a, **k):
        o = oe.OutfieldEnv._reset0(self, *a, **k)
        u = self._env.unwrapped
        if hl:
            u.set_high_line("left", *hl)
        if arm in PRESS:
            u.set_press("left", *PRESS_ARGS.get(arm, (3, 50.0, 10.0)))
            u.set_press_cover("left", 0.3)
            u.set_press_slide("left", arm in SLIDE_ON)
        return o

    oe.OutfieldEnv.reset = reset
    es.STYLES[arm] = tactics
    (OUT / "npz").mkdir(parents=True, exist_ok=True)
    es.play(arm, seed, str(OUT / "npz"))
    return measure(arm, seed)


def measure(arm, seed):
    from manager.oracle_env import XG_TABLE
    from manager.probe_report import side_metrics
    from value.xg import MX, MY, Table
    d = dict(np.load(OUT / "npz" / f"m_{arm}_{seed}.npz"))
    m = side_metrics(d, 0)
    t = Table.load(XG_TABLE)
    xg = [0.0, 0.0]
    for _, owner, x, y in d["shots"]:
        sign = 1.0 if owner == 0 else -1.0
        xg[int(owner)] += float(t(sign * x * MX, sign * y * MY))
    r = {"arm": arm, "seed": seed, "xg_for": xg[0], "xg_against": xg[1],
         "gd": m["goals_for"] - m["goals_against"]}
    r.update({k: float(m[k]) for k in KEYS if k in m})
    r.update(press_measures(d))
    return r


def press_measures(d):
    """From the owner series (loose ball ignored, open play only): of the times they win the ball
    from us, the share we win back within 10 s (100 steps); and our regains in their half."""
    from manager.probe_report import frame
    ot, mode = d["owned_team"], d["game_mode"]
    ball = frame(d["ball"][:, :2], 0)
    last, lost_at, back, lost, their_half = -1, None, 0, 0, 0
    for t, o in enumerate(ot):
        if mode[t] != 0:
            lost_at = None
        if o < 0:
            continue
        if last == 0 and o == 1 and mode[t] == 0:
            lost += 1
            lost_at = t
        elif last == 1 and o == 0:
            if lost_at is not None and t - lost_at <= 100:
                back += 1
            if ball[t, 0] > 52.5:
                their_half += 1
            lost_at = None
        last = o
    return {"won_back_10s": back / lost if lost else float("nan"), "regains_their_half": float(their_half)}


def summarise(rows):
    by = {}
    for r in rows:
        by.setdefault(r["seed"], {})[r["arm"]] = r
    want = {"won_back_10s": "↑", "regains_their_half": "↑", "line_height_def_m": "↑", "team_length_def_m": "↓", "regain_x_m": "↑", "press_dist_m": "↓",
            "xg_for": "↑", "xg_against": "↓", "gd": "↑", "shots_for": "↑", "possession": "↑"}
    L = [f"# High-line screen ({len(by)} seeds, game AI 0.95 v 0.95; arm minus default, paired by seed, mean ± SE over matches)", "",
         "| measure (want) | default | " + " | ".join(a for a in ARMS if a != "default") + " |",
         "|---|---|" + "---|" * (len(ARMS) - 1)]
    for k in KEYS:
        base = [s["default"][k] for s in by.values() if "default" in s and not np.isnan(s["default"][k])]
        cells = []
        for a in ARMS:
            if a == "default":
                continue
            dd = np.array([s[a][k] - s["default"][k] for s in by.values() if a in s and "default" in s
                           and not np.isnan(s[a][k]) and not np.isnan(s["default"][k])])
            if len(dd) < 2:
                cells.append("n/a")
                continue
            mu, se = dd.mean(), dd.std(ddof=1) / np.sqrt(len(dd))
            good = (mu > 0) == (want[k] == "↑")
            c = "⚪" if abs(mu) < 0.5 * se else ("🟢" if good else "🔴") if abs(mu) > 2 * se else ("↗🟢?" if good else "↘🔴?")
            cells.append(f"{c} {mu:+.2f} ± {se:.2f} ({len(dd)})")
        L.append(f"| {k} ({want[k]}) | {np.mean(base):.2f} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10701, 10725)))
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--remeasure", action="store_true", help="recompute every row from its saved npz")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "matches.jsonl"
    rows = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    if a.remeasure:
        rows = [{**r, **measure(r["arm"], r["seed"])} for r in rows]
        log.write_text("".join(json.dumps(r) + "\n" for r in rows))
        s = summarise(rows)
        (OUT / "summary.md").write_text(s + "\n")
        print(s)
        return
    done = {(r["arm"], r["seed"]) for r in rows}
    jobs = [(arm, s) for s in a.seeds for arm in a.arms if (arm, s) not in done]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            rows.append(r)
            with open(log, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{len(rows)} of {len(a.seeds) * len(a.arms)} matches done: {r['arm']} seed {r['seed']}", flush=True)
    s = summarise(rows)
    (OUT / "summary.md").write_text(s + "\n")
    print(s)


if __name__ == "__main__":
    main()
