"""Human-habit opponents, signature check (2026-12-08; scope: docs/levers/human_habits.md).

    PYTHONPATH=ops/local/engine_habit:upstream:. nice -n 19 python -m manager.habit_check \\
        --seeds $(seq 10731 10754) --jobs 6

Does the opponent (right side) play the habit? Its 10 outfield players get one on-ball style
(`set_on_ball_style`): none, short (`ball_player`), long (`long_baller`). Our side: default game AI.
Game AI 0.95 v 0.95, `11_vs_11_stochastic`, as manager/engine_styles.py. Measured on THEIR side
(manager.probe_report.side_metrics(d, 1)). Signature (proposal, Tejas's call): short = pass length
down AND possession up vs none; long = pass length up AND forward share up vs none; each > 2 SE.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/habit_check")
ARMS = {"none": None, "short": "ball_player", "long": "long_baller",   # v1 (lib_habit): pass type only
        "short2": "short_passer", "long2": "long_baller",               # v2 (lib_habit2): + target distance 0.2
        "short3": "short_passer", "long3": "long_baller"}               # v3 (lib_habit3, RL_HABIT_W=0.6)
KEYS = ("pass_len_m", "pass_forward_share", "possession", "passes", "shots_for", "xg_for",
        "xg_against")
WANT = {"pass_len_m": None, "pass_forward_share": None, "possession": None, "passes": None,
        "shots_for": None, "xg_for": None, "xg_against": None}


def _run(job):
    arm, seed = job
    from manager import engine_styles as es
    from outfield import env as oe
    style = ARMS[arm]
    if not hasattr(oe.OutfieldEnv, "_reset0"):
        oe.OutfieldEnv._reset0 = oe.OutfieldEnv.reset

    def reset(self, *a, **k):
        o = oe.OutfieldEnv._reset0(self, *a, **k)
        if style:
            for p in range(1, 11):
                self._env.unwrapped.set_on_ball_style("right", p, style)
        return o

    oe.OutfieldEnv.reset = reset
    es.STYLES[arm] = {}
    (OUT / "npz").mkdir(parents=True, exist_ok=True)
    es.play(arm, seed, str(OUT / "npz"))
    from manager.oracle_env import XG_TABLE
    from manager.probe_report import side_metrics
    from value.xg import MX, MY, Table
    d = dict(np.load(OUT / "npz" / f"m_{arm}_{seed}.npz"))
    m = side_metrics(d, 1)
    t = Table.load(XG_TABLE)
    xg = [0.0, 0.0]
    for _, owner, x, y in d["shots"]:
        sign = 1.0 if owner == 0 else -1.0
        xg[int(owner)] += float(t(sign * x * MX, sign * y * MY))
    r = {"arm": arm, "seed": seed, "xg_for": xg[1], "xg_against": xg[0]}   # THEIR side
    r.update({k: float(m[k]) for k in KEYS if k in m})
    return r


def summarise(rows):
    by = {}
    for r in rows:
        by.setdefault(r["seed"], {})[r["arm"]] = r
    L = [f"# Habit signature check ({len(by)} seeds; their side, arm minus none, paired by seed, mean ± SE over matches)", "",
         "| measure (their side) | none | " + " | ".join(f"{x} - none" for x in ARMS if x != "none") + " |",
         "|---|---|" + "---|" * (len(ARMS) - 1)]
    for k in KEYS:
        base = [s["none"][k] for s in by.values() if "none" in s and not np.isnan(s["none"][k])]
        cells = []
        for a in [x for x in ARMS if x != "none"]:
            dd = np.array([s[a][k] - s["none"][k] for s in by.values() if a in s and "none" in s
                           and not np.isnan(s[a][k]) and not np.isnan(s["none"][k])])
            if len(dd) < 2:
                cells.append("n/a")
                continue
            mu, se = dd.mean(), dd.std(ddof=1) / np.sqrt(len(dd))
            mark = "**" if abs(mu) > 2 * se else ""
            cells.append(f"{mark}{mu:+.3f} ± {se:.3f}{mark} ({len(dd)})")
        L.append(f"| {k} | {np.mean(base):.3f} | " + " | ".join(cells) + " |")
    L.append("\nBold: moved by more than 2 SE.")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10731, 10755)))
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "matches.jsonl"
    rows = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    done = {(r["arm"], r["seed"]) for r in rows}
    jobs = [(arm, s) for s in a.seeds for arm in a.arms if (arm, s) not in done]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            rows.append(r)
            with open(log, "a") as f:
                f.write(json.dumps(r) + "\n")
    s = summarise(rows)
    (OUT / "summary.md").write_text(s + "\n")
    print(s)


if __name__ == "__main__":
    main()
