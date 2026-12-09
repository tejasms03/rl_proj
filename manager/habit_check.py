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
        "short3": "short_passer", "long3": "long_baller",               # v3 (lib_habit3, RL_HABIT_W=0.6)
        # habits v1 (2026-12-08, lib_habit4): weights RL_HABIT_W5..8 or the engine defaults
        "dribbler": "dribbler", "crosser": "crosser", "quick": "quick_counter", "through": "through_ball",
        # v2 (lib_habit5): box target / runner no longer dropped by the tactical filter; weight 0.6
        "crosser2": "crosser", "through2": "through_ball",
        "crosser3": "crosser", "crosser4": "crosser"}  # v3 (lib_habit6): hard rule, wide in the final third -> cross to a box mate
KEYS = ("pass_len_m", "pass_forward_share", "possession", "passes", "shots_for", "xg_for",
        "xg_against", "carry_m", "carry_per_spell_m", "passes_per_spell", "crosses", "quick_fwd_share", "through_passes")
# Signatures of the v1 habits (proposal, Tejas's call), arm minus none, > 2 SE:
#   dribbler: carry_per_spell_m up and passes_per_spell down; crosser: crosses up;
#   quick: quick_fwd_share up; through: through_passes up.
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
    r.update(habit_measures(d))
    return r


def habit_measures(d, side=1):
    """Signature measures for the v1 habits, team `side`, in its own frame (x = m from own goal).
    carry_m: ball metres moved while one of theirs keeps it (same owner on consecutive steps);
    passes_per_spell; crosses: passes from wide in the final third (|y| > 14, x > 73.8) to the box
    (x > 92.3, |y| < 20); quick_fwd_share: forward share (> 2 m) of passes within 5 s of an open-play
    regain; through_passes: passes received beyond the other side's last outfield player."""
    from manager.probe_report import frame, spells
    ball = frame(d["ball"][:, :2], side)
    them = frame(d["right"] if side == 0 else d["left"], side)   # the defending side, same frame
    ot, op, gm = d["owned_team"], d["owned_player"], d["game_mode"]
    carry = 0.0
    for t in range(len(ot) - 1):
        if ot[t] == side and ot[t + 1] == side and op[t] == op[t + 1] >= 0:
            carry += float(np.linalg.norm(ball[t + 1] - ball[t]))
    sp = [s for s in spells(d["mem_team"]) if s[0] == side]
    regain_t = []
    last = -1
    for t in range(len(ot)):
        if gm[t] != 0:
            last = -1
            continue
        if ot[t] == side and last == 1 - side:
            regain_t.append(t)
        if ot[t] in (0, 1):
            last = ot[t]
    own = [(t, ot[t], op[t]) for t in range(len(ot)) if ot[t] >= 0]
    n, crosses, through, qf = 0, 0, 0, []
    for (t1, a1, p1), (t2, a2, p2) in zip(own, own[1:]):
        if not (a1 == a2 == side and p1 != p2 and t2 - t1 < 40):
            continue
        n += 1
        b1, b2 = ball[t1], ball[t2]
        if abs(b1[1]) > 14 and b1[0] > 73.8 and b2[0] > 92.3 and abs(b2[1]) < 20:
            crosses += 1
        if b2[0] > them[t1, 1:, 0].max():
            through += 1
        if any(0 <= t1 - r < 50 for r in regain_t):
            qf.append(b2[0] - b1[0] > 2.0)
    return {"carry_m": carry, "carry_per_spell_m": carry / max(1, len(sp)), "passes_per_spell": n / max(1, len(sp)), "crosses": float(crosses),
            "quick_fwd_share": float(np.mean(qf)) if qf else float("nan"),
            "through_passes": float(through)}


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
    for r in rows:   # rows from before the v1 habits: add their measures from the saved traces
        if "carry_per_spell_m" not in r:
            r.update(habit_measures(dict(np.load(OUT / "npz" / f"m_{r['arm']}_{r['seed']}.npz"))))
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
