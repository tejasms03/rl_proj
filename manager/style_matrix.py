"""Our tactic x opponent style: the rule-based team on both sides (2026-12-02).

    PYTHONPATH=. python -m manager.style_matrix --seeds $(seq 1 16) --jobs 8 --out runs/style_matrix
    PYTHONPATH=. python -m manager.style_matrix --summary runs/style_matrix

Each match: our team (left) on one preset, the opponent (right, our rule-based team through
TwoTeamEnv) on one preset, fixed for the whole match. Every ordered pair of the six presets,
including a preset against itself.

Built-in mirror check (the right side must play like the left): the diagonal (same preset both
sides) should be level, and cell (a, b) should be minus cell (b, a). Reported as the mean of
GD(a,b) + GD(b,a) over off-diagonal pairs, and the diagonal mean, each with SE.

Pass mark (pre-registered in the run folder): for at least one opponent style the best counter
beats another tactic by > 2 SE, and the best counter differs between opponent styles.
Shots are saved with the shooter's position (each side's own frame) for the xG table later.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

TACTICS = ("high_press", "low_block", "possession", "counter", "wing_play", "false_nine")


def play(ours: str, theirs: str, seed: int, scenario: str, dials: bool = False) -> dict:
    from grf_tools.matchstats import _is_shot
    from manager.scripted_team import FixedPlan, ScriptedTeam
    from outfield.env.two_team import TwoTeamEnv

    env = TwoTeamEnv(scenario, seed=seed, config={"ball_magnet": True},
                     left=dict(sampler=FixedPlan(ours)), right=dict(sampler=FixedPlan(theirs)))
    obs = env.reset(seed=seed)
    teams, info = (ScriptedTeam(dials=dials), ScriptedTeam(dials=dials)), (None, None)
    t0 = time.time()
    owned = [0, 0]
    shots = []  # [side, x, y] in raw units of the shooter's own frame
    owner, shot_open, steps = None, False, 0
    while True:
        a = [teams[k].act(env.sides[k], obs[k], info[k]) for k in (0, 1)]
        obs, _, term, trunc, info = env.step(*a)
        steps += 1
        raw = env.sides[0].raw_list[0]
        t = int(raw["ball_owned_team"])
        if t == -1:
            if owner is not None and not shot_open and _is_shot(raw, owner):
                shooter_raw = env.sides[owner].raw_list[0]
                last = shooter_raw["ball"]
                shots.append([owner, round(float(last[0]), 4), round(float(last[1]), 4)])
                shot_open = True
        else:
            shot_open, owner = False, t
            owned[t] += 1
        if term or trunc:
            break
    env.close()
    s = raw["score"]
    return {"ours": ours, "theirs": theirs, "seed": seed, "goals_for": int(s[0]),
            "goals_against": int(s[1]), "shots_for": sum(1 for x in shots if x[0] == 0),
            "shots_against": sum(1 for x in shots if x[0] == 1),
            "possession": owned[0] / max(1, sum(owned)), "shots": shots, "steps": steps,
            "secs": round(time.time() - t0, 1)}


def _run(job):
    return play(*job)


def _ms(x):
    x = np.asarray(x, float)
    return x.mean(), (x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan)


def summarize(rows) -> str:
    gd = {}
    for r in rows:
        gd.setdefault((r["ours"], r["theirs"]), {})[r["seed"]] = r["goals_for"] - r["goals_against"]
    cell = {k: _ms(list(v.values())) for k, v in gd.items()}
    out = ["Goal difference per match for OUR tactic (row) against THEIR style (column); "
           "⭐ = best counter to that style\n",
           "| ours \\ theirs | " + " | ".join(TACTICS) + " |", "|---|" + "---|" * len(TACTICS)]
    best = {}
    for b in TACTICS:
        ok = [a for a in TACTICS if (a, b) in cell]
        if ok:
            best[b] = max(ok, key=lambda a: cell[a, b][0])
    for a in TACTICS:
        cells = []
        for b in TACTICS:
            if (a, b) not in cell:
                cells.append("—")
                continue
            m, se = cell[a, b]
            cells.append(f"{m:+.2f} ± {se:.2f}{' ⭐' if best.get(b) == a else ''}")
        out.append(f"| {a} | " + " | ".join(cells) + " |")
    # mirror check
    diag = [v for a in TACTICS if (a, a) in gd for v in gd[a, a].values()]
    anti = []
    for a, b in itertools.combinations(TACTICS, 2):
        if (a, b) in gd and (b, a) in gd:
            anti += [gd[a, b][s] + gd[b, a][s] for s in gd[a, b] if s in gd[b, a]]
    out.append("")
    if diag:
        m, se = _ms(diag)
        out.append(f"Mirror check, same preset both sides: mean GD {m:+.2f} ± {se:.2f} (should be 0)")
    if anti:
        m, se = _ms(anti)
        out.append(f"Mirror check, GD(a,b) + GD(b,a): {m:+.2f} ± {se:.2f} (should be 0)")
    # best counter per style vs the others
    out.append("\n| their style | best counter | vs | gap | SE | > 2 SE |\n|---|---|---|---|---|---|")
    hits = []
    for b, a in best.items():
        for c in TACTICS:
            if c == a or (c, b) not in gd:
                continue
            seeds = [s for s in gd[a, b] if s in gd[c, b]]
            d = _ms([gd[a, b][s] - gd[c, b][s] for s in seeds])  # paired by seed
            ok = d[0] > 2 * d[1]
            hits += [(b, a, c)] if ok else []
            out.append(f"| {b} | {a} | {c} | {d[0]:+.2f} | {d[1]:.2f} | {'🟢' if ok else '🔴'} |")
    differs = len(set(best.values())) > 1
    out.append(f"\nBest counter per style: {best}. Pairs over 2 SE: {len(hits)}. Pass mark (a > 2 SE "
               f"counter exists and the best counter differs between styles): "
               f"**{'PASS' if hits and differs else 'FAIL'}**")
    return "\n".join(out)


def crossval(rows) -> str:
    """Split-half check: pick the counter per style and the best fixed tactic on odd seeds, score
    on even seeds, and the other way round; each seed is scored once (by the half it wasn't
    picked on). d = mean over styles of GD(counter) - GD(best fixed), paired by seed."""
    gd = {(r["ours"], r["theirs"], r["seed"]): r["goals_for"] - r["goals_against"] for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    styles = sorted({r["theirs"] for r in rows})
    ours = sorted({r["ours"] for r in rows})
    d = []
    for pick in (0, 1):
        A = [s for s in seeds if s % 2 == pick]
        B = [s for s in seeds if s % 2 != pick]
        mean = lambda a, b, S: np.mean([gd[a, b, s] for s in S if (a, b, s) in gd])  # noqa: E731
        counter = {b: max(ours, key=lambda a: mean(a, b, A)) for b in styles}
        fixed = max(ours, key=lambda a: np.mean([mean(a, b, A) for b in styles]))
        for s in B:
            if all((counter[b], b, s) in gd and (fixed, b, s) in gd for b in styles):
                d.append(np.mean([gd[counter[b], b, s] - gd[fixed, b, s] for b in styles]))
    m, se = _ms(d)
    return (f"Cross-validated gain of a counter-per-style table over the best fixed tactic: "
            f"{m:+.3f} ± {se:.3f} goals per match ({m / se:.1f} SE, {len(d)} seeds) "
            f"{'🟢' if m > 2 * se else '🔴'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 17)))
    p.add_argument("--ours", nargs="+", default=list(TACTICS))
    p.add_argument("--theirs", nargs="+", default=list(TACTICS))
    p.add_argument("--scenario", default="11_vs_11_stochastic")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", default="runs/style_matrix")
    p.add_argument("--summary", default=None, help="only print the summary of an existing run")
    p.add_argument("--dials", action="store_true", help="dial-shaped rule-based team (2026-12-03)")
    args = p.parse_args()
    if args.summary:
        rows = [json.loads(line) for line in open(Path(args.summary) / "matches.jsonl")]
        print(summarize(rows))
        print(crossval(rows))
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    if (out / "matches.jsonl").exists():
        done = {(r["ours"], r["theirs"], r["seed"]) for r in
                (json.loads(line) for line in open(out / "matches.jsonl"))}
    jobs = [(a, b, s, args.scenario, args.dials) for s in args.seeds for a in args.ours for b in args.theirs
            if (a, b, s) not in done]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(args.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            print(json.dumps(r), flush=True)
            with open(out / "matches.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
    rows = [json.loads(line) for line in open(out / "matches.jsonl")]
    table = summarize(rows) + "\n\n" + crossval(rows)
    (out / "summary.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
