"""Sweep + 1v1 rush test, both arms on one machine (2026-12-08, for Bernard's machine).

Same rule as manager/sweep.py (imported, not copied). Plays, for every style in STYLES and seed in
SEEDS (8001-8032), three arms: "off" keeper v3 alone, "rule" v3 + sweep + rush, "engine" the game's
own AI keeper every step (its built-in 1v1 come-out; the engine-side alternative to our rule). All
arms on the same machine, so the pairing doesn't depend on two machines playing a seed identically.

  PYTHONPATH=upstream:. python -m manager.sweep_full play --jobs <cores>   # resumes
  PYTHONPATH=upstream:. python -m manager.sweep_full report
  PYTHONPATH=upstream:. python -m manager.sweep_full sealed --jobs <cores> # only if Q2 passes
"""
import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

from manager.sweep import NAMES, SEEDS, STYLES, SweepEnv, _play

ARMS = ("off", "rule", "engine")


def arm(r):
    return "engine" if r.get("engine") else ("rule" if r["rush"] else "off")


def _play_engine(seed, style):
    """The game's AI plays our keeper every step (slot 0 added to the adapter's AI slots)."""
    env = SweepEnv(seed=seed, sweep=False)
    env.env.adapter.ai_slots.add(0)
    env.reset(seed=seed)
    k = NAMES.index(style)
    while True:
        _, _, term, trunc, _ = env.step({"tactic": np.array([k])})
        if term or trunc:
            break
    s = [int(x) for x in env.raw["score"]]
    behind = [x for x in env.shots_against if x["goal_side"] <= 1]
    return {"seed": seed, "style": style, "sweep": False, "rush": False, "engine": True, "score": s,
            "gd": s[0] - s[1], "against": s[1], "shots_against": len(env.shots_against),
            "behind_shots": len(behind), "behind_goals": sum(x["goal"] for x in behind),
            "sweeps": 0, "sweep_steps": 0, "rushes": 0}


def _job(j):
    seed, style, a = j
    if a == "engine":
        return _play_engine(seed, style)
    on = a == "rule"
    return _play((seed, style, on, on))

OUT = Path("runs/sweep_full")
SEALED = list(range(8101, 8133))


def _arms(seeds):
    return [(s, st, a) for st in STYLES for s in seeds for a in ARMS]


def play(jobs, seeds=SEEDS, name="matches.jsonl"):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / name
    done = set()
    if f.exists():
        done = {(r["seed"], r["style"], arm(r)) for r in map(json.loads, f.read_text().splitlines())}
    todo = [j for j in _arms(seeds) if j not in done]
    print(f"{len(todo)} matches to play", flush=True)
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(jobs, mp_context=ctx) as pool:
        for i, fut in enumerate(concurrent.futures.as_completed([pool.submit(_job, j) for j in todo]), 1):
            with open(f, "a") as fh:
                fh.write(json.dumps(fut.result()) + "\n")
            if i % 16 == 0:
                print(f"{i}/{len(todo)}", flush=True)


def _ms(d):
    d = np.asarray(d, float)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def report(name="matches.jsonl", out="summary.md"):
    rows = {(r["seed"], r["style"], arm(r)): r for r in map(json.loads, open(OUT / name))}
    seeds = sorted({k[0] for k in rows})
    L = [f"# Keeper v3 alone vs v3 + sweep/rush rule vs the engine's own keeper, paired seeds "
         f"{seeds[0]}-{seeds[-1]} (one machine)", "",
         "| our style | n | GD off | GD rule | GD engine | against: rule - off | against: engine - off | "
         "against: engine - rule | behind goals: rule - off | behind goals: engine - off | sweeps | rushes | "
         "GD vs compact (rule) | GD vs compact (engine) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    verdict = {a: {"help": [], "harm": [], "beats": []} for a in ("rule", "engine")}
    f = lambda m, se: f"{m:+.2f} ± {se:.2f}"
    for st in STYLES:
        ss = [s for s in seeds if all((s, st, a) in rows for a in ARMS)]
        if len(ss) < 2:
            continue
        R = {a: [rows[(s, st, a)] for s in ss] for a in ARMS}
        cells = {}
        for a in ("rule", "engine"):
            m, se = _ms([x["against"] - y["against"] for x, y in zip(R[a], R["off"])])
            cells[("ag", a)] = f(m, se)
            if m < -2 * se:
                verdict[a]["help"].append(st)
            if m > 2 * se:
                verdict[a]["harm"].append(st)
            cells[("bg", a)] = f(*_ms([x["behind_goals"] - y["behind_goals"] for x, y in zip(R[a], R["off"])]))
            cs = [s for s in ss if (s, "compact", a) in rows]
            cells[("vc", a)] = "-"
            if st != "compact" and len(cs) > 1:
                g, gse = _ms([rows[(s, st, a)]["gd"] - rows[(s, "compact", a)]["gd"] for s in cs])
                cells[("vc", a)] = f(g, gse)
                if g > 2 * gse:
                    verdict[a]["beats"].append(st)
        er = f(*_ms([x["against"] - y["against"] for x, y in zip(R["engine"], R["rule"])]))
        L.append(f"| {st} | {len(ss)} | " + " | ".join(f"{np.mean([r['gd'] for r in R[a]]):+.2f}" for a in ARMS) +
                 f" | {cells[('ag', 'rule')]} | {cells[('ag', 'engine')]} | {er} | {cells[('bg', 'rule')]} | "
                 f"{cells[('bg', 'engine')]} | {np.mean([r['sweeps'] for r in R['rule']]):.2f} | "
                 f"{np.mean([r['rushes'] for r in R['rule']]):.2f} | {cells[('vc', 'rule')]} | {cells[('vc', 'engine')]} |")
    L.append("")
    for a, q in (("rule", "Q1/Q2 (our rule)"), ("engine", "Q3/Q4 (engine keeper)")):
        v = verdict[a]
        L += [f"{q}: fewer goals against than v3 alone by > 2 SE: {v['help'] or 'none'}; "
              f"more by > 2 SE: {v['harm'] or 'none'} -> {'PASS' if v['help'] and not v['harm'] else 'FAIL'}",
              f"{q}: beats compact by > 2 SE: {v['beats'] or 'none'} -> {'PASS, run sealed' if v['beats'] else 'FAIL'}"]
    (OUT / out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("play", "report", "sealed", "sealed_report"))
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.phase == "play":
        play(a.jobs)
    if a.phase in ("play", "report"):
        report()
    if a.phase == "sealed":
        play(a.jobs, SEALED, "sealed.jsonl")
    if a.phase in ("sealed", "sealed_report"):
        report("sealed.jsonl", "sealed_summary.md")


if __name__ == "__main__":
    main()
