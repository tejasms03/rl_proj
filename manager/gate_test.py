"""Gate test (frozen 3-day plan, step 3, 2026-12-07): does switching style by score state beat
playing compact all match, on the manager's team (game AI outfield 0.95, keeper v3)?

    PYTHONPATH=upstream:. python -m manager.gate_test main --jobs 8     # seeds 1-64, 19 policies
    PYTHONPATH=upstream:. python -m manager.gate_test sealed --jobs 8   # seeds 65-128, 2 policies
    PYTHONPATH=upstream:. python -m manager.gate_test report

Policies: "compact" (all match), and rule S->X for each score state S (leading / level / losing,
from the score at each decision) and each style X other than compact: play X while in state S,
compact otherwise. The opponent's style comes from the match seed (manager.ai_env), so every
policy meets the same opponent on the same seed.

Pass mark: runs/gate/PREREGISTERED.md (frozen and hashed before the first match).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/gate")
STATES = ("leading", "level", "losing")
MAIN = list(range(1, 65))
SEALED = list(range(65, 129))


def names():
    from manager.ai_env import NAMES
    return NAMES


def state_of(env) -> str:
    s = env.raw["score"]
    d = int(s[0]) - int(s[1])
    return "leading" if d > 0 else "losing" if d < 0 else "level"


class Rule:
    """picks: {state: style name}; states not listed play compact."""

    def __init__(self, picks: dict):
        self.picks = picks
        self.N = names()

    def __call__(self, env) -> int:
        return self.N.index(self.picks.get(state_of(env), "compact"))


def policy_key(picks: dict) -> str:
    if not any(v != "compact" for v in picks.values()):
        return "compact"
    return ",".join(f"{s}>{picks[s]}" for s in STATES if picks.get(s, "compact") != "compact")


def _run(job):
    seed, picks = job
    from manager.ai_env import play_fixed
    r = play_fixed(seed, Rule(picks))
    r["policy"] = policy_key(picks)
    r["picks"] = picks
    r.pop("styles")
    return r


def done_keys():
    f = OUT / "matches.jsonl"
    if not f.exists():
        return set()
    return {(r["policy"], r["seed"]) for r in map(json.loads, f.read_text().splitlines())}


def play(jobs, n):
    done = done_keys()
    todo = [j for j in jobs if (policy_key(j[1]), j[0]) not in done]
    print(f"{len(todo)} matches to play ({len(jobs) - len(todo)} already done)", flush=True)
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(n, mp_context=ctx) as pool:
        futs = [pool.submit(_run, j) for j in todo]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = fut.result()
            with open(OUT / "matches.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
            if i % 25 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}", flush=True)


def main_jobs():
    jobs = [(s, {}) for s in MAIN]
    for st in STATES:
        for x in names():
            if x != "compact":
                jobs += [(s, {st: x}) for s in MAIN]
    return jobs


def load():
    rows = [json.loads(l) for l in (OUT / "matches.jsonl").read_text().splitlines()]
    gd = {}
    for r in rows:
        gd[(r["policy"], r["seed"])] = r["gd"]
    return gd


def gain(gd, key, seeds):
    d = np.array([gd[(key, s)] - gd[("compact", s)] for s in seeds])
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), len(d)


def pick(gd, seeds):
    """Best style per state on these seeds (compact if no style beats it)."""
    out = {}
    for st in STATES:
        best, best_g = "compact", 0.0
        for x in names():
            if x == "compact":
                continue
            g = gain(gd, policy_key({st: x}), seeds)[0]
            if g > best_g:
                best, best_g = x, g
        out[st] = best
    return out


def report():
    gd = load()
    L = ["# Gate test: result", "",
         "Pass mark: `PREREGISTERED.md` (SHA-256 in `frozen.sha256`, written before any match).",
         "GD = our goals - theirs; gains are paired by seed vs compact all match, mean ± SE over matches.", "",
         "## Main seeds 1-64: gain of each single-state rule vs compact", "",
         "| style | " + " | ".join(STATES) + " |", "|---|" + "---|" * len(STATES)]
    for x in names():
        if x == "compact":
            continue
        cells = []
        for st in STATES:
            m, se, n = gain(gd, policy_key({st: x}), MAIN)
            cells.append(f"{m:+.2f} ± {se:.2f}")
        L.append(f"| {x} | " + " | ".join(cells) + " |")
    base = np.array([gd[("compact", s)] for s in MAIN])
    L += ["", f"compact all match, GD {base.mean():+.2f} ± {base.std(ddof=1) / np.sqrt(len(base)):.2f} (n = {len(base)})", ""]
    even, odd = MAIN[1::2], MAIN[0::2]
    L.append("## Cross-fitted (picked on one half, scored on the other; per state, diagnostic)")
    for a, b, lab in ((even, odd, "even -> odd"), (odd, even, "odd -> even")):
        p = pick(gd, a)
        parts = []
        for st in STATES:
            if p[st] == "compact":
                parts.append(f"{st}: compact (0)")
            else:
                m, se, _ = gain(gd, policy_key({st: p[st]}), b)
                parts.append(f"{st}: {p[st]} {m:+.2f} ± {se:.2f}")
        L.append(f"- {lab}: " + "; ".join(parts))
    final = pick(gd, MAIN)
    key = policy_key(final)
    L += ["", f"## Confirmed rule (picked on all main seeds): {key}", ""]
    if key == "compact":
        L.append("No style beats compact in any state on the main seeds: the rule is compact. **FAIL 🔴** (gain 0 by construction).")
    elif all((key, s) in gd for s in SEALED) and all(("compact", s) in gd for s in SEALED):
        m, se, n = gain(gd, key, SEALED)
        ok = m > 2 * se
        L.append(f"Sealed seeds 65-128: gain {m:+.3f} ± {se:.3f} (n = {n}): **{'PASS 🟢' if ok else 'FAIL 🔴'}** (pass: > 2 SE)")
    else:
        L.append("Sealed seeds not played yet: run `sealed`.")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return final


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("main", "sealed", "report"))
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.phase == "main":
        play(main_jobs(), a.jobs)
    elif a.phase == "sealed":
        final = pick(load(), MAIN)
        print("confirmed rule:", policy_key(final))
        jobs = [(s, {}) for s in SEALED]
        if policy_key(final) != "compact":
            jobs += [(s, final) for s in SEALED]
        play(jobs, a.jobs)
    report()


if __name__ == "__main__":
    main()
