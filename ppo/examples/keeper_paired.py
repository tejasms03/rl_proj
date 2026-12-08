"""Paired comparison of two keepers from an eval_keeper log, with error bars (2026-12-06).

    PYTHONPATH=upstream:. python -m ppo.examples.eval_keeper --scenario 11_vs_11_stochastic \\
        --keepers models/keeper_v3.pt models/keeper_trialC_u260.pt --episodes 1 \\
        --seeds $(seq 1001 1100) --jobs 8 \\
        --config '{"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}' | tee keeper_final.log
    python -m ppo.examples.keeper_paired keeper_final.log keeper_v3.pt keeper_trialC_u260.pt

eval_keeper prints totals only; it also prints one "done:" line per keeper and seed. This pairs
the two keepers by seed (same matches) and reports:
  goals conceded per match, B - A: mean ± SE over seeds (the steadier number);
  save %, B - A: bootstrap over seeds, 95% interval (few shots on target per match).
A keeper wins if the goals difference is beyond 2 SE or the save % interval excludes 0.
"""
import ast
import re
import sys

import numpy as np

LINE = re.compile(r"\s*done: (\S+) seed (\d+): (\{.*\})")


def load(path):
    d = {}
    for line in open(path):
        m = LINE.match(line)
        if m:
            d.setdefault(int(m[2]), {})[m[1].split("/")[-1]] = ast.literal_eval(m[3])
    return d


def compare(d, a, b, boot=2000):
    seeds = sorted(k for k in d if a in d[k] and b in d[k])
    g = np.array([d[k][b].get("goal", 0) - d[k][a].get("goal", 0) for k in seeds], float)
    sv = lambda k, x: (d[k][x].get("save", 0), d[k][x].get("save", 0) + d[k][x].get("goal", 0))
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(boot):
        idx = rng.choice(seeds, len(seeds))
        pa = sum(sv(k, a)[0] for k in idx) / max(1, sum(sv(k, a)[1] for k in idx))
        pb = sum(sv(k, b)[0] for k in idx) / max(1, sum(sv(k, b)[1] for k in idx))
        diffs.append(pb - pa)
    se = g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else float("nan")
    return {"n": len(seeds), "goals_diff": float(g.mean()), "goals_se": float(se),
            "save_diff": float(np.mean(diffs)), "save_lo": float(np.percentile(diffs, 2.5)),
            "save_hi": float(np.percentile(diffs, 97.5))}


def main():
    path, a, b = sys.argv[1:4]
    r = compare(load(path), a, b)
    print(f"{r['n']} matches paired by seed")
    print(f"goals conceded per match, {b} - {a}: {r['goals_diff']:+.3f} ± {r['goals_se']:.3f}"
          f" ({'beyond' if abs(r['goals_diff']) > 2 * r['goals_se'] else 'within'} 2 SE)")
    print(f"save %, {b} - {a}: {r['save_diff']:+.3f}, 95% interval {r['save_lo']:+.3f} to {r['save_hi']:+.3f}"
          f" ({'excludes' if r['save_lo'] > 0 or r['save_hi'] < 0 else 'includes'} 0)")


if __name__ == "__main__":
    main()
