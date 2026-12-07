"""A run's training log (metrics.jsonl) in bins of updates, every number with an error bar
(2026-12-07, for the report).

    python -m mappo.train_summary runs/11v11_ft/ft_A --bin 100 [--start 106] [--scene 11_vs_11_stochastic]

Per bin: the matches finished in it and, over them, goal difference, goals for / against, ball
wins, won-back share and pressed share (mean ± SE); over the bin's updates, kl_ref, approx KL,
clip fraction, explained variance and the head entropies (mean ± SE). Bins start at --start
(e.g. the actor's release) with the warm-up as its own first bin.

The log keeps per-update means, not single matches (in matches all 8 games end on the same
update), so the per-match variance is estimated from the per-update means: s^2 = sum n_i (v_i -
m)^2 / (K - 1) over the K updates with n_i matches each, and SE = s / sqrt(sum n_i). Mixed runs (env.scenarios) are summarised on
--scene's episodes (default: the full matches), drill outcomes listed separately.
Writes <run>/train_summary.csv next to the log.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

MATCH = "11_vs_11_stochastic"
PER_UPDATE = ("kl_ref_value", "approx_kl", "clip_frac", "explained_variance", "entropy_move",
              "entropy_speed", "entropy_ball", "entropy_ball_kickable", "entropy_defend")


def episode_view(row: dict, scene: str) -> dict | None:
    """The row's episode summary for `scene` (mixed runs log it under by_scene)."""
    if "by_scene" in row:
        return row["by_scene"].get(scene)
    return row if row.get("episodes") else None


def weighted_mean_se(values, weights) -> tuple[float, float]:
    v, w = np.asarray(values, float), np.asarray(weights, float)
    ok = np.isfinite(v) & (w > 0)
    v, w = v[ok], w[ok]
    if not len(v):
        return float("nan"), float("nan")
    m = float(np.sum(w * v) / w.sum())
    if len(v) < 2:
        return m, float("nan")
    # v_i is a mean of w_i matches, Var(v_i) = s^2 / w_i: s^2 = sum w_i (v_i - m)^2 / (K - 1)
    var = float(np.sum(w * (v - m) ** 2) / (len(v) - 1))
    return m, float(np.sqrt(var / w.sum()))


def mean_se(values) -> tuple[float, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")


def summarise_bin(rows: list[dict], scene: str) -> dict:
    eps = [(r, v) for r in rows if (v := episode_view(r, scene)) and v.get("episodes")]
    w = [v["episodes"] for _, v in eps]
    out = {"updates": len(rows), "matches": int(sum(w))}

    def match(f):
        return weighted_mean_se([f(v) for _, v in eps], w)
    if eps:
        out["gd"] = match(lambda v: v.get("goal_diff", np.nan))
        out["goals_for"] = match(lambda v: v["terms"].get("goals_for", np.nan))
        out["goals_against"] = match(lambda v: v["terms"].get("goals_against", np.nan))
        zs = lambda v, k: v.get("zero_sum", {}).get(k, np.nan)  # noqa: E731
        out["won_us"] = match(lambda v: zs(v, "won_us"))
        out["won_back_share"] = match(lambda v: zs(v, "won_us") / zs(v, "their_possessions")
                                      if zs(v, "their_possessions") else np.nan)
        out["pressed_share"] = match(lambda v: zs(v, "pressed_steps") / zs(v, "their_carrier_steps")
                                     if zs(v, "their_carrier_steps") else np.nan)
        out["holding_us"] = match(lambda v: zs(v, "holding_us"))
    for k in PER_UPDATE:
        out[k] = mean_se([r.get(k, np.nan) for r in rows])
    return out


def drill_outcomes(rows: list[dict]) -> dict:
    """Share of drill episodes per outcome over the bin (mixed runs)."""
    tot, n = {}, 0
    for r in rows:
        for sc, v in r.get("by_scene", {}).items():
            if sc == MATCH or not v.get("episodes"):
                continue
            n += v["episodes"]
            for o, share in v.get("outcomes", {}).items():
                tot[o] = tot.get(o, 0.0) + share * v["episodes"]
    return {o: c / n for o, c in tot.items()} if n else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run folder with metrics.jsonl")
    ap.add_argument("--bin", type=int, default=100)
    ap.add_argument("--start", type=int, default=1, help="first actor update (warm-up before it)")
    ap.add_argument("--scene", default=MATCH)
    args = ap.parse_args()
    run = Path(args.run)
    rows = [json.loads(line) for line in open(run / "metrics.jsonl")]
    last = rows[-1]["update"]
    bins = ([(1, args.start - 1)] if args.start > 1 else []) + \
        [(a, min(a + args.bin - 1, last)) for a in range(args.start, last + 1, args.bin)]
    table = []
    cols = ("gd", "goals_for", "goals_against", "won_back_share", "pressed_share", "kl_ref_value",
            "clip_frac", "approx_kl", "explained_variance", "entropy_defend")
    print(f"{run}  ({args.scene}; mean ± SE)")
    print(f"{'updates':>11} {'mt':>4} " + " ".join(f"{c[:14]:>17}" for c in cols))
    for a, b in bins:
        part = [r for r in rows if a <= r["update"] <= b]
        s = summarise_bin(part, args.scene)
        s["from"], s["to"] = a, b
        s["drill_outcomes"] = drill_outcomes(part)
        table.append(s)
        cells = " ".join(f"{s[c][0]:8.3f} ± {s[c][1]:6.3f}" if c in s else f"{'':>17}" for c in cols)
        print(f"{a:>5}-{b:<5} {s['matches']:>4} {cells}")
        if s["drill_outcomes"]:
            print("       drill: " + "  ".join(f"{o} {p:.2f}" for o, p in sorted(s["drill_outcomes"].items())))
    with open(run / "train_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = [k for k in table[0] if isinstance(table[0][k], tuple)]
        w.writerow(["from", "to", "updates", "matches"] + [f"{k}{s}" for k in keys for s in ("", "_se")])
        for s in table:
            w.writerow([s["from"], s["to"], s["updates"], s["matches"]] +
                       [x for k in keys for x in s.get(k, (np.nan, np.nan))])
    print(f"wrote {run / 'train_summary.csv'}")


if __name__ == "__main__":
    main()
