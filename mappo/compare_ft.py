"""Compare checkpoints (and the game's AI) in full 11 v 11 matches, paired by seed: goals, shots,
the zero-sum reward terms and the defence numbers (plan F1b-F5, 2026-12-06).

    python -m mappo.compare_ft --players ai runs/dagger/11v11_thr_s0/checkpoint.pt \\
        runs/11v11_ft/ft_A/checkpoint_u300.pt --matches 16
    python -m mappo.compare_ft --players runs/dagger/11v11_thr_s0/checkpoint.pt --right 0.3 0.6 0.95

Every player gets the same scene: 11_vs_11_stochastic, our side at 0.95, theirs at --right (one
column group per level), set pieces to the AI (paired_eval), the 11v11_ft preset's mask rules
(--rules to change). "ai" = the game's AI plays our whole team. Greedy unless --sampled. Seeds
come from dagger_eval.SEEDS[--seeds] + --offset, so different calls can use disjoint matches.
Differences are paired against the first player. Writes <out>/compare.json.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from mappo import dagger_eval as de
from mappo import defence_report as dr
from mappo import presets
from outfield.env import rewards as rw

DEFENCE = ("within5", "goal_side", "lane_blocked", "ends_won", "defending_share")


def zero_sum_totals(z: dict) -> dict:
    """A match's zero-sum counts (info["ball_stats"]["zero_sum"]) -> the count terms' team totals
    over our outfield players, plus the counts."""
    return {"holding": rw.HOLDING * (z["holding_us"] - z["holding_them"]),
            "pass_goal": rw.PASS_GOAL * (z["goal_passes_us"] - z["goal_passes_them"]),
            "grouping": rw.GROUPING * (z["grouped_us"] - z["grouped_them"]),
            "out_of_bounds": rw.OUT_OF_BOUNDS * (z["off_pitch_us"] - z["off_pitch_them"]),
            "recovery": rw.RECOVERY * (z.get("won_us", 0) - z.get("won_them", 0)),
            **z}


def mean_se(values) -> tuple[float, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


def episode_row(e: dict) -> dict:
    row = {"gd": e["gd"], "goals_for": e["goals_for"], "goals_against": e["goals_against"],
           "shots": e.get("shot_requests", 0) + e.get("ai_shot_choices", 0),
           "pass_strikes": e.get("pass_strikes", 0), "passes_completed": e.get("passes_completed", 0)}
    if "zs" in e:
        row.update(zero_sum_totals(e["zs"]))
    if "defence" in e:
        m = dr.episode_metrics(e)
        row.update({k: m[k] for k in DEFENCE})
    return row


def summarise(per: dict[str, list[dict]]) -> dict:
    """{name: [episode]} paired by seed -> per name: mean ± se of each column and, for every
    name after the first, the paired difference to the first."""
    rows = {name: [episode_row(e) for e in eps] for name, eps in per.items()}
    first = next(iter(rows))
    out = {}
    for name, rs in rows.items():
        keys = list(rs[0])
        out[name] = {"mean": {k: mean_se([r[k] for r in rs]) for k in keys}}
        if name != first:
            base = rows[first]
            out[name]["minus_first"] = {k: mean_se([r[k] - b[k] for r, b in zip(rs, base) if k in b])
                                        for k in ("gd", "goals_for", "goals_against")}
    return out


def play(path: str, cfg_base, seeds: list[int], right: float, rules: list[str], greedy: bool,
         n_envs: int, policy=None) -> list[dict]:
    cfg = copy.deepcopy(cfg_base)
    cfg.env.config["right_team_difficulty"] = right
    cfg.env.mask_rules = list(rules)
    cfg.env.set_pieces_ai = False             # paired_eval hands set pieces over itself
    hook = dr.DefenceHook()

    def step_hook(e, info, present, acts):
        hook(e, info, present, acts)
        e["zs"] = dict(info["ball_stats"]["zero_sum"])
    eps = de.paired_eval(cfg, seeds, policy, greedy=greedy, n_envs=n_envs, step_hook=step_hook)
    hook.finish(eps)
    return eps


def print_table(summary: dict, title: str) -> None:
    print(f"\n{title}")
    cols = ("gd", "goals_for", "goals_against", "shots", "holding", "pass_goal", "grouping",
            "out_of_bounds", "won_us", "won_them", *DEFENCE)
    print(f"{'player':38} {'GD - first':>14} " + " ".join(f"{c[:10]:>10}" for c in cols))
    for name, s in summary.items():
        d = s.get("minus_first", {}).get("gd")
        diff = f"{d[0]:+6.2f} ± {d[1]:4.2f}" if d else f"{'—':>14}"
        cells = " ".join(f"{s['mean'][c][0]:10.3f}" if c in s["mean"] else f"{'':>10}" for c in cols)
        print(f"{name[-38:]:38} {diff:>14} {cells}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", nargs="+", required=True, help="checkpoint.pt paths or 'ai'")
    ap.add_argument("--matches", type=int, default=16)
    ap.add_argument("--seeds", default="ft", choices=sorted(de.SEEDS))
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--right", type=float, nargs="+", default=[0.95], help="their difficulty level(s)")
    ap.add_argument("--rules", nargs="*", default=None, help="mask rules (default: the 11v11_ft preset's)")
    ap.add_argument("--sampled", action="store_true")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--out", default="runs/ppo_ft/compare")
    args = ap.parse_args()

    seeds = de.seed_list(args.seeds, args.offset + args.matches)[args.offset:]
    rules = presets.get("11v11_ft").env.mask_rules if args.rules is None else args.rules
    students = [p for p in args.players if p != "ai"]
    if not students:
        raise SystemExit("give at least one checkpoint (the AI player borrows its scene settings)")
    loaded = {p: de.load_runner(p, "cpu", scene="11v11") for p in students}
    cfg_base = loaded[students[0]][0]
    report = {"seeds": seeds, "rules": list(rules), "greedy": not args.sampled, "levels": {}}
    for right in args.right:
        per = {}
        for p in args.players:
            if p == "ai":
                per["ai"] = play(p, cfg_base, seeds, right, rules, True, args.envs)
            else:
                cfg, runner = loaded[p]
                per[p] = play(p, cfg, seeds, right, rules, not args.sampled, args.envs, runner.policy)
            print(f"right {right}: {p}: GD {np.mean([e['gd'] for e in per[p]]):+.2f}", flush=True)
        report["levels"][str(right)] = summarise(per)
        print_table(report["levels"][str(right)], f"their difficulty {right}, {len(seeds)} matches, "
                    f"{'sampled' if args.sampled else 'greedy'}, rules {list(rules)}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out / 'compare.json'}")


if __name__ == "__main__":
    main()
