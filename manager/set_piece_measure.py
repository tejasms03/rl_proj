"""Piece D1 (brief §2.5): how much do our set pieces produce now, before any policy?

    PYTHONPATH=upstream:. python -m manager.set_piece_measure --seeds $(seq 14300 14339) --jobs 6 \\
        --out runs/set_piece_measure

Whole matches with `manager.policy_runner.run_match` and nothing handed over (the game's hard AI
both sides, 0.95), our side in each style (default, gegen, lowblock) on every seed, theirs on one
habit per seed in rotation (as manager.carrier_test). From each trace: every set piece (a run of
steps with game_mode 3 free kick, 4 corner, 6 penalty), the team that takes it (the next team on
the ball), where (ball x at its start), and the shots within 10 s of its start, with xG from the
project table (as manager.habit_check). Reported per match, mean ± SE over matches.

Stop rule (plan step 20, proposal): our xG from free kicks in their half below 0.05 per match ->
report it and skip D3-D4.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

STYLES = ("default", "gegen", "lowblock")
HABITS = ("short_passer", "long_baller", "dribbler", "quick_counter", "through_ball")
MODES = {3: "free_kick", 4: "corner", 6: "penalty"}
WINDOW = 100          # 10 s
MX, MY = 54.4, 83.6
STOP_XG = 0.05


def taker_team(d, t: int) -> int:
    """The team taking the set piece that starts at step t: the engine places its taker ~2.2 m
    from the ball and walks him in, so he is the player of either team nearest the ball then.
    (Not "the next team on the ball": after their free kicks that follow our possession in their
    half, mostly offsides, we often win the ball back first; that rule called them ours. Fixed
    2026-12-08 after the free-kick probe.)"""
    b = np.asarray(d["ball"][t][:2])
    dl = np.hypot(*((np.asarray(d["left"][t]) - b) * (MX, MY)).T).min()
    dr = np.hypot(*((np.asarray(d["right"][t]) - b) * (MX, MY)).T).min()
    return 0 if dl <= dr else 1


def set_pieces(d, table) -> list[dict]:
    mode, ot = np.asarray(d["game_mode"]), np.asarray(d["owned_team"])
    ball, shots = np.asarray(d["ball"]), np.asarray(d["shots"]).reshape(-1, 4)
    out, t = [], 0
    while t < len(mode):
        if mode[t] in MODES and (t == 0 or mode[t - 1] != mode[t]):
            taker = taker_team(d, t)
            x = float(ball[t, 0])
            xg = [0.0, 0.0]
            n = [0, 0]
            for step, owner, sx, sy in shots:
                if t <= step < t + WINDOW:
                    sign = 1.0 if owner == 0 else -1.0
                    xg[int(owner)] += float(table(sign * sx * MX, sign * sy * MY))
                    n[int(owner)] += 1
            # Distance from the ball to the goal the taker attacks (m).
            gx = 1.0 if taker == 0 else -1.0
            dist = float(np.hypot((gx - x) * MX, ball[t, 1] * MY))
            out.append({"step": t, "kind": MODES[int(mode[t])], "taker": taker, "x": x, "dist_m": dist,
                        "their_half": bool((x > 0) if taker == 0 else (x < 0)),
                        "xg_ours": xg[0], "xg_theirs": xg[1], "shots_ours": n[0], "shots_theirs": n[1]})
        t += 1
    return out


def _run(job):
    seed, style, out = job
    from manager.oracle_env import XG_TABLE
    from manager.policy_contract import DeferAI
    from manager.policy_runner import Never, run_match
    from value.xg import Table
    habit = HABITS[seed % len(HABITS)]
    r = run_match(DeferAI(), Never(), seed, style, habit, out, name=f"sp-{style}", shadow=False)
    d = dict(np.load(Path(out) / f"m_sp-{style}_{seed}.npz"))
    return {"seed": seed, "style": style, "habit": habit, "goals_for": r["goals_for"],
            "goals_against": r["goals_against"], "set_pieces": set_pieces(d, Table.load(XG_TABLE))}


def per_match(rows, kind, taker, their_half=None, key=None):
    """Per match: count (key None) or sum of `key` over the matching set pieces."""
    v = []
    for r in rows:
        sp = [s for s in r["set_pieces"] if s["kind"] == kind and s["taker"] == taker
              and (their_half is None or s["their_half"] == their_half)]
        v.append(len(sp) if key is None else sum(s[key] for s in sp))
    return np.array(v, float)


def ms(v):
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v)), len(v)


def fmt(v, digits=3):
    m, se, n = ms(v)
    return f"{m:.{digits}f} ± {se:.{digits}f} ({n})"


def summarise(rows) -> str:
    seeds = sorted({r["seed"] for r in rows})
    L = ["# D1: our set pieces now (game's hard AI both sides, nothing handed over)", "",
         f"Seeds {seeds[0]}-{seeds[-1]} ({len(seeds)}), each with our side default, gegen and lowblock; theirs "
         f"one habit per seed in rotation ({', '.join(HABITS)}). Per match, mean ± SE over matches (n). "
         "xG: shots within 10 s of the set piece starting, project table.", ""]
    L += ["| set piece (ours) | style | per match | our xG per match (10 s) | our shots per match | "
          "their xG per match (10 s) |", "|---|---|---|---|---|---|"]
    cases = [("free kick, their half", "free_kick", True), ("free kick, our half", "free_kick", False),
             ("corner", "corner", None), ("penalty", "penalty", None)]
    for label, kind, half in cases:
        for style in (*STYLES, "all"):
            rs = [r for r in rows if style == "all" or r["style"] == style]
            L.append(f"| {label} | {style} | {fmt(per_match(rs, kind, 0, half), 2)} | "
                     f"{fmt(per_match(rs, kind, 0, half, 'xg_ours'))} | "
                     f"{fmt(per_match(rs, kind, 0, half, 'shots_ours'), 2)} | "
                     f"{fmt(per_match(rs, kind, 0, half, 'xg_theirs'))} |")
    fk = [s for r in rows for s in r["set_pieces"] if s["kind"] == "free_kick" and s["taker"] == 0 and s["their_half"]]
    if fk:
        dist = np.array([s["dist_m"] for s in fk])
        shot = np.array([s["shots_ours"] > 0 for s in fk])
        L += ["", f"Our free kicks in their half: {len(fk)}; distance to goal median {np.median(dist):.0f} m; "
              f"{(dist < 30).mean():.0%} within 30 m. A shot within 10 s after {shot.mean():.0%} of them "
              f"({shot[dist < 30].mean() if (dist < 30).any() else float('nan'):.0%} of those within 30 m)."]
    xg_fk = per_match(rows, "free_kick", 0, True, "xg_ours")
    m, se, n = ms(xg_fk)
    verdict = "below" if m < STOP_XG else "above"
    L += ["", f"**Stop rule (plan step 20): our xG from free kicks in their half {m:.3f} ± {se:.3f} per match "
          f"(all styles, {n} matches): {verdict} {STOP_XG}.**"]
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", default="runs/set_piece_measure")
    p.add_argument("--remeasure", action="store_true", help="recompute every row from its saved npz")
    a = p.parse_args()
    out = Path(a.out)
    if a.remeasure:
        from manager.oracle_env import XG_TABLE
        from value.xg import Table
        table = Table.load(XG_TABLE)
        rows = [json.loads(l) for l in (out / "rows.jsonl").open()]
        for r in rows:
            r["set_pieces"] = set_pieces(dict(np.load(out / "npz" / f"m_sp-{r['style']}_{r['seed']}.npz")), table)
        (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "npz").mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    done = set()
    if rows_path.exists():
        done = {(json.loads(l)["seed"], json.loads(l)["style"]) for l in rows_path.open()}
    jobs = [(s, st, str(out / "npz")) for s in a.seeds for st in STYLES if (s, st) not in done]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as ex, rows_path.open("a") as f:
        for r in ex.map(_run, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
    rows = [json.loads(l) for l in rows_path.open()]
    rows = [r for r in rows if r["seed"] in set(a.seeds)]
    text = summarise(rows)
    (out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
