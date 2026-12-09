"""Piece B, step 2: what the engine's own counter-press does (brief §2.3, plan "engine baseline").

Whole matches, our side gegenpress, the hunters deferring to the game's AI (DeferAI), against
each working on-ball habit. Per match: counter-press windows, the share won back within 10 s,
won back by a hunter, median time to win it back, fouls, and how the windows end. Mean ± SE over
matches. Also saves an engine snapshot at the start of every window (--snapshots) so the same
"just lost it" moments can be replayed and trained on later.

    PYTHONPATH=upstream:. python -m manager.hunter_baseline --seeds 13101 5 --out runs/hunters/baseline

Seeds: 13001-13999 are Rodrigo's (docs/policies/REPORT.md). Log each use there before running.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

HABITS = ("short_passer", "long_baller", "dribbler", "quick_counter")


def harvest(seed: int, theirs: str, out: Path, ours: str = "gegen") -> int:
    """Snapshots at each counter-press trigger of one match played by the AI alone (the same
    match as run_match with DeferAI: that arm is inert). Saved as one pickle per match."""
    from manager.policy_runner import CounterPress, match_config, setup_ours, setup_theirs
    from outfield.env import OutfieldEnv

    env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_slots=range(1, 11),
                      ai_on_ball=False, config=match_config(ours, True))
    obs = env.reset(seed=seed)
    u = env._env.unwrapped
    setup_ours(u, ours)
    setup_theirs(u, theirs)
    idle = {h: np.zeros(11, int) for h in obs["masks"]}
    idle["power"] = np.zeros(11)
    trig, snaps, slots, opened, step = CounterPress(), [], (), 0, 0
    while True:
        obs, _, term, trunc, _ = env.step(idle)
        raw = env.raw_list[0]
        step += 1
        if term or trunc:
            break
        if slots:
            if trig.end(obs, raw, step - opened):
                slots = ()
        else:
            new = trig.start(obs, raw)
            if new:
                slots, opened = tuple(new), step
                snaps.append({"seed": seed, "ours": ours, "theirs": theirs, "step": step,
                              "slots": slots, "ball": [float(x) for x in raw["ball"][:2]],
                              "state": env.get_state()})
    env.close()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"snaps_{ours}_{theirs}_{seed}.pkl", "wb") as f:
        pickle.dump(snaps, f)
    return len(snaps)


def one(seed: int, theirs: str, out: Path) -> dict:
    from manager.policy_contract import DeferAI
    from manager.policy_runner import END_REASONS, WINDOW_COLUMNS, CounterPress, run_match, window_measures

    r = run_match(DeferAI(), CounterPress(), seed, "gegen", theirs, out / "npz")
    d = dict(np.load(out / "npz" / f"m_{r['name']}_{seed}.npz"))
    m = window_measures(d)
    w = np.asarray(d["windows"]).reshape(-1, len(WINDOW_COLUMNS))
    w = w[w[:, 5] != END_REASONS.index("match_end")]
    for k in ("won_back", "foul", "time", "play_stopped"):
        m["end_" + k] = float((w[:, 5] == END_REASONS.index(k)).mean()) if len(w) else float("nan")
    # where the window started: their half (x > 0) or ours, in our frame
    bx = np.asarray(d["ball"])[np.clip(w[:, 0] - 1, 0, None), 0] if len(w) else np.zeros(0)
    m["start_their_half"] = float((bx > 0).mean()) if len(w) else float("nan")
    m.update(seed=seed, theirs=theirs, goals_for=r["goals_for"], goals_against=r["goals_against"])
    return m


def mean_se(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"), len(v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs=2, metavar=("FIRST", "PER_HABIT"), default=[13101, 5])
    p.add_argument("--out", default="runs/hunters/baseline")
    p.add_argument("--habits", nargs="*", default=list(HABITS))
    p.add_argument("--snapshots", action="store_true", help="also save a snapshot at every trigger")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    first, n = a.seeds
    rows, seed = [], first
    for theirs in a.habits:
        for _ in range(n):
            m = one(seed, theirs, out)
            if a.snapshots:
                m["snapshots"] = harvest(seed, theirs, out / "snaps")
            rows.append(m)
            print("seed %d %-13s | ventanas %3d | recuperado %.2f | por un hunter %.2f | mediana %.1f s | falta %.2f | tiempo %.2f | paro %.2f"
                  % (seed, theirs, m["windows"], m["won_back"], m["won_by_hunter"], m["median_s_to_win"],
                     m["end_foul"], m["end_time"], m["end_play_stopped"]), flush=True)
            seed += 1
    json.dump(rows, open(out / "rows.json", "w"), indent=1)
    cols = (("windows", "Windows per match"), ("won_back", "Won back within 10 s (want ↑)"),
            ("won_by_hunter", "Won back by a hunter (want ↑)"), ("median_s_to_win", "Median s to win it back (want ↓)"),
            ("end_foul", "Ended by a foul (want ↓)"), ("foul_ours", "Foul of ours (want ↓)"),
            ("end_time", "Not won in 10 s (want ↓)"), ("end_play_stopped", "Play stopped"),
            ("start_their_half", "Started in their half"))
    lines = ["# Hunters: engine baseline (DeferAI, our side gegenpress)", "",
             f"Seeds {first}-{seed - 1}, {n} matches per habit. Mean ± SE over matches.", "",
             "| Opponent habit | n | " + " | ".join(c[1] for c in cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for theirs in a.habits + ["all"]:
        sel = [r for r in rows if theirs in ("all", r["theirs"])]
        cells = []
        for k, _ in cols:
            mu, se, _n = mean_se([r[k] for r in sel])
            cells.append("%.2f ± %.2f" % (mu, se))
        lines.append("| %s | %d | %s |" % (theirs, len(sel), " | ".join(cells)))
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text)
    print("\n" + text)
    print("guardado en", out / "summary.md")


if __name__ == "__main__":
    main()
