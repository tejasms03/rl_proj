"""Does the best tactic depend on the opponent's style, for a team that already plays well? (2026-12-06)

The game AI plays both sides at difficulty 0.95 (equal player stats); each side gets one engine
team-tactics style for the whole match (engine patch 2026-12-03, left/right_team_tactics).
Pre-registered in runs/style_counter/hypothesis.md (frozen by SHA-256 before the main run).

    PYTHONPATH=upstream:. nice -n 19 python -m manager.style_counter main   --jobs 6
    PYTHONPATH=upstream:. nice -n 19 python -m manager.style_counter sealed --jobs 6
    PYTHONPATH=upstream:. python -m manager.style_counter report

main    all 7 x 7 (left style, right style) pairs on seeds 1-16 (784 matches)
sealed  only the pairs the main run's picks need, on seeds 17-32 (picks computed by code)
report  the 7 x 7 table, mirror checks, shape checks, cross-fitted and sealed counter gain

One line per match in runs/style_counter/matches.jsonl; reruns skip matches already there.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

OUT = Path("runs/style_counter")
MAIN_SEEDS = list(range(1, 17))
SEALED_SEEDS = list(range(17, 33))
STYLES = {
    "default": {},
    "deep_block": {"position_defense_ownhalf_factor": 0.95, "position_defense_depth_factor": 0.45},
    "compact": {"position_defense_ownhalf_factor": 0.85, "position_offense_ownhalf_factor": 0.85},
    "narrow": {"position_defense_width_factor": 0.45, "position_offense_width_factor": 0.5},
    "wide": {"position_defense_width_factor": 1.0, "position_offense_width_factor": 1.0},
    "press_low": {"press_scale": 0.6},
    "press_high": {"press_scale": 1.6},
}
NAMES = list(STYLES)
MX, MY = 54.4, 83.6


def play(left: str, right: str, seed: int) -> dict:
    from outfield.env import OutfieldEnv
    cfg = {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}
    if STYLES[left]:
        cfg["left_team_tactics"] = STYLES[left]
    if STYLES[right]:
        cfg["right_team_tactics"] = STYLES[right]
    t0 = time.time()
    env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_slots=range(1, 11), config=cfg)
    obs = env.reset(seed=seed)
    owned, width = [], {0: [], 1: []}
    height = {0: [], 1: []}
    while True:
        a = {h: np.zeros(11, int) for h in obs["masks"]}
        a["power"] = np.zeros(11)
        obs, _, term, trunc, _ = env.step(a)
        r = env.raw_list[0]
        t = int(r["ball_owned_team"])
        owned.append(t)
        if t in (0, 1) and int(r["game_mode"]) == 0:
            d = 1 - t                                    # the defending side
            xy = np.asarray(r["left_team" if d == 0 else "right_team"])[1:, :2]
            width[d].append((xy[:, 1].max() - xy[:, 1].min()) * MY)
            x = xy[:, 0] * MX * (1 if d == 0 else -1) + MX   # metres from own goal line
            height[d].append(float(np.mean(x)))
        if term or trunc:
            break
    s = [int(v) for v in r["score"]]
    env.close()
    owned = np.asarray(owned)
    return {"left": left, "right": right, "seed": seed, "goals_left": s[0], "goals_right": s[1],
            "gd": s[0] - s[1], "possession_left": float((owned == 0).sum() / max(1, (owned >= 0).sum())),
            "def_width_left": float(np.mean(width[0])), "def_width_right": float(np.mean(width[1])),
            "def_height_left": float(np.mean(height[0])), "def_height_right": float(np.mean(height[1])),
            "secs": round(time.time() - t0, 1)}


def _run(job):
    return play(*job)


def load(path=OUT / "matches.jsonl"):
    return [json.loads(x) for x in open(path)] if Path(path).exists() else []


def gd_table(rows, seeds):
    """G[a, b, k]: GD for left style a vs right style b on seeds[k] (nan if missing)."""
    G = np.full((len(NAMES), len(NAMES), len(seeds)), np.nan)
    idx = {s: k for k, s in enumerate(seeds)}
    for r in rows:
        if r["seed"] in idx:
            G[NAMES.index(r["left"]), NAMES.index(r["right"]), idx[r["seed"]]] = r["gd"]
    return G


def picks(G):
    """From G [a, b, k]: counter pick per opponent b, and the best fixed style."""
    M = np.nanmean(G, axis=2)
    counter = [int(np.argmax(M[:, b])) for b in range(len(NAMES))]
    fixed = int(np.argmax(M.mean(axis=1)))
    return counter, fixed


def per_seed_gain(G, counter, fixed):
    """Per seed: mean over opponents b of GD(counter[b], b) - GD(fixed, b)."""
    return np.array([np.mean([G[counter[b], b, k] - G[fixed, b, k] for b in range(len(NAMES))])
                     for k in range(G.shape[2])])


def ms(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v)), len(v)


def jobs_main():
    return [(a, b, s) for s in MAIN_SEEDS for a in NAMES for b in NAMES]


def jobs_sealed(rows):
    counter, fixed = picks(gd_table(rows, MAIN_SEEDS))
    pairs = sorted({(NAMES[counter[b]], NAMES[b]) for b in range(len(NAMES))} |
                   {(NAMES[fixed], NAMES[b]) for b in range(len(NAMES))})
    return [(a, b, s) for s in SEALED_SEEDS for a, b in pairs]


def execute(jobs, n):
    OUT.mkdir(parents=True, exist_ok=True)
    done = {(r["left"], r["right"], r["seed"]) for r in load()}
    todo = [j for j in jobs if j not in done]
    print(f"{len(todo)} matches to play ({len(jobs) - len(todo)} already done)", flush=True)
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(n, mp_context=ctx) as pool:
        for i, r in enumerate(pool.map(_run, todo), 1):
            with open(OUT / "matches.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
            if i % 25 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} done", flush=True)


def report() -> str:
    rows = load()
    G = gd_table(rows, MAIN_SEEDS)
    M = np.nanmean(G, axis=2)
    L = [f"Main run: {int((~np.isnan(G)).sum())} matches (seeds 1-16). GD = left goals - right goals, "
         "mean over seeds. Rows: our (left) style; columns: opponent (right) style.\n",
         "| left \\ right | " + " | ".join(NAMES) + " | row mean |",
         "|---|" + "---|" * (len(NAMES) + 1)]
    for a in range(len(NAMES)):
        L.append(f"| {NAMES[a]} | " + " | ".join(f"{M[a, b]:+.2f}" for b in range(len(NAMES))) +
                 f" | {M[a].mean():+.2f} |")
    se = np.nanstd(G, axis=2, ddof=1) / np.sqrt((~np.isnan(G)).sum(2))
    L.append(f"\nTypical SE of one cell: {np.nanmedian(se):.2f} goals.\n")
    # mirror checks
    diag = [np.nanmean([G[a, a, k] for a in range(len(NAMES))]) for k in range(len(MAIN_SEEDS))]
    m, s, n = ms(diag)
    anti = [np.nanmean([G[a, b, k] + G[b, a, k] for a in range(len(NAMES)) for b in range(a + 1, len(NAMES))])
            for k in range(len(MAIN_SEEDS))]
    m2, s2, _ = ms(anti)
    L.append("Mirror checks (should be 0 within 2 SE):")
    L.append(f"- same style both sides, mean GD {m:+.2f} ± {s:.2f} {'🟢' if abs(m) <= 2 * s else '🔴'}")
    L.append(f"- GD(a,b) + GD(b,a), mean {m2:+.2f} ± {s2:.2f} {'🟢' if abs(m2) <= 2 * s2 else '🔴'}\n")
    # shape: right-side styles change the right team
    by = lambda key, side_style, idx: [r[key] for r in rows if r[side_style] == NAMES[idx] and r["seed"] in MAIN_SEEDS]
    nw, ww = ms(by("def_width_right", "right", NAMES.index("narrow")))[:2], ms(by("def_width_right", "right", NAMES.index("wide")))[:2]
    db, dd = ms(by("def_height_right", "right", NAMES.index("deep_block")))[:2], ms(by("def_height_right", "right", NAMES.index("default")))[:2]
    L.append("Shape checks (the right side's style really applies):")
    L.append(f"- right defending width: narrow {nw[0]:.1f} ± {nw[1]:.1f} m, wide {ww[0]:.1f} ± {ww[1]:.1f} m")
    L.append(f"- right defending height (team mean, m from own goal): deep_block {db[0]:.1f} ± {db[1]:.1f}, default {dd[0]:.1f} ± {dd[1]:.1f}\n")
    # cross-fitted counter gain (pre-registered test 1)
    odd = [k for k, s_ in enumerate(MAIN_SEEDS) if s_ % 2 == 1]
    even = [k for k, s_ in enumerate(MAIN_SEEDS) if s_ % 2 == 0]
    gains = np.full(len(MAIN_SEEDS), np.nan)
    L.append("Test 1, cross-fitted counter gain (picks on one half of the seeds, scored on the other):")
    for fit, score, name in ((even, odd, "picked on even, scored on odd"), (odd, even, "picked on odd, scored on even")):
        c, f = picks(G[:, :, fit])
        g = per_seed_gain(G[:, :, score], c, f)
        gains[score] = g
        L.append(f"- {name}: fixed = {NAMES[f]}; counters = " +
                 ", ".join(f"{NAMES[b]}→{NAMES[c[b]]}" for b in range(len(NAMES))) + f"; gain {np.mean(g):+.2f}")
    m, s, n = ms(gains)
    t1 = m > 2 * s
    L.append(f"- **gain {m:+.2f} ± {s:.2f} goals per match (n = {n} seeds): {'PASS 🟢' if t1 else 'FAIL 🔴'}** (pass: > 2 SE)\n")
    # sealed (pre-registered test 2)
    c, f = picks(G)
    L.append(f"Picks from all 16 main seeds: fixed = {NAMES[f]}; counters = " +
             ", ".join(f"{NAMES[b]}→{NAMES[c[b]]}" for b in range(len(NAMES))))
    S = gd_table(rows, SEALED_SEEDS)
    need = [(c[b], b) for b in range(len(NAMES))] + [(f, b) for b in range(len(NAMES))]
    if all(not np.isnan(S[a, b]).any() for a, b in need):
        g = per_seed_gain(S, c, f)
        m, s, n = ms(g)
        t2 = m > 2 * s
        L.append(f"Test 2, sealed seeds 17-32: **gain {m:+.2f} ± {s:.2f} (n = {n}): {'PASS 🟢' if t2 else 'FAIL 🔴'}** (pass: > 2 SE)")
        fx = ms([np.mean([S[f, b, k] for b in range(len(NAMES))]) for k in range(len(SEALED_SEEDS))])
        L.append(f"- best fixed style ({NAMES[f]}) vs all opponents on sealed seeds: GD {fx[0]:+.2f} ± {fx[1]:.2f}")
    else:
        L.append("Test 2 (sealed): not run yet.")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("main", "sealed", "report"))
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    if a.phase == "main":
        execute(jobs_main(), a.jobs)
    elif a.phase == "sealed":
        execute(jobs_sealed(load()), a.jobs)
    text = report()
    (OUT / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
