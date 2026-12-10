"""Shot pull test (pre-registered in docs/v3/SHOT_PULL_PREREG.md): Barca = gegen2_last vs the human-like
bot, the RL_SHOT_PULL switch off vs on, seeds 19601-19640 paired. The switch is read once per process, so
each arm is its own run:
    RL_OFFSIDE_AWARE=2 PYTHONPATH=ops/local/engine_pull:upstream:. python -m manager.pull_test --arm off
    RL_SHOT_PULL=2 RL_OFFSIDE_AWARE=2 PYTHONPATH=ops/local/engine_pull:upstream:. python -m manager.pull_test --arm on
    python -m manager.pull_test --summary
"""
import argparse, json, os
import numpy as np
from pathlib import Path

OUT = Path("runs/shot_pull/matches.jsonl")
SEEDS = list(range(19601, 19641))
SX, SY = 54.4, 83.6


def barca_shots(d):
    """Barca (right, attacks x = -1) shots from the ball, one env step = 0.1 s."""
    B, OT, GM = d["ball"], d["owned_team"], d["game_mode"]
    n = len(B); V = np.zeros((n, 2)); V[1:] = (B[1:, :2] - B[:-1, :2]) * [SX, SY] / 0.1
    shots = wide = 0; last_t, last_f = -1, -10; f = 1
    while f < n - 1:
        if OT[f] >= 0: last_t, last_f = OT[f], f
        dist = np.hypot((-1.0 - B[f, 0]) * SX, B[f, 1] * SY)
        if last_t == 1 and OT[f] < 0 and -V[f, 0] > 12 and dist < 38 and f - last_f <= 3 and GM[f] == 0:
            t = ((-1.0 - B[f, 0]) * SX) / V[f, 0]; yc = B[f, 1] * SY + V[f, 1] * t
            if abs(yc) < 16:
                shots += 1
                for g in range(f, min(n, f + 40)):
                    if OT[g] >= 0: break                      # touched (keeper, defender, own player)
                    if B[g, 0] <= -1.0:
                        if abs(B[g, 1] * SY) > 3.66 or B[g, 2] > 2.44: wide += 1
                        break
                f += 10; continue
        f += 1
    return shots, wide


def run(seed):
    import warnings; warnings.filterwarnings("ignore")
    import manager.human_bot_screen as hs
    orig = hs.measure
    def measure(d, k=1):
        m = orig(d, k)
        m["barca_shots"], m["barca_wide"] = barca_shots(d)
        m["barca_goals"], m["bot_goals"] = int(d["score"][-1][1]), int(d["score"][-1][0])
        return m
    hs.measure = measure
    m = hs.run_match((seed, "gegen2_last", "bot", None))
    return {k: m[k] for k in ("seed", "barca_goals", "bot_goals", "barca_shots", "barca_wide")}


def mark(mean, se, want_up):
    if se == 0 and mean == 0: return "⚪"
    good = mean > 0 if want_up else mean < 0
    if abs(mean) <= 0.5 * se: return "⚪"
    if abs(mean) > 2 * se: return "🟢" if good else "🔴"
    return "↗🟢?" if good else "↘🔴?"


def summary():
    rows = [json.loads(l) for l in open(OUT)]
    by = {(r["seed"], r["arm"]): r for r in rows}
    pairs = [(by[(s, "off")], by[(s, "on")]) for s in SEEDS if (s, "off") in by and (s, "on") in by]
    n = len(pairs)
    print(f"# {OUT.parent.name} test: switch on minus off, Barca = gegenpress V2 (demo) vs the bot, n = {n} paired matches"
          + ("" if n == len(SEEDS) else f"  (PARTIAL: {n} of {len(SEEDS)})"))
    print("| Per match | Off | On | On − off | Mark |\n|---|---|---|---|---|")
    res = {}
    for key, lab, up in (("barca_goals", "Barca goals (want ↑)", True), ("bot_goals", "Bot goals (want ↓)", False),
                         ("barca_shots", "Barca shots (want ↑)", True), ("barca_wide", "Barca wide shots (want ↓)", False)):
        a = np.array([p[0][key] for p in pairs], float); b = np.array([p[1][key] for p in pairs], float)
        dd = b - a; se = dd.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
        res[key] = (dd.mean(), se)
        f = lambda v: f"{v.mean():.2f} ± {v.std(ddof=1) / np.sqrt(n):.2f}"
        print(f"| {lab} | {f(a)} (base) | {f(b)} | {dd.mean():+.2f} ± {se:.2f} | {mark(dd.mean(), se, up)} |")
    for arm, i in (("off", 0), ("on", 1)):
        s = sum(p[i]["barca_shots"] for p in pairs); w = sum(p[i]["barca_wide"] for p in pairs)
        print(f"wide share, switch {arm}: {w}/{s} = {w / max(s, 1):.0%}")
    if n == 40:
        g, b = res["barca_goals"], res["bot_goals"]
        print("PASS (Barca goals > +2 SE):", "HOLDS" if g[0] > 2 * g[1] else "FAILS")
        print("GUARD (bot goals not above +2 SE):", "HOLDS" if not b[0] > 2 * b[1] else "FAILS")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=("off", "on")); ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--summary", action="store_true"); a = ap.parse_args()
    if a.summary: return summary()
    assert (os.environ.get("RL_SHOT_PULL") == "2") == (a.arm == "on"), "RL_SHOT_PULL must be 2 for --arm on and unset for off"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {(json.loads(l)["seed"], json.loads(l)["arm"]) for l in open(OUT)} if OUT.exists() else set()
    todo = [s for s in SEEDS if (s, a.arm) not in done]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.jobs) as pool, open(OUT, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(run, todo), 1):
            r["arm"] = a.arm; fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"{a.arm}: {i} of {len(todo)} done", flush=True)


if __name__ == "__main__":
    main()
