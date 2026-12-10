"""Action-space test (pre-registered in docs/v3/ACTION_SPACE_PREREG.md).

Same opponent (the engine's own AI, no tactics), both teams at difficulty 0.95 (round 1's strength),
today's engine. Arms for our team (Barca, right side):
  r1_compact     round 1's winner, built from team dials only
  r1_press_high  round 1's pressing option, team dials only
  gegen2_last    round 2's winner, team dials + per-player levers
Usage: python -m manager.action_space_test [--summary]
"""
import argparse, json
import numpy as np
from pathlib import Path

OUT = Path("runs/action_space/matches.jsonl")
SEEDS = list(range(19401, 19441))
ARMS = ("r1_compact", "r1_press_high", "gegen2_last")


def run(job):
    import manager.human_bot as hb
    import manager.human_bot_screen as hs
    orig = hb.demo_config
    hb.demo_config = lambda seed, difficulty=0.95: orig(seed, difficulty=0.95)
    return hs.run_match(job)


def summary():
    rows = [json.loads(l) for l in open(OUT)]
    by = {(r["tactic"], r["seed"]): r for r in rows}
    gd = lambda t, s: by[(t, s)]["goals_against"] - by[(t, s)]["goals_for"]   # Barca minus engine AI
    pts = lambda t, s: 3 * (gd(t, s) > 0) + 1 * (gd(t, s) == 0)
    seeds = [s for s in SEEDS if all((t, s) in by for t in ARMS)]
    n = len(seeds)
    def ms(v):
        v = np.asarray(v, float); return v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    def mk(m, se):
        if abs(m) <= 0.5 * se: return "⚪"
        if abs(m) > 2 * se: return "🟢" if m > 0 else "🔴"
        return "↗🟢?" if m > 0 else "↘🔴?"
    L = [f"# Action-space test: result (n = {n} paired seeds)", "",
         "| arm (marks vs r1_compact) | Barca goals (want ↑) | AI goals (want ↓) | goal difference (want ↑) |", "|---|---|---|---|"]
    base = "r1_compact"   # marks: paired change vs round 1's compact, 🟢 = good move beyond 2 SE
    for t in ARMS:
        f = ms([by[(t, s)]["goals_against"] for s in seeds]); a = ms([by[(t, s)]["goals_for"] for s in seeds]); g = ms([gd(t, s) for s in seeds])
        if t == base:
            mf = ma = mg = "(base)"
        else:
            mf = mk(*ms([by[(t, s)]["goals_against"] - by[(base, s)]["goals_against"] for s in seeds]))
            ma = mk(*ms([by[(base, s)]["goals_for"] - by[(t, s)]["goals_for"] for s in seeds]))   # fewer AI goals = good
            mg = mk(*ms([gd(t, s) - gd(base, s) for s in seeds]))
        L.append(f"| {t} | {f[0]:.2f} ± {f[1]:.2f} {mf} | {a[0]:.2f} ± {a[1]:.2f} {ma} | {g[0]:+.2f} ± {g[1]:.2f} {mg} |")
    L += ["", "| paired difference | goal difference (want ↑) | points (want ↑) |", "|---|---|---|"]
    for a_, b_ in (("gegen2_last", "r1_compact"), ("gegen2_last", "r1_press_high"), ("r1_compact", "r1_press_high")):
        g = ms([gd(a_, s) - gd(b_, s) for s in seeds]); p = ms([pts(a_, s) - pts(b_, s) for s in seeds])
        L.append(f"| {a_} − {b_} | {g[0]:+.2f} ± {g[1]:.2f} {mk(*g)} | {p[0]:+.2f} ± {p[1]:.2f} {mk(*p)} |")
    g = ms([gd("gegen2_last", s) - gd("r1_compact", s) for s in seeds])
    v = "PASS" if g[0] > 2 * g[1] else ("FAIL (compact ahead)" if g[0] < -2 * g[1] else "no answer (within 2 SE)")
    L += ["", f"Pass mark (gegen2_last − r1_compact goal difference > 2 SE): **{v}**" + ("" if n == len(SEEDS) else f" (partial: {n} of {len(SEEDS)} seeds)")]
    Path("runs/action_space/summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--summary", action="store_true"); ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    if args.summary:
        summary(); raise SystemExit
    import concurrent.futures
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {(json.loads(l)["seed"], json.loads(l)["tactic"]) for l in open(OUT)} if OUT.exists() else set()
    jobs = [(s, t, "default", None) for s in SEEDS for t in ARMS if (s, t) not in done]
    k, total = len(done), len(done) + len(jobs)
    with open(OUT, "a") as fh, concurrent.futures.ProcessPoolExecutor(args.jobs) as ex:
        for m in ex.map(run, jobs):
            fh.write(json.dumps(m) + "\n"); fh.flush(); k += 1
            print(f"{k} of {total} matches done", flush=True)
