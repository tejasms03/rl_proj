"""Head-to-head: round 1's compact vs round 2's pressing tactic (pre-registered in
docs/v3/H2H_PREREG.md). Both teams are the engine's own AI with a style applied, difficulty 0.95
each, jockey + open-goal levers on for both. Each seed is played twice with the sides swapped
(Madrid squad / Barca squad), so squad and side cancel.
Usage: python -m manager.h2h_test [--summary]
"""
import argparse, json
import numpy as np
from pathlib import Path

OUT = Path("runs/action_space/h2h.jsonl")
SEEDS = list(range(19501, 19541))
A, B = "r1_compact", "gegen2_last"


def run(job):
    seed, barca, madrid = job
    import warnings; warnings.filterwarnings("ignore")
    from gfootball.env import config as gconfig, football_env
    import manager.human_bot as hb
    from manager.style_registry import apply_style
    cfg = hb.demo_config(seed, difficulty=0.95); cfg["players"] = []
    env = football_env.FootballEnv(gconfig.Config(cfg)); env.reset(); core = env.unwrapped
    for side, t in (("right", barca), ("left", madrid)):
        apply_style(core, t, side=side)
        for s_ in range(11):
            core.set_jockey(side, s_, True)
        core.set_open_goal_shot(side, True)
    done, steps = False, 0
    while not done:
        _, _, done, _ = env.step([]); steps += 1
    sc = core.observation()["score"]   # (Madrid = left, Barca = right)
    return {"seed": seed, "barca": barca, "madrid": madrid, "madrid_goals": int(sc[0]), "barca_goals": int(sc[1]), "steps": steps}


def summary():
    rows = [json.loads(l) for l in open(OUT)]
    by = {(r["seed"], r["barca"]): r for r in rows}
    def gd_a(r):   # compact's goals minus pressing's goals in one match
        ca = r["barca_goals"] if r["barca"] == A else r["madrid_goals"]
        cb = r["madrid_goals"] if r["barca"] == A else r["barca_goals"]
        return ca - cb
    seeds = [s for s in SEEDS if (s, A) in by and (s, B) in by]
    n = len(seeds)
    def ms(v):
        v = np.asarray(v, float); return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan"))
    def mk(m, se):
        if abs(m) <= 0.5 * se: return "⚪"
        if abs(m) > 2 * se: return "🟢" if m > 0 else "🔴"
        return "↗🟢?" if m > 0 else "↘🔴?"
    per = [(gd_a(by[(s, A)]) + gd_a(by[(s, B)])) / 2 for s in seeds]
    pts = []
    for s in seeds:
        p = 0
        for r in (by[(s, A)], by[(s, B)]):
            g = gd_a(r); p += 3 * (g > 0) + (g == 0)
        pts.append(p / 2)
    w = sum(gd_a(by[(s, t)]) > 0 for s in seeds for t in (A, B)); d = sum(gd_a(by[(s, t)]) == 0 for s in seeds for t in (A, B)); l = 2 * n - w - d
    cg = ms([(by[(s, A)]["barca_goals"] + by[(s, B)]["madrid_goals"]) / 2 for s in seeds])
    pg = ms([(by[(s, A)]["madrid_goals"] + by[(s, B)]["barca_goals"]) / 2 for s in seeds])
    g = ms(per); pp = ms(pts)
    v = "compact wins" if g[0] > 2 * g[1] else ("pressing wins" if g[0] < -2 * g[1] else "no answer (within 2 SE)")
    # compact's points and the pressing side's points per seed (avg over the two side assignments)
    ppts = []
    for s in seeds:
        q = 0
        for r in (by[(s, A)], by[(s, B)]):
            g_ = -gd_a(r); q += 3 * (g_ > 0) + (g_ == 0)
        ppts.append(q / 2)
    qq = ms(ppts); dp = ms([a_ - b_ for a_, b_ in zip(pts, ppts)])
    dg = ms([a_ - b_ for a_, b_ in zip([(by[(s, A)]["barca_goals"] + by[(s, B)]["madrid_goals"]) / 2 for s in seeds],
                                         [(by[(s, A)]["madrid_goals"] + by[(s, B)]["barca_goals"]) / 2 for s in seeds])])
    L = [f"# Head-to-head: round-1 compact vs round-2 pressing (n = {n} seeds × 2 sides)", "",
         "| measure (marks: compact vs pressing) | round-1 compact | round-2 pressing |", "|---|---|---|",
         f"| goals scored per match (want ↑) | {cg[0]:.2f} ± {cg[1]:.2f} {mk(*dg)} | {pg[0]:.2f} ± {pg[1]:.2f} (base) |",
         f"| goal difference per match (want ↑) | {g[0]:+.2f} ± {g[1]:.2f} {mk(*g)} | {-g[0]:+.2f} ± {g[1]:.2f} (base) |",
         f"| points per match (want ↑) | {pp[0]:.2f} ± {pp[1]:.2f} {mk(*dp)} | {qq[0]:.2f} ± {qq[1]:.2f} (base) |",
         f"| won / drew / lost (of {2 * n}) | {w} / {d} / {l} {mk(*dp)} | {l} / {d} / {w} (base) |", "",
         f"Verdict (pre-registered, > 2 SE either way): **{v}**" + ("" if n == len(SEEDS) else f" (partial: {n} of {len(SEEDS)} seeds)")]
    Path("runs/action_space/h2h_summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--summary", action="store_true"); ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    if args.summary:
        summary(); raise SystemExit
    import concurrent.futures
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {(json.loads(l)["seed"], json.loads(l)["barca"]) for l in open(OUT)} if OUT.exists() else set()
    jobs = [(s, b, m) for s in SEEDS for b, m in ((A, B), (B, A)) if (s, b) not in done]
    k, total = len(done), len(done) + len(jobs)
    with open(OUT, "a") as fh, concurrent.futures.ProcessPoolExecutor(args.jobs) as ex:
        for r in ex.map(run, jobs):
            fh.write(json.dumps(r) + "\n"); fh.flush(); k += 1
            print(f"{k} of {total} matches done", flush=True)
