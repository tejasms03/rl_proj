"""In-match tactic flips against the human bot v2 (SMOKE, 2026-12-09; marks in docs/v3/FLIP_SMOKE.md).

    RL_OFFSIDE_AWARE=2 PYTHONPATH=ops/local/engine_jockey7:upstream:. nice -n 19 python -m manager.flip_smoke --jobs 6
    ... --summary

Every match starts on gegen2_last (demo settings, difficulty 1.0 both). Arms:
  base     gegen2_last all match
  chase    from minute 45, if Barca are not 2+ up -> gegen (back to gegen2_last when 2+ up)
  protect  from minute 60, if Barca lead -> lowblock_cp (back to gegen2_last when not leading)
  both     protect when minute >= 60 and leading, else chase when minute >= 45 and not 2+ up, else gegen2_last
Seeds 19301-19380 (fresh). Records final score, every goal minute and every switch.
"""
from __future__ import annotations
import argparse, concurrent.futures, json
from pathlib import Path
import numpy as np

OUT = Path("runs/flip_smoke/matches.jsonl")   # --opp default writes matches_default.jsonl
SEEDS = list(range(19301, 19381))
ARMS = ("base", "chase", "protect", "both")


def want(arm, minute, lead):
    if arm in ("protect", "both") and minute >= 60 and lead >= 1:
        return "lowblock_cp"
    if arm in ("chase", "both") and minute >= 45 and lead < 2:
        return "gegen"
    return "gegen2_last"


def run(job):
    seed, arm, opp = job
    import warnings; warnings.filterwarnings("ignore")
    from gfootball.env import config as gconfig, football_env
    import manager.human_bot as hb
    from manager.style_registry import apply_style
    cfg = hb.demo_config(seed)
    if opp == "default":
        cfg["players"] = []          # Madrid = the engine AI (as human_bot_screen)
    env = football_env.FootballEnv(gconfig.Config(cfg))
    obs = env.reset(); core = env.unwrapped
    cur = "gegen2_last"
    apply_style(core, cur, side="right")
    for s_ in range(11):
        core.set_jockey("right", s_, True)
    core.set_open_goal_shot("right", True)
    bot = hb.HumanBot(seed) if opp == "bot" else None
    done, t, last, goals, switches = False, 0, (0, 0), [], []
    while not done:
        if bot:
            obs, _, done, _ = env.step([bot.act(obs[0])]); o = obs[0]
        else:
            _, _, done, _ = env.step([]); o = core.observation()
        t += 1
        sc = tuple(int(x) for x in o["score"])      # (Madrid, Barca)
        minute = t / 3000 * 90
        if sc != last:
            goals.append([round(minute), "Barca" if sc[1] > last[1] else "you"]); last = sc
        w = want(arm, minute, sc[1] - sc[0])
        if w != cur:
            apply_style(core, w, side="right"); cur = w; switches.append([round(minute), w])
    return dict(seed=seed, arm=arm, opp=opp, barca=last[1], you=last[0], goals=goals, switches=switches)


def summary(out=OUT):
    R = [json.loads(l) for l in open(out)]
    D = {(r["seed"], r["arm"]): r for r in R}
    gd = lambda r: r["barca"] - r["you"]
    pts = lambda r: 3 if gd(r) > 0 else 1 if gd(r) == 0 else 0
    L = [f"# In-match flips, {out.name} (SMOKE; marks in docs/v3/FLIP_SMOKE.md)", "",
         "| arm | n | Barca–you | win / draw / loss | matches with a switch | goal diff minus base (want ↑) | points minus base (want ↑) | results changed vs base (better / worse) |",
         "|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        s = [x for x in SEEDS if (x, a) in D and (x, "base") in D]
        v = [D[(x, a)] for x in s]
        if not v:
            continue
        row = f"| {a} | {len(v)} | {np.mean([r['barca'] for r in v]):.2f}–{np.mean([r['you'] for r in v]):.2f} | " \
              f"{np.mean([gd(r) > 0 for r in v]):.0%} / {np.mean([gd(r) == 0 for r in v]):.0%} / {np.mean([gd(r) < 0 for r in v]):.0%} | " \
              f"{sum(1 for r in v if r['switches'])} |"
        if a == "base":
            L.append(row + " — | — | — |"); continue
        cells = []
        for f in (gd, pts):
            x = np.array([f(D[(i, a)]) - f(D[(i, "base")]) for i in s], float)
            m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
            mk = "⚪ " if abs(m) <= 0.5 * se else ("🟢 " if m > 0 else "🔴 ") if abs(m) > 2 * se else ("↗🟢? " if m > 0 else "↘🔴? ")
            cells.append(f"{mk}{m:+.2f} ± {se:.2f}")
        better = sum(1 for i in s if pts(D[(i, a)]) > pts(D[(i, "base")]))
        worse = sum(1 for i in s if pts(D[(i, a)]) < pts(D[(i, "base")]))
        L.append(row + f" {cells[0]} | {cells[1]} | {better} / {worse} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=6); ap.add_argument("--summary", action="store_true"); ap.add_argument("--opp", default="bot", choices=["bot", "default"])
    a = ap.parse_args()
    out = OUT if a.opp == "bot" else OUT.with_name("matches_default.jsonl")
    if a.summary:
        t = summary(out); (out.parent / f"summary_{a.opp}.md").write_text(t + "\n"); print(t); return
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["seed"], r["arm"]) for r in map(json.loads, open(out))} if out.exists() else set()
    jobs = [(s, x, a.opp) for s in SEEDS for x in ARMS if (s, x) not in done]
    n, total = len(done), len(done) + len(jobs)
    with open(out, "a") as fh, concurrent.futures.ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(run, jobs):
            fh.write(json.dumps(r) + "\n"); fh.flush(); n += 1
            print(f"{n} of {total} matches done", flush=True)


if __name__ == "__main__":
    main()
