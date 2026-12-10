"""Why does the winner change with the opponent? (pre-registered in docs/v3/WHY_PREREG.md)

Cells: our tactic (Barca, right) in {r1_compact, gegen2_last} x opponent (Madrid, left) in
{bot, default}. Bot cells at difficulty 1.0 (the demo / results-slide setup), engine-AI cells at
0.95 (the action-space test setup). Seeds 19401-19440. Each match logs, besides the screen's
measures:
  shots_against   every opponent shot: distance (m), xG, in_behind (ball beyond our last
                  outfielder while they had it in the 5 s before), secs since they won the ball,
                  goal (their score rose within 3 s)
  losses          every time the opponent lost the ball to us: how (after a carry of >= 1 s by
                  one player, or after a pass / loose ball) and where (m from our goal line)
Usage: python -m manager.why_test [--summary]
"""
import argparse, json
import numpy as np
from pathlib import Path

OUT = Path("runs/why/matches.jsonl")
SEEDS = list(range(19401, 19441))
CELLS = [(t, o) for o in ("bot", "default") for t in ("r1_compact", "gegen2_last")]


def extras(d):
    import manager.human_bot_screen as hs
    from manager.oracle_env import XG_TABLE
    from value.xg import MX as XMX, MY as XMY, Table
    MX, MY, FPS = hs.MX, hs.MY, 10
    b = np.asarray(d["ball"]); L = np.asarray(d["left"]); R = np.asarray(d["right"])
    ot = np.asarray(d["owned_team"]); op = np.asarray(d["owned_player"]); sc = np.asarray(d["score"])
    T = len(ot)
    mem = ot.copy()
    for t in range(1, T):
        if mem[t] < 0:
            mem[t] = mem[t - 1]
    won = [t for t in range(1, T) if mem[t] == 0 and mem[t - 1] == 1]   # opponent (left) wins it
    xgt = Table.load(XG_TABLE)
    sp = np.r_[0, np.hypot(np.diff(b[:, 0]) * MX, np.diff(b[:, 1]) * MY) * FPS]
    shots, t = [], 1
    while t < T - 1:
        dist = float(np.hypot((1.0 - b[t][0]) * MX, b[t][1] * MY))
        vx = (b[t + 1][0] - b[t][0]) * MX * FPS
        near = np.hypot((L[t - 1][:, 0] - b[t - 1][0]) * MX, (L[t - 1][:, 1] - b[t - 1][1]) * MY).min()
        if dist < 35 and sp[t] > 12 and sp[t - 1] < 8 and vx > 8 and near < 2.0:
            behind = False
            for u in range(max(0, t - 50), t + 1):
                if mem[u] == 0 and b[u][0] > 0:
                    last = R[u][1:, 0].max()            # our deepest outfielder (we defend x = +1)
                    if (b[u][0] - last) * MX > 1.0:
                        behind = True; break
            w = [u for u in won if u <= t]
            secs = (t - w[-1]) / FPS if w else float("nan")
            goal = bool((sc[t:min(T, t + 30), 0] > sc[t, 0]).any())
            shots.append({"dist": round(dist, 1), "xg": round(float(xgt(b[t][0] * XMX, b[t][1] * XMY)), 3),
                          "in_behind": behind, "secs": secs, "goal": goal})
            t += 10
        t += 1
    losses = []
    for t in range(1, T):
        if mem[t] == 1 and mem[t - 1] == 0:          # we win it from the opponent
            k = t - 1
            while k > 0 and ot[k] < 0:
                k -= 1                                 # k = their last touch
            travel = float(np.hypot((b[t][0] - b[k][0]) * MX, (b[t][1] - b[k][1]) * MY))
            p = op[k]; h, gap = k, 0                   # how long p had it, across gaps of <= 4 steps
            while h > 0 and gap <= 4:
                h -= 1
                if ot[h] == 0 and op[h] == p:
                    gap = 0
                elif ot[h] < 0:
                    gap += 1
                else:
                    break
            held = (k - h - gap) / FPS
            if travel > 5.0:
                how = "pass_or_loose"                  # the ball went > 5 m after their last touch
            else:
                how = "carry" if held >= 1.0 else "short_touch"
            losses.append({"how": how, "held_s": round(held, 1), "m_from_our_goal": round(float((1.0 - b[t][0]) * MX), 1)})
    return {"shots_against": shots, "losses": losses, "steps": T}


def run(job):
    seed, tactic, opp, _ = job
    import manager.human_bot as hb
    import manager.human_bot_screen as hs
    if not hasattr(hb, "_orig_demo"):
        hb._orig_demo = hb.demo_config
    diff = 1.0 if opp == "bot" else 0.95
    hb.demo_config = lambda s, difficulty=None: hb._orig_demo(s, difficulty=diff)
    if not hasattr(hs, "_orig_measure"):
        hs._orig_measure = hs.measure
    def measure(d, k=1):
        m = hs._orig_measure(d, k=k); m.update(extras(d)); return m
    hs.measure = measure
    m = hs.run_match(job); m["difficulty"] = diff
    return m


def summary():
    rows = [json.loads(l) for l in open(OUT)]
    by = {(r["tactic"], r["opp"], r["seed"]): r for r in rows}
    def ms(v):
        v = np.asarray([x for x in v if x == x], float)
        return (v.mean(), v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else (float("nan"), float("nan"))
    def mk(m, se):
        if not se == se: return ""
        if abs(m) <= 0.5 * se: return "⚪"
        if abs(m) > 2 * se: return "🟢" if m > 0 else "🔴"
        return "↗🟢?" if m > 0 else "↘🔴?"
    sc = lambda r: 3000.0 / r["steps"]
    L = ["# Why the winner changes with the opponent", ""]
    for opp, name in (("bot", "the bot (difficulty 1.0)"), ("default", "the engine AI (0.95)")):
        seeds = [s for s in SEEDS if all((t, opp, s) in by for t in ("r1_compact", "gegen2_last"))]
        L += [f"## Against {name}, n = {len(seeds)} paired seeds", "",
              "| per match (marks: compact vs gegenpress V2) | compact | gegenpress V2 (demo) |", "|---|---|---|"]
        def row(label, f, good_up):
            a = [f(by[("r1_compact", opp, s)]) for s in seeds]; g = [f(by[("gegen2_last", opp, s)]) for s in seeds]
            d = ms([x - y for x, y in zip(a, g)]); d = (d[0] if good_up else -d[0], d[1])
            A, G = ms(a), ms(g)
            L.append(f"| {label} | {A[0]:.2f} ± {A[1]:.2f} {mk(*d)} | {G[0]:.2f} ± {G[1]:.2f} (base) |")
        row("our goals (want ↑)", lambda r: r["goals_against"], True)
        row("their goals (want ↓)", lambda r: r["goals_for"], False)
        row("goal difference (want ↑)", lambda r: r["goals_against"] - r["goals_for"], True)
        row("their shots (want ↓)", lambda r: len(r["shots_against"]) * sc(r), False)
        row("their xG (want ↓)", lambda r: sum(x["xg"] for x in r["shots_against"]) * sc(r), False)
        row("their xG per shot (want ↓)", lambda r: np.mean([x["xg"] for x in r["shots_against"]]) if r["shots_against"] else float("nan"), False)
        row("their shots from a run in behind (want ↓)", lambda r: sum(x["in_behind"] for x in r["shots_against"]) * sc(r), False)
        row("their shots from range, 20 m+ (want ↓)", lambda r: sum(x["dist"] >= 20 for x in r["shots_against"]) * sc(r), False)
        row("their shots within 10 s of winning the ball (want ↓)", lambda r: sum(x["secs"] <= 10 for x in r["shots_against"]) * sc(r), False)
        row("balls we win back from their carries (want ↑)", lambda r: sum(x["how"] == "carry" for x in r["losses"]) * sc(r), True)
        row("balls we win back from their passes / loose balls (want ↑)", lambda r: sum(x["how"] == "pass_or_loose" for x in r["losses"]) * sc(r), True)
        row("balls we win back 50 m+ from our goal (want ↑)", lambda r: sum(x["m_from_our_goal"] >= 50 for x in r["losses"]) * sc(r), True)
        L.append("")
        if opp == "bot":
            g = ms([(by[("r1_compact", opp, s)]["goals_against"] - by[("r1_compact", opp, s)]["goals_for"]) -
                    (by[("gegen2_last", opp, s)]["goals_against"] - by[("gegen2_last", opp, s)]["goals_for"]) for s in seeds])
            v = "compact better" if g[0] > 2 * g[1] else ("gegenpress V2 better" if g[0] < -2 * g[1] else "no answer (within 2 SE)")
            L += [f"Scored test vs the bot (compact − gegenpress V2 goal difference, > 2 SE either way): **{v}**"
                  + ("" if len(seeds) == len(SEEDS) else f" (partial: {len(seeds)} of {len(SEEDS)})"), ""]
    # opponent comparison: how each opponent loses the ball against gegenpress V2
    L += ["## How each opponent loses the ball against gegenpress V2 (share of its losses)", "",
          "| opponent | after a carry | after a pass / loose ball | short touch |", "|---|---|---|---|"]
    for opp in ("bot", "default"):
        ls = [x["how"] for s in SEEDS if ("gegen2_last", opp, s) in by for x in by[("gegen2_last", opp, s)]["losses"]]
        if ls:
            L.append(f"| {'bot' if opp == 'bot' else 'engine AI'} | {ls.count('carry') / len(ls):.0%} | {ls.count('pass_or_loose') / len(ls):.0%} | {ls.count('short_touch') / len(ls):.0%} |")
    Path("runs/why/summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--summary", action="store_true"); ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    if args.summary:
        summary(); raise SystemExit
    import concurrent.futures
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["seed"], r["tactic"], r["opp"]) for r in map(json.loads, open(OUT))} if OUT.exists() else set()
    jobs = [(s, t, o, None) for s in SEEDS for t, o in CELLS if (s, t, o) not in done]
    k, total = len(done), len(done) + len(jobs)
    with open(OUT, "a") as fh, concurrent.futures.ProcessPoolExecutor(args.jobs) as ex:
        for m in ex.map(run, jobs):
            fh.write(json.dumps(m) + "\n"); fh.flush(); k += 1
            print(f"{k} of {total} matches done", flush=True)
