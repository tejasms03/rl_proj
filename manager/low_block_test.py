"""Low block: frozen style run (pass mark 3) and head-to-head cycle test vs gegenpress (pass mark 4).
Pre-registration: runs/low_block_test/PREREGISTERED.md (frozen before any counted match).

    PYTHONPATH=ops/local/engine_style1:upstream:. nice -n 19 python -m manager.low_block_test --jobs 6

Game AI vs game AI, both 0.95, `11_vs_11_stochastic`, engine keepers (manager/engine_styles.py
play()). Ours = left.
Low block = own-half dial 0.95, defence depth 0.45 + set_marking(CB A slot 2 -> their slot 9)
  + set_counter on the front three (8, 9, 10), 4 s + set_position_offset(defend=(15, 0)) on 8, 9, 10
  (arm lb_out15 of manager/low_block_check.py, chosen on spare seeds 10881-10904).
Gegenpress = as manager/gegenpress_test.py (passed pass mark 1, runs/gegenpress_test).
Theirs: default ("none") or a habit on all 10 outfield players: short_passer / long_baller.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/low_block_test")
MX = 52.5
DEEP = {"position_defense_ownhalf_factor": 0.95, "position_defense_depth_factor": 0.45}
UP = {"position_defense_ownhalf_factor": 0.30, "position_offense_ownhalf_factor": 0.35}
RUN3 = list(range(10905, 10945))
RUN4 = list(range(10945, 10985))
CONTROL = list(range(10985, 11025))
HABITS = ("short_passer", "long_baller")
JOBS = ([(s, o, "none") for s in RUN3 for o in ("default", "lowblock")]
        + [(s, o, h) for s in RUN4 for o in ("gegen", "lowblock") for h in HABITS]
        + [(s, "default", "short_passer") for s in RUN4 + CONTROL])


def front_lead(npz):
    """Mean over our open-play regains in our half (they owned it last, ball x < 0) of how far the
    most advanced of slots 8, 9, 10 stands ahead of the ball, metres. NaN if no such regain."""
    d = np.load(npz)
    ot, gm, b, L = d["owned_team"], d["game_mode"], d["ball"], d["left"]
    last, out = -1, []
    for t in range(len(ot)):
        if gm[t] != 0:
            last = -1
            continue
        if ot[t] == 0 and last == 1 and b[t, 0] < 0:
            out.append((L[t, [8, 9, 10], 0].max() - b[t, 0]) * MX)
        if ot[t] in (0, 1):
            last = ot[t]
    return float(np.mean(out)) if out else float("nan")


def _run(job):
    seed, ours, theirs = job
    from manager import engine_styles as es
    from outfield import env as oe
    if not hasattr(oe.OutfieldEnv, "_reset0"):
        oe.OutfieldEnv._reset0 = oe.OutfieldEnv.reset

    def reset(self, *a, **k):
        o = oe.OutfieldEnv._reset0(self, *a, **k)
        u = self._env.unwrapped
        if ours == "gegen":
            u.set_high_line("left", 65.0, 0.25, 22.0)
            u.set_press("left", 3, 50.0, 10.0)
            u.set_press_cover("left", 0.3)
            u.set_press_slide("left", False)
        if ours == "lowblock":
            u.set_marking("left", 2, 9)
            for s in (8, 9, 10):
                u.set_counter("left", s, 4.0)
                u.set_position_offset("left", s, defend=(15.0, 0.0))
        if theirs != "none":
            for p in range(1, 11):
                u.set_on_ball_style("right", p, theirs)
        return o

    oe.OutfieldEnv.reset = reset
    name = f"{ours}-{theirs}"
    es.STYLES[name] = {"gegen": UP, "lowblock": DEEP}.get(ours, {})
    (OUT / "npz").mkdir(parents=True, exist_ok=True)
    es.play(name, seed, str(OUT / "npz"))
    from manager import high_line_check as h
    h.OUT = OUT
    r = h.measure(name, seed)
    r.update({"ours": ours, "theirs": theirs,
              "front_lead_m": front_lead(OUT / "npz" / f"m_{name}_{seed}.npz")})
    return r


def ms(d):
    d = np.asarray([x for x in d if np.isfinite(x)], float)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d)


def verdicts(rows):
    by = {(r["seed"], r["ours"], r["theirs"]): r for r in rows}
    net = lambda r: r["xg_for"] - r["xg_against"]
    L = ["# Low-block test: verdicts (pass marks frozen in PREREGISTERED.md)", ""]

    def d3(k):
        return ms([by[s, "lowblock", "none"][k] - by[s, "default", "none"][k] for s in RUN3
                   if (s, "lowblock", "none") in by and (s, "default", "none") in by])
    checks = [("xG against lower", "xg_against", lambda m, se: m < -2 * se),
              ("xG for not lower", "xg_for", lambda m, se: not (m < -2 * se)),
              ("back line deeper", "line_height_def_m", lambda m, se: m < -2 * se),
              ("front three's lead on the ball at a regain higher", "front_lead_m", lambda m, se: m > 2 * se)]
    ok3 = True
    L.append("## Pass mark 3: low block vs default, their default (40 seeds)")
    for name, k, test in checks:
        m, se, n = d3(k)
        ok = test(m, se)
        ok3 &= ok
        L.append(f"- {name} ({k}): {m:+.3f} ± {se:.3f} (n={n}) -> {'🟢' if ok else '🔴'}")
    for k in ("team_length_def_m", "gd", "possession", "regain_x_m"):
        m, se, n = d3(k)
        L.append(f"- reported, not a pass mark: {k} {m:+.3f} ± {se:.3f} (n={n})")
    L.append(f"\n**Pass mark 3: {'PASS 🟢' if ok3 else 'FAIL 🔴'}**\n")

    def edge(h):
        return {s: net(by[s, "lowblock", h]) - net(by[s, "gegen", h]) for s in RUN4
                if (s, "lowblock", h) in by and (s, "gegen", h) in by}
    es_, el = edge("short_passer"), edge("long_baller")
    both = [s for s in es_ if s in el]
    m4, se4, n4 = ms([el[s] - es_[s] for s in both])
    ok4 = m4 > 2 * se4
    L.append("## Pass mark 4: cycle (edge = low block's xG difference minus gegenpress's, 40 seeds)")
    L.append(f"- edge vs long ball minus edge vs short passer: {m4:+.3f} ± {se4:.3f} (n={n4}) -> {'🟢' if ok4 else '🔴'}")
    for h, e in (("short passer", es_), ("long ball", el)):
        m, se, n = ms(list(e.values()))
        who = "low block" if m > 2 * se else "gegenpress" if m < -2 * se else "neither by > 2 SE"
        L.append(f"- reported: edge vs {h} {m:+.3f} ± {se:.3f} (n={n}); better: {who}")
    c = [net(by[s, "default", "short_passer"]) - net(by[s2, "default", "short_passer"])
         for s, s2 in zip(RUN4, CONTROL)
         if (s, "default", "short_passer") in by and (s2, "default", "short_passer") in by]
    mc, sc, nc = ms(c)
    okc = abs(mc) <= 2 * sc
    L.append(f"- control (default vs short, seeds 10945-10984 minus 10985-11024 by order): {mc:+.3f} ± {sc:.3f} (n={nc}) -> {'within 2 SE 🟢' if okc else 'OUTSIDE 2 SE 🔴'}")
    L.append(f"\n**Pass mark 4: {'PASS 🟢: the better style depends on the habit' if ok4 else 'FAIL 🔴: no cycle with these two habits'}**")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "matches.jsonl"
    rows = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    done = {(r["seed"], r["ours"], r["theirs"]) for r in rows}
    jobs = [j for j in JOBS if j not in done]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            rows.append(r)
            with open(log, "a") as f:
                f.write(json.dumps(r) + "\n")
    s = verdicts(rows)
    (OUT / "summary.md").write_text(s + "\n")
    print(s)


if __name__ == "__main__":
    main()
