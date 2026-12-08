"""Gegenpress: frozen lever run (pass mark 1) and style test against human habits (pass mark 2).
Pre-registration: runs/gegenpress_test/PREREGISTERED.md (frozen before any counted match).

    PYTHONPATH=ops/local/engine_style1:upstream:. nice -n 19 python -m manager.gegenpress_test --jobs 6

Game AI vs game AI, both 0.95, `11_vs_11_stochastic`, engine keepers (manager/engine_styles.py
play()). Ours = left. Gegenpress = own-half dial 0.30 / 0.35 + set_high_line(65, 0.25, 22)
(released in our third, engine lib_style1) + set_press(3, 50 m, 10 m), cover 0.3, slides off.
Theirs: default, or a habit on all 10 outfield players (set_on_ball_style): short_passer
(target pull 0.6) or long_baller (0.2).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/gegenpress_test")
UP = {"position_defense_ownhalf_factor": 0.30, "position_offense_ownhalf_factor": 0.35}
RUN1 = list(range(10761, 10801))           # pass mark 1: ours gegen/default vs their default
RUN2 = list(range(10801, 10841))           # pass mark 2: ours gegen/default vs their habit
CONTROL = list(range(10841, 10881))        # control: default vs short on a second seed set
JOBS = ([(s, o, "none") for s in RUN1 for o in ("default", "gegen")]
        + [(s, o, h) for s in RUN2 for o in ("default", "gegen") for h in ("short_passer", "long_baller")]
        + [(s, "default", "short_passer") for s in CONTROL])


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
        if theirs != "none":
            for p in range(1, 11):
                u.set_on_ball_style("right", p, theirs)
        return o

    oe.OutfieldEnv.reset = reset
    name = f"{ours}-{theirs}"
    es.STYLES[name] = UP if ours == "gegen" else {}
    (OUT / "npz").mkdir(parents=True, exist_ok=True)
    es.play(name, seed, str(OUT / "npz"))
    return measure(name, seed, ours, theirs)


def measure(name, seed, ours, theirs):
    from manager import high_line_check as h
    h.OUT = OUT
    r = h.measure(name, seed)
    r.update({"ours": ours, "theirs": theirs})
    return r


def ms(d):
    d = np.asarray(d, float)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d)


def verdicts(rows):
    by = {}
    for r in rows:
        by[(r["seed"], r["ours"], r["theirs"])] = r
    L = ["# Gegenpress test: verdicts (pass marks frozen in PREREGISTERED.md)", ""]
    # pass mark 1
    def d1(k):
        return ms([by[s, "gegen", "none"][k] - by[s, "default", "none"][k] for s in RUN1
                   if (s, "gegen", "none") in by and (s, "default", "none") in by])
    checks = [("back line higher", "line_height_def_m", +1, "up"),
              ("regains in their half higher", "regains_their_half", +1, "up"),
              ("team length not longer", "team_length_def_m", +1, "not_up"),
              ("xG against not higher", "xg_against", +1, "not_up"),
              ("xG for not lower", "xg_for", -1, "not_up")]
    ok1 = True
    L.append("## Pass mark 1: gegenpress vs default, their default (40 seeds)")
    for name, k, sign, kind in checks:
        m, se, n = d1(k)
        ok = (m > 2 * se) if kind == "up" else not (sign * m > 2 * se)
        ok1 &= ok
        L.append(f"- {name} ({k}): {m:+.3f} ± {se:.3f} (n={n}) -> {'🟢' if ok else '🔴'}")
    for k in ("gd", "possession", "won_back_10s", "press_dist_m"):
        m, se, n = d1(k)
        L.append(f"- reported, not a pass mark: {k} {m:+.3f} ± {se:.3f} (n={n})")
    L.append(f"\n**Pass mark 1: {'PASS 🟢' if ok1 else 'FAIL 🔴'}**\n")
    # pass mark 2
    def net(r):
        return r["xg_for"] - r["xg_against"]

    def gain(h, seeds=RUN2):
        return {s: net(by[s, "gegen", h]) - net(by[s, "default", h]) for s in seeds
                if (s, "gegen", h) in by and (s, "default", h) in by}
    gs, gl = gain("short_passer"), gain("long_baller")
    ma, sa, na = ms(list(gs.values()))
    both = [s for s in gs if s in gl]
    mb, sb, nb = ms([gs[s] - gl[s] for s in both])
    oka, okb = ma > 2 * sa, mb > 2 * sb
    ml, sl, nl = ms(list(gl.values()))
    L.append("## Pass mark 2: style test (gain = xG difference with gegenpress minus with default, 40 seeds)")
    L.append(f"- (a) gain vs short passer: {ma:+.3f} ± {sa:.3f} (n={na}) -> {'🟢' if oka else '🔴'}")
    L.append(f"- (b) gain vs short passer minus gain vs long ball: {mb:+.3f} ± {sb:.3f} (n={nb}) -> {'🟢' if okb else '🔴'}")
    L.append(f"- reported: gain vs long ball {ml:+.3f} ± {sl:.3f} (n={nl})")
    c = [net(by[s, "default", "short_passer"]) - net(by[s2, "default", "short_passer"])
         for s, s2 in zip(RUN2, CONTROL) if (s, "default", "short_passer") in by and (s2, "default", "short_passer") in by]
    mc, sc, nc = ms(c)
    okc = abs(mc) <= 2 * sc
    L.append(f"- control (default vs short, seed set 1 minus seed set 2, paired by index): {mc:+.3f} ± {sc:.3f} (n={nc}) -> {'within 2 SE 🟢' if okc else 'OUTSIDE 2 SE 🔴'}")
    res = ("PASS 🟢: gegenpress answers the short passer and its edge depends on the habit" if oka and okb else
           "(a) only: gegenpress better against both habits alike (no cycle)" if oka else
           "FAIL 🔴: gegenpress does not answer the short passer")
    L.append(f"\n**Pass mark 2: {res}**")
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
