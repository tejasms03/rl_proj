"""Low block + counter vs human habits: SCREEN (spare seeds, counts nothing), 2026-12-08.

    PYTHONPATH=ops/local/engine_style1:upstream:. nice -n 19 python -m manager.low_block_check --jobs 6

Where does the low-block style stand with today's levers, before Aniketh's fixes? Expected (the
cycle): its gain is larger against the long ball than against the short passer.
Ours (left): default; lb_dial = measured deep block (manager/style_counter.py "deep_block":
own-half 0.95, defence depth 0.45); lb_full = lb_dial + set_marking(CB A slot 2 -> their striker
slot 9) + set_counter on the front three (8, 9, 10), window 4 s (as manager/situation_counter.py).
Theirs: short_passer or long_baller on all 10 outfield players. Game AI 0.95 v 0.95, engine keepers.
Gain(habit) = (xG for - xG against) with the arm minus with default, paired by seed.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

OUT = Path("runs/low_block_screen")
DEEP = {"position_defense_ownhalf_factor": 0.95, "position_defense_depth_factor": 0.45}
OURS = ("default", "lb_dial", "lb_full", "lb_out15", "lb_out25", "lb_out_st", "lb_out25_w8")
# Outlets (2026-12-08, after the first screen): in the deep block the front three stand ~3 m
# ahead of the ball at a regain (default ~21 m), so a counter has no one to pass to. Keep them up
# with set_position_offset(defend=(dx, 0)), metres toward their goal; window = counter window s.
OUTLET = {"lb_out15": ({8: 15, 9: 15, 10: 15}, 4.0), "lb_out25": ({8: 25, 9: 25, 10: 25}, 4.0),
          "lb_out_st": ({8: 10, 9: 25, 10: 10}, 4.0), "lb_out25_w8": ({8: 25, 9: 25, 10: 25}, 8.0)}
THEIRS = ("short_passer", "long_baller")
SEEDS = list(range(10881, 10905))


def _run(job):
    seed, ours, theirs = job
    from manager import engine_styles as es
    from outfield import env as oe
    if not hasattr(oe.OutfieldEnv, "_reset0"):
        oe.OutfieldEnv._reset0 = oe.OutfieldEnv.reset

    def reset(self, *a, **k):
        o = oe.OutfieldEnv._reset0(self, *a, **k)
        u = self._env.unwrapped
        if ours == "lb_full" or ours in OUTLET:
            dx, win = OUTLET.get(ours, ({}, 4.0))
            u.set_marking("left", 2, 9)
            for s in (8, 9, 10):
                u.set_counter("left", s, win)
                if s in dx:
                    u.set_position_offset("left", s, defend=(float(dx[s]), 0.0))
        for p in range(1, 11):
            u.set_on_ball_style("right", p, theirs)
        return o

    oe.OutfieldEnv.reset = reset
    name = f"{ours}-{theirs}"
    es.STYLES[name] = DEEP if ours != "default" else {}
    (OUT / "npz").mkdir(parents=True, exist_ok=True)
    es.play(name, seed, str(OUT / "npz"))
    from manager import high_line_check as h
    h.OUT = OUT
    r = h.measure(name, seed)
    r.update({"ours": ours, "theirs": theirs})
    return r


def summarise(rows):
    by = {(r["seed"], r["ours"], r["theirs"]): r for r in rows}
    net = lambda r: r["xg_for"] - r["xg_against"]
    ms = lambda d: (np.mean(d), np.std(d, ddof=1) / np.sqrt(len(d)), len(d))
    L = [f"# Low-block screen (spare seeds {SEEDS[0]}-{SEEDS[-1]}; arm minus default, same habit, paired by seed)", "",
         "| arm | habit | gain: xG diff (↑) | xG against (↓) | xG for (↑) | line height m | regain x m |",
         "|---|---|---|---|---|---|---|"]
    gains = {}
    for o in OURS[1:]:
        for h in THEIRS:
            ss = [s for s in SEEDS if (s, o, h) in by and (s, "default", h) in by]
            if len(ss) < 2:
                continue
            g = {s: net(by[s, o, h]) - net(by[s, "default", h]) for s in ss}
            gains[o, h] = g
            cells = []
            for k in ("xg_against", "xg_for", "line_height_def_m", "regain_x_m"):
                m, se, _ = ms([by[s, o, h][k] - by[s, "default", h][k] for s in ss])
                cells.append(f"{m:+.2f} ± {se:.2f}")
            m, se, n = ms(list(g.values()))
            L.append(f"| {o} | {h} | {m:+.2f} ± {se:.2f} ({n}) | " + " | ".join(cells) + " |")
    L.append("")
    for o in OURS[1:]:
        if (o, "long_baller") in gains and (o, "short_passer") in gains:
            gl, gs = gains[o, "long_baller"], gains[o, "short_passer"]
            ss = [s for s in gl if s in gs]
            m, se, n = ms([gl[s] - gs[s] for s in ss])
            L.append(f"- {o}: gain vs long ball minus gain vs short passer (the cycle wants > 0): {m:+.3f} ± {se:.3f} (n={n})")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "matches.jsonl"
    rows = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    done = {(r["seed"], r["ours"], r["theirs"]) for r in rows}
    jobs = [(s, o, h) for s in SEEDS for o in OURS for h in THEIRS if (s, o, h) not in done]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            rows.append(r)
            with open(log, "a") as f:
                f.write(json.dumps(r) + "\n")
    s = summarise(rows)
    (OUT / "summary.md").write_text(s + "\n")
    print(s)


if __name__ == "__main__":
    main()
