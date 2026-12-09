"""Are gegen and gegen2 better than GRF's own AI at hard difficulty? (written 2026-12-09, before any counted match)
Pre-registration: runs/vs_plain_ai_test/PREREGISTERED.md (sha256 in frozen.sha256).

    PYTHONPATH=ops/local/engine_habit8:upstream:. nice -n 19 python -m manager.vs_plain_ai_test --jobs 6
    PYTHONPATH=ops/local/engine_habit8:upstream:. nice -n 19 python -m manager.vs_plain_ai_test --smoke   # seed 16200, not counted

Both sides = the engine's own AI at 0.95 (GRF's "hard"), `11_vs_11_stochastic`, engine keepers, full matches.
Theirs: plain AI, no habit, no style. Ours (left), 3 arms on every seed:
  plain  = no style (the same AI as theirs)
  gegen  = registry "gegen";  gegen2 = registry "gegen2"
Counted seeds 16201-16400 (600 matches). Writes runs/vs_plain_ai_test/matches.jsonl (resumes), summary.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

ROOT = Path("runs/vs_plain_ai_test")
SEEDS = list(range(16201, 16401))
ARMS = ("plain", "gegen", "gegen2")
DIFF = 0.95


def _run(job):
    seed, arm, root = job
    from outfield import env as oe
    from manager.style_registry import apply_style, clear_style
    if not hasattr(oe.OutfieldEnv, "_init0"):
        oe.OutfieldEnv._init0 = oe.OutfieldEnv.__init__
        oe.OutfieldEnv._reset0 = oe.OutfieldEnv.reset

    def init(self, *a, config=None, **k):
        config = dict(config or {})
        config["left_team_difficulty"], config["right_team_difficulty"] = DIFF, DIFF
        oe.OutfieldEnv._init0(self, *a, config=config, **k)

    def reset(self, *a, **k):
        o = oe.OutfieldEnv._reset0(self, *a, **k)
        core = self._env.unwrapped
        assert (core._config["left_team_difficulty"], core._config["right_team_difficulty"]) == (DIFF, DIFF), "difficulty not applied"
        clear_style(core, "right")
        if arm == "plain":
            clear_style(core, "left")
        else:
            apply_style(core, arm)
        return o

    oe.OutfieldEnv.__init__ = init
    oe.OutfieldEnv.reset = reset
    from manager import engine_styles as es, high_line_check as h
    out = Path(root)
    name = f"vsai-{arm}"
    es.STYLES[name] = {}
    (out / "npz").mkdir(parents=True, exist_ok=True)
    es.play(name, seed, str(out / "npz"))
    h.OUT = out
    r = h.measure(name, seed)
    r.update({"ours": arm, "theirs": "plain AI"})
    return r


pts = lambda g: 3 if g > 0 else 1 if g == 0 else 0


def cell(v, want):
    v = np.asarray(v, float)
    if len(v) < 2:
        return "n/a", 0.0, 1.0
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    mk = "⚪" if abs(m) < 0.5 * se else ("🟢" if m * want > 0 else "🔴") if abs(m) > 2 * se else ("↗🟢?" if m * want > 0 else "↘🔴?")
    return f"{mk} {m:+.2f} ± {se:.2f} ({len(v)})", m, se


def summarise(root=ROOT):
    R = {(r["ours"], r["seed"]): r for r in map(json.loads, (root / "matches.jsonl").read_text().splitlines())}
    L = ["# Gegen / gegen2 vs GRF's own AI at hard (0.95 v 0.95). Pass marks: PREREGISTERED.md", "",
         "## Each arm's own record vs the plain AI (mean ± SE over matches, n)", "",
         "| our arm | W / D / L | points (want ↑) | goal diff (want ↑) | net xG (want ↑) |", "|---|---|---|---|---|"]
    for arm in ARMS:
        g = [R[(arm, s)] for s in SEEDS if (arm, s) in R]
        gd = [r["gd"] for r in g]
        L.append(f"| {arm} | {sum(x > 0 for x in gd)} / {sum(x == 0 for x in gd)} / {sum(x < 0 for x in gd)} | "
                 f"{cell([pts(x) for x in gd], 1)[0]} | {cell(gd, 1)[0]} | {cell([r['xg_for'] - r['xg_against'] for r in g], 1)[0]} |")
    L += ["", "## Paired by seed: arm minus plain", "",
          "| arm minus plain | points (MAIN, want ↑) | goal diff (want ↑) | net xG (want ↑) | xG against (want ↓) |", "|---|---|---|---|---|"]
    verdict = {}
    for arm in ("gegen", "gegen2"):
        pr = [(R[(arm, s)], R[("plain", s)]) for s in SEEDS if (arm, s) in R and ("plain", s) in R]
        p = cell([pts(a["gd"]) - pts(b["gd"]) for a, b in pr], 1)
        n = cell([(a["xg_for"] - a["xg_against"]) - (b["xg_for"] - b["xg_against"]) for a, b in pr], 1)
        L.append(f"| {arm} | {p[0]} | {cell([a['gd'] - b['gd'] for a, b in pr], 1)[0]} | {n[0]} | "
                 f"{cell([a['xg_against'] - b['xg_against'] for a, b in pr], -1)[0]} |")
        verdict[arm] = (p[1] > 2 * p[2], n[1] > 2 * n[2], len(pr))
    plain_gd = cell([R[("plain", s)]["gd"] for s in SEEDS if ("plain", s) in R], 1)
    L += ["", "## Verdicts (pass marks frozen in PREREGISTERED.md)", ""]
    for arm, (p_ok, n_ok, n) in verdict.items():
        L.append(f"- **{arm}**: P1 points better by > 2 SE: {'PASS 🟢' if p_ok else 'not passed'}; "
                 f"P2 net xG better by > 2 SE: {'PASS 🟢' if n_ok else 'not passed'} (n={n})")
    ctrl = abs(plain_gd[1]) <= 2 * plain_gd[2]
    L.append(f"- **control** (plain v plain goal diff within 2 SE of 0): {plain_gd[0]} -> {'OK 🟢' if ctrl else 'FAILED 🔴: left/right not even, verdicts unsafe'}")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--smoke", action="store_true", help="seed 16200, all 3 arms, to runs/vs_plain_ai_smoke (not counted)")
    a = p.parse_args()
    root = Path("runs/vs_plain_ai_smoke") if a.smoke else ROOT
    seeds = [16200] if a.smoke else SEEDS
    root.mkdir(parents=True, exist_ok=True)
    f = root / "matches.jsonl"
    done = {(r["seed"], r["ours"]) for r in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
    jobs = [(s, arm, str(root)) for s in seeds for arm in ARMS if (s, arm) not in done]
    total = len(seeds) * len(ARMS)
    print(f"{total - len(jobs)} of {total} done", flush=True)
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = [pool.submit(_run, j) for j in jobs]
        for k, fu in enumerate(concurrent.futures.as_completed(futs), 1):
            with open(f, "a") as fh:
                fh.write(json.dumps(fu.result()) + "\n")
            print(f"{total - len(jobs) + k} of {total} done", flush=True)
    if not a.smoke:
        s = summarise()
        (ROOT / "summary.md").write_text(s + "\n")
        print(s)


if __name__ == "__main__":
    main()
