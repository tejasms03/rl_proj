"""Evaluate the v2 manager against fixed arms, paired by (seed, habit, gap) (brief §2.3).

    PYTHONPATH=ops/local/engine_mv1:upstream:. nice -n 19 $PY -m manager.v2.eval \
        --ckpt runs/manager_v2/v1a/ckpt_0034.pt --seeds 15800 15899 --out runs/manager_v2/eval_v1a_34
    ... --control runs/manager_v2/v1a_shuffled/ckpt_0034.pt   # adds the shuffled-observation arm
    ... --summary-only                                         # rewrite summary.md from matches.jsonl

Seed k of the list plays habit x gap combo k % 15 (all 15 rotated); with --all-combos every seed
plays all 15 combos (the counted test: 100 seeds x 15 = 1500 paired matches per arm, Tejas
2026-12-08). Restarting skips matches already in matches.jsonl. The control arm sees, at each
decision, the manager arm's observation from the next seed's match with the same combo (same
features, wrong match); it runs after the manager arm. --arms picks the arms (default: all five).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
from pathlib import Path

import numpy as np

from manager.v2.env import CHOICES, GAPS, HABITS
from manager.v2.train import HABITS as _H
COMBOS = [(h, g) for g in ("weaker", "equal", "stronger") for h in _H]  # v2 eval: fixed gaps (18 combos)

ARMS = ("manager", "always_default", "always_gegen2", "always_lowblock_cp", "random_choice", "hand_rule", "reader", "rule_keep", "rule_chase")
FIXED = {"always_default": "default", "always_gegen2": "gegen2", "always_lowblock_cp": "lowblock_cp",
         "random_choice": "random", "hand_rule": "hand", "reader": "reader", "rule_keep": "rule_keep", "rule_chase": "rule_chase"}


def _job(j):
    from manager.v2.play import play_match
    r = play_match(j)
    r["obs"] = r.pop("real_obs").tolist()       # kept for the control arm
    r.pop("logp")
    return r


def load_weights(path):
    import torch

    from manager.v2.train import mlp, np_weights
    pi = mlp(len(CHOICES))
    pi.load_state_dict(torch.load(path, weights_only=False)["pi"])
    return np_weights(pi)


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "matches.jsonl"
    done = {}
    if f.exists():
        for l in f.read_text().splitlines():
            r = json.loads(l)
            done[(r["seed"], r["theirs"], r["gap"], r["arm"])] = r
    seeds = list(range(a.seeds[0], a.seeds[1] + 1))
    combos = {s: (COMBOS if a.all_combos else [COMBOS[k % len(COMBOS)]]) for k, s in enumerate(seeds)}
    w = load_weights(a.ckpt) if "manager" in a.arms else None

    def job(s, hg, arm):
        h, g = hg
        j = {"seed": s, "theirs": h, "gap": g, "label": arm, "rng": 1}
        if arm == "manager":
            j.update(arm="net", weights=w, greedy=True)
        elif arm == "reader":
            j.update(arm="reader", model=json.loads(Path("runs/manager_v2/reader/model.json").read_text()))
        else:
            j["arm"] = FIXED[arm]
        return j

    phases = [[job(s, hg, arm) for s in seeds for hg in combos[s] for arm in a.arms
               if (s, *hg, arm) not in done]]
    ctx = multiprocessing.get_context("spawn")
    for ph in range(2):
        jobs = phases[0] if ph == 0 else []
        if ph == 1 and a.control:
            wc = load_weights(a.control)
            for k, s in enumerate(seeds):
              for h, g in combos[s]:
                if (s, h, g, "control_shuffled") in done:
                    continue
                other = done.get((seeds[(k + 1) % len(seeds)], h, g, "manager"))
                if other is None:      # the next seed's match was not played with this combo
                    other = next(v for (ss, hh, gg, aa), v in done.items() if aa == "manager" and ss != s)
                jobs.append({"seed": s, "theirs": h, "gap": g, "label": "control_shuffled", "arm": "net",
                             "weights": wc, "greedy": True, "rng": 1,
                             "fake_obs": np.asarray(other["obs"], np.float32)})
        total = len(jobs)
        if not total:
            continue
        with ctx.Pool(a.jobs, maxtasksperchild=1) as pool, open(f, "a") as fh:
            for n, r in enumerate(pool.imap_unordered(_job, jobs), 1):
                done[(r["seed"], r["theirs"], r["gap"], r["arm"])] = r
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                print(f"{n} of {total} done ({r['arm']} {r['seed']} {r['theirs']} {r['gap']}: "
                      f"{r['goals_for']}-{r['goals_against']})", flush=True)


def ms(v):
    v = np.asarray(v, float)
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")), len(v)


def mark(m, se, want_up=True):
    if not np.isfinite(se) or se == 0:
        return ""
    z = m / se if want_up else -m / se
    if abs(m) < 0.5 * se:
        return "⚪"
    if z > 2:
        return "🟢"
    if z < -2:
        return "🔴"
    return "↗🟢?" if z > 0 else "↘🔴?"


MEASURES = (("points", True), ("goal_diff", True), ("goals_against", False), ("xg_for", True),
            ("xg_against", False), ("net_xg", True))


def val(r, k):
    if k == "goal_diff":
        return r["goals_for"] - r["goals_against"]
    if k == "net_xg":
        return r["xg_for"] - r["xg_against"]
    return r[k]


def summarise(out: Path) -> str:
    rows = [json.loads(l) for l in (out / "matches.jsonl").read_text().splitlines()]
    by = {}
    for r in rows:
        by.setdefault((r["seed"], r["theirs"], r["gap"]), {})[r["arm"]] = r
    arms = [x for x in ARMS + ("control_shuffled",) if any(x in v for v in by.values())]
    L = [f"# Manager v2 evaluation ({out}; paired by (seed, habit, gap), mean ± SE over matches)", ""]
    L += ["## Per arm (mean ± SE, n = matches)", "",
          "| arm | n | " + " | ".join(f"{k} (want {'↑' if u else '↓'})" for k, u in MEASURES) + " |",
          "|---|---|" + "---|" * len(MEASURES)]
    for arm in arms:
        rs = [v[arm] for v in by.values() if arm in v]
        cells = []
        for k, _ in MEASURES:
            m, se, n = ms([val(r, k) for r in rs])
            cells.append(f"{m:.2f} ± {se:.2f}")
        L.append(f"| {arm} | {len(rs)} | " + " | ".join(cells) + " |")
    for ref in ("manager", "control_shuffled"):
        if ref not in arms:
            continue
        L += ["", f"## {ref} − each arm (paired)", "",
              "| vs arm | n | " + " | ".join(f"{k} (want {'↑' if u else '↓'})" for k, u in MEASURES) + " |",
              "|---|---|" + "---|" * len(MEASURES)]
        for arm in arms:
            if arm == ref:
                continue
            pr = [v for v in by.values() if ref in v and arm in v]
            cells = []
            for k, up in MEASURES:
                m, se, n = ms([val(v[ref], k) - val(v[arm], k) for v in pr])
                cells.append(f"{m:+.2f} ± {se:.2f} {mark(m, se, up)}")
            L.append(f"| {arm} | {len(pr)} | " + " | ".join(cells) + " |")
    for ref, arm in (("manager", "always_gegen2"), ("manager", "random_choice"), ("control_shuffled", "always_gegen2"), ("hand_rule", "always_gegen2"), ("reader", "always_gegen2"), ("rule_keep", "always_gegen2"), ("rule_chase", "always_gegen2")):
        if ref in arms and arm in arms:
            per_seed = {}
            for (sd, h, g), v in by.items():
                if ref in v and arm in v:
                    per_seed.setdefault(sd, []).append(v[ref]["points"] - v[arm]["points"])
            if len(per_seed) > 1:
                m, se, n = ms([np.mean(x) for x in per_seed.values()])
                L += ["", f"Check, {ref} − {arm} points with SE over seeds (mean of each seed's matches): "
                      f"{m:+.3f} ± {se:.3f} (n={n} seeds, {sum(len(x) for x in per_seed.values())} matches)."]
    if "manager" in arms:
        L += ["", "## manager − always_gegen, points, by gap and by habit (paired)", "",
              "| group | n | points diff (want ↑) |", "|---|---|---|"]
        for key, groups in (("gap", GAPS), ("theirs", HABITS)):
            for g in groups:
                pr = [v for k, v in by.items() if "manager" in v and "always_gegen2" in v and
                      (k[2] if key == "gap" else k[1]) == g]
                if len(pr) > 1:
                    m, se, n = ms([v["manager"]["points"] - v["always_gegen2"]["points"] for v in pr])
                    L.append(f"| {g} | {n} | {m:+.2f} ± {se:.2f} {mark(m, se)} |")
        # when it switches: style chosen vs score state and time
        cnt = {}
        for v in by.values():
            r = v.get("manager")
            if not r:
                continue
            for (gd, step), s in zip(r["states"], r["styles"]):
                st = "ahead" if gd > 0 else "level" if gd == 0 else "behind"
                tb = "0-30 min" if step < 1000 else "30-60 min" if step < 2000 else "60-90 min"
                cnt.setdefault((st, tb), np.zeros(len(CHOICES)))[s] += 1
        L += ["", "## manager: style chosen by score and time (share of decisions; counts are decisions, not samples)", "",
              "| score | time | decisions | " + " | ".join(CHOICES) + " |", "|---|---|---|" + "---|" * len(CHOICES)]
        for st in ("behind", "level", "ahead"):
            for tb in ("0-30 min", "30-60 min", "60-90 min"):
                c = cnt.get((st, tb))
                if c is not None:
                    L.append(f"| {st} | {tb} | {int(c.sum())} | " + " | ".join(f"{x / c.sum():.0%}" for x in c) + " |")
        sw = [v["manager"]["switches"] for v in by.values() if "manager" in v]
        L += ["", f"Manager switches per match: {np.mean(sw):.1f} (n={len(sw)} matches)."]
    s = "\n".join(L) + "\n"
    (out / "summary.md").write_text(s)
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--control")
    p.add_argument("--seeds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", required=True)
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--all-combos", action="store_true", help="every seed plays all 15 habit x gap combos")
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    a = p.parse_args()
    assert a.jobs <= 6
    lo, hi = a.seeds
    assert not (lo <= 9256 and hi >= 9001), "9001-9256 are the final manager test"
    if not a.summary_only:
        run(a)
    print(summarise(Path(a.out)))


if __name__ == "__main__":
    main()
