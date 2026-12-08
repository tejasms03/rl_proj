"""Scout on the hard-AI team: can the game AI's style be read, and who is their danger? (2026-12-07)

    PYTHONPATH=upstream:. python -m manager.readability_ai shape --jobs 4
    PYTHONPATH=upstream:. python -m manager.readability_ai record --matches-per-style 20 --jobs 8 --out runs/readability_ai
    PYTHONPATH=upstream:. python -m manager.readability_ai fit --data runs/readability_ai

Brief: docs/handoff/scout_ai/brief.md. Both teams are the game's AI at 0.95 (AIManagerEnv); the
right team plays one of the 7 engine styles for the whole match, we play `compact` all match (as
the manager does). A Scout watches our raw observation only (through `_track`); every `--window`
env steps one row: features, valid, open share, danger ids and features.

shape: one match each for narrow, wide, deep_block, default (seed 5999): the scout's width and
height must move in the measured directions (narrow < wide, deep_block < default) before
anything is recorded.

fit: as `manager.readability.fit` (split by match, nearest centroid / softmax chosen by CV inside
the training matches, shuffled-label control, SE by match), 7 classes (chance 1/7), 6-class with
PAIR merged, plus the danger checks (marks 4-5) and the role mix of danger #1.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import re
import time
from pathlib import Path

import numpy as np

from manager.readability import (N_SHUFFLES, TRAIN_SHARE, Centroid, Softmax, by_match, inner_cv,
                                 make, standardise)
from manager.scouting import DANGER_K, DANGER_NAMES, FEATURE_NAMES, WINDOW

# manager.ai_env.NAMES, in index order (checked against it in `record`; kept literal so `fit`
# runs without the engine)
STYLES = ("default", "deep_block", "compact", "narrow", "wide", "press_low", "press_high")
PAIR = ("compact", "deep_block")       # both sit deep: expected confusion (brief 1)
OURS = "compact"
SEED0 = 5001                           # seeds below are taken on the main machine (brief 3.4)
SHAPE_SEED = 5999
SHAPE_STYLES = ("narrow", "wide", "deep_block", "default")
ROLE_NAMES = {0: "GK", 1: "CB", 2: "LB", 3: "RB", 4: "DM", 5: "CM", 6: "LM", 7: "RM", 8: "AM", 9: "CF"}
LEAK = r"sides\[1\]|plan|sampler|info|\btheir\b|opponent|ai_env"


# ---------------------------------------------------------------- record

def seed_of(style_i: int, k: int, n: int) -> int:
    return style_i * n + k + SEED0


def play(theirs: str, seed: int, window: int, scenario: str = "11_vs_11_stochastic") -> dict:
    from manager.ai_env import NAMES, AIManagerEnv
    from manager.scouting import Scout

    assert tuple(NAMES) == STYLES, (NAMES, STYLES)

    class ScoutedEnv(AIManagerEnv):
        """AIManagerEnv whose per-step bookkeeping also feeds a Scout our raw observation."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.scout = Scout(window)
            self.rows = []
            self.span = []                     # diagnostic only: style_counter's width measure

        def _track(self, raw):
            super()._track(raw)
            self.scout.update(raw)
            if int(raw["ball_owned_team"]) == 0 and int(raw["game_mode"]) == 0:
                y = np.asarray(raw["right_team"])[1:, 1]
                self.span.append(float((y.max() - y.min()) * 83.6))
            n = self.env.steps
            if n > 0 and n % window == 0:
                s = self.scout
                ids, feats = s.danger()
                b = s._rows()
                roles = np.asarray(raw["right_team_roles"])
                self.rows.append({
                    "index": n // window - 1, "valid": bool(s.valid()),
                    "open_share": round(float(b[:, 0].mean()), 3),
                    "features": [round(float(v), 5) for v in s.features()],
                    "danger_ids": [int(i) for i in ids],
                    "danger": [[round(float(v), 4) for v in row] for row in feats],
                    "danger_roles": [int(roles[i]) if i >= 0 else -1 for i in ids]})

    env = ScoutedEnv(scenario, seed=seed, opponent=theirs)
    cfg = env.env.config
    diff = (cfg["left_team_difficulty"], cfg["right_team_difficulty"])
    assert diff[0] == diff[1], f"unequal team difficulty {diff}"
    t0 = time.time()
    env.reset(seed=seed)
    env.scout.reset()
    k = NAMES.index(OURS)
    while True:
        _, _, term, trunc, info = env.step({"tactic": np.array([k])})
        if term or trunc:
            break
    env.close()
    s = info["score"]
    return {"theirs": theirs, "ours": OURS, "seed": seed, "window": window, "difficulty": list(diff),
            "goals_for": int(s[0]), "goals_against": int(s[1]), "steps": int(env.env.steps),
            "secs": round(time.time() - t0, 1),
            "span_def": round(float(np.mean(env.span)), 2) if env.span else None, "windows": env.rows}


def _run(job):
    return play(*job)


def _pool(jobs, n):
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(n, mp_context=ctx) as pool:
        yield from pool.map(_run, jobs)


def record(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "matches.jsonl"
    done = {json.loads(line)["seed"] for line in open(path)} if path.exists() else set()
    jobs = [(st, seed_of(i, k, args.matches_per_style), args.window)
            for i, st in enumerate(STYLES) for k in range(args.matches_per_style)]
    jobs = [j for j in jobs if j[1] not in done]
    print(f"{len(jobs)} matches to play ({len(done)} already saved in {path})", flush=True)
    for r in (_pool(jobs, args.jobs) if jobs else ()):
        w = r["windows"]
        n1 = [x["danger_ids"][0] for x in w if x["valid"]]
        print(f"seed {r['seed']} theirs {r['theirs']:<10} {r['goals_for']}-{r['goals_against']} "
              f"valid windows {sum(x['valid'] for x in w)}/{len(w)} "
              f"danger#1 found {sum(i >= 0 for i in n1)}/{len(n1)} {r['secs']} s", flush=True)
        with open(path, "a") as f:
            f.write(json.dumps(r) + "\n")


def probe(args):
    """Diagnostic: one match through AIManagerEnv (we play compact), printing every --every env
    steps who has the ball and how long the play has been frozen (ball and ownership unchanged)."""
    from manager.ai_env import NAMES, AIManagerEnv

    class Probe(AIManagerEnv):
        def _track(self, raw):
            super()._track(raw)
            n = self.env.steps
            key = (int(raw["ball_owned_team"]), int(raw["ball_owned_player"]), int(raw["game_mode"]),
                   tuple(np.round(np.asarray(raw["ball"])[:2], 3)))
            self.frozen = self.frozen + 1 if key == getattr(self, "last", None) else 0
            self.last = key
            self.max_frozen = max(getattr(self, "max_frozen", 0), self.frozen)
            if n % args.every == 0:
                t, j, mode, (bx, by) = key
                roles = raw["left_team_roles"] if t == 0 else raw["right_team_roles"] if t == 1 else None
                role = ROLE_NAMES.get(int(roles[j]), "?") if roles is not None and j >= 0 else "-"
                kpos = np.asarray(raw["left_team"])[0, :2] * (54.4, 83.6)
                print(f"step {n:4d} mode {mode} owner team {t:2d} player {j:2d} ({role}) "
                      f"ball ({bx * 54.4:6.1f}, {by * 83.6:5.1f}) m  our keeper ({kpos[0]:6.1f}, {kpos[1]:5.1f}) m  "
                      f"frozen {self.frozen} steps  score {tuple(int(v) for v in raw['score'])}", flush=True)

    env = Probe(seed=args.seed, opponent=args.style)
    env.frozen = 0
    env.reset(seed=args.seed)
    k = NAMES.index(OURS)
    while True:
        _, _, term, trunc, _ = env.step({"tactic": np.array([k])})
        if term or trunc:
            break
    env.close()
    print(f"longest frozen stretch: {env.max_frozen} steps ({env.max_frozen / 10:.0f} s)")


def _sc_play(job):
    from manager.style_counter import play as sc_play
    return sc_play(*job)


def shape(args):
    """Blocker check (plan step 7): styles must reach the engine and the frame must be right.
    Also prints style_counter's width measure (span of rows 1-10 while defending) for the same
    matches, and, with --config-path, narrow / wide played through style_counter's own path
    (tactics set in the env config) for comparison."""
    j = FEATURE_NAMES.index
    res = {r["theirs"]: r for r in _pool([(s, SHAPE_SEED, WINDOW) for s in SHAPE_STYLES], args.jobs)}
    m = {}
    for s in SHAPE_STYLES:
        w = [x["features"] for x in res[s]["windows"] if x["valid"]]
        m[s] = (np.mean([f[j("their_width_def")] for f in w]), np.mean([f[j("their_height_def")] for f in w]))
        print(f"{s:<11} width_def {m[s][0]:5.1f} m   height_def {m[s][1]:5.1f} m   "
              f"span_def {res[s]['span_def']:5.1f} m   ({len(w)} valid windows, {res[s]['secs']} s)")
    if args.config_path:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(2, mp_context=ctx) as pool:
            for r in pool.map(_sc_play, [(OURS, s, SHAPE_SEED) for s in ("narrow", "wide")]):
                print(f"config path (style_counter.play, left {OURS}): right {r['right']:<7} "
                      f"def_width_right (span) {r['def_width_right']:5.1f} m   "
                      f"def_height_right {r['def_height_right']:5.1f} m")
    ok_w = m["narrow"][0] < m["wide"][0]
    ok_h = m["deep_block"][1] < m["default"][1]
    print(f"width  narrow < wide:        {'PASS' if ok_w else 'FAIL'}")
    print(f"height deep_block < default: {'PASS' if ok_h else 'FAIL'}")
    print("shape check: " + ("PASS" if ok_w and ok_h else "FAIL - stop: build or frame is wrong"))


# ---------------------------------------------------------------- fit

def load(data: Path):
    rows = [json.loads(line) for line in open(data / "matches.jsonl")]
    X, y, m, wi = [], [], [], []
    for r in rows:
        for w in r["windows"]:
            if w["valid"]:
                X.append(w["features"])
                y.append(STYLES.index(r["theirs"]))
                m.append(r["seed"])
                wi.append(w["index"])
    return rows, np.asarray(X, float), np.asarray(y), np.asarray(m), np.asarray(wi)


def split(rows):
    train, test = set(), set()
    for st in STYLES:
        seeds = sorted(r["seed"] for r in rows if r["theirs"] == st)
        n_tr = int(round(TRAIN_SHARE * len(seeds)))
        train |= set(seeds[:n_tr])
        test |= set(seeds[n_tr:])
    return train, test


def leak_check() -> list[str]:
    src = (Path(__file__).parent / "scouting.py").read_text()
    pat = re.compile(LEAK)
    return [f"{i + 1}: {line.strip()}" for i, line in enumerate(src.splitlines()) if pat.search(line)]


def _ms(x):
    x = np.asarray(x, float)
    return (x.mean(), x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan, len(x))


def danger_checks(rows):
    """Mark 4: same #1 in consecutive valid windows (pairs where both have a #1), per-match share,
    SE across matches. Mark 5: #1 is AM/CF, per-match share of valid windows with a #1."""
    stable, forward, no1, pairs_skipped = [], [], 0, 0
    roles = {}
    for r in rows:
        w = {x["index"]: x for x in r["windows"] if x["valid"]}
        same = []
        for i in sorted(w):
            if i + 1 in w:
                a, b = w[i]["danger_ids"][0], w[i + 1]["danger_ids"][0]
                if a >= 0 and b >= 0:
                    same.append(a == b)
                else:
                    pairs_skipped += 1
        if same:
            stable.append(np.mean(same))
        fw = []
        for x in w.values():
            if x["danger_ids"][0] < 0:
                no1 += 1
                continue
            role = x["danger_roles"][0]
            roles[role] = roles.get(role, 0) + 1
            fw.append(role in (8, 9))
        if fw:
            forward.append(np.mean(fw))
    return _ms(stable), _ms(forward), roles, no1, pairs_skipped


def fit(args):
    data = Path(args.data)
    rows, X, y, m, wi = load(data)
    k = len(STYLES)
    train, test = split(rows)
    assert not train & test
    tr, te = np.isin(m, list(train)), np.isin(m, list(test))
    (name, lam), cv = inner_cv(X[tr], y[tr], m[tr], k)
    Xtr, Xte = standardise(X[tr], X[te])
    models = {"centroid": Centroid().fit(Xtr, y[tr], k),
              "softmax": Softmax(lam if name == "softmax" else 1e-2).fit(Xtr, y[tr], k)}
    pred = {n: mdl.predict(Xte) for n, mdl in models.items()}
    p = pred[name]
    ok_all = p == y[te]
    pair = [STYLES.index(s) for s in PAIR]
    ok_pair = ok_all | (np.isin(p, pair) & np.isin(y[te], pair))
    a_all, a_pair = by_match(ok_all, m[te]), by_match(ok_pair, m[te])

    rng = np.random.default_rng(0)
    tr_seeds = np.unique(m[tr])
    lab = {s: y[tr][m[tr] == s][0] for s in tr_seeds}
    shuffled = np.zeros(N_SHUFFLES)
    for j in range(N_SHUFFLES):
        perm = dict(zip(tr_seeds, rng.permutation([lab[s] for s in tr_seeds])))
        ys = np.array([perm[s] for s in m[tr]])
        shuffled[j] = by_match(make(name, lam).fit(Xtr, ys, k).predict(Xte) == y[te], m[te])[0]
    sh_m, sh_sd = shuffled.mean(), shuffled.std(ddof=1)
    sh_se = sh_sd / np.sqrt(N_SHUFFLES)

    stab, fwd, roles, no1, skipped = danger_checks(rows)
    leaks = leak_check()
    thr, dthr = args.mark, args.danger_mark
    marks = [
        ("1. Leakage control: shuffled-label accuracy within 2 SE of 1/7",
         abs(sh_m - 1 / k) <= 2 * sh_se,
         f"{sh_m:.1%} ± {sh_se:.1%} (mean of {N_SHUFFLES} shuffles by match, SE across shuffles; "
         f"one shuffle: SD {sh_sd:.1%}); leak grep on scouting.py: "
         f"{'no matches' if not leaks else leaks}"),
        (f"2. Readable: 7-class test accuracy ≥ {thr:.0%}", a_all[0] >= thr,
         f"{a_all[0]:.1%} ± {a_all[1]:.1%} ({a_all[2]} test matches, {int(te.sum())} windows; chance 14%)"),
        (f"3. Readable except the pair: 6-class ({' + '.join(PAIR)} merged) ≥ {thr:.0%}",
         a_pair[0] >= thr, f"{a_pair[0]:.1%} ± {a_pair[1]:.1%}"),
        (f"4. Danger stable: same #1 in consecutive valid windows ≥ {dthr:.0%}", stab[0] >= dthr,
         f"{stab[0]:.1%} ± {stab[1]:.1%} ({stab[2]} matches, all; pairs without a #1 skipped: {skipped})"),
        (f"5. Danger attackers: #1 is AM or CF ≥ {dthr:.0%}", fwd[0] >= dthr,
         f"{fwd[0]:.1%} ± {fwd[1]:.1%} ({fwd[2]} matches, all; valid windows without a #1: {no1})"),
    ]
    W = rows[0]["window"]
    L = [f"# Scout on the hard-AI team ({len(rows)} matches, window {W} steps = {W / 10:.0f} s; "
         f"we play {OURS}, both sides difficulty {rows[0]['difficulty']})\n",
         "## 1. Pass marks\n", "| mark | result | value |", "|---|---|---|"]
    L += [f"| {t} | {'🟢' if ok else '🔴'} | {v} |" for t, ok, v in marks]
    cvtxt = ", ".join(f"{n}{'' if l is None else f' λ={l:g}'}: {s:.1%}" for (n, l), s in cv.items())
    L += ["", f"Classifier chosen by 5-fold CV over training matches: "
          f"**{name}{'' if lam is None else f', λ = {lam:g}'}**. Inner CV accuracy: {cvtxt}.",
          "Other classifier on the test set (not used for the marks): " +
          ", ".join(f"{n} {by_match(pred[n] == y[te], m[te])[0]:.1%}" for n in pred if n != name) + ".",
          f"Split by match: first 70% of each style's matches by seed train ({len(train)}), the rest "
          f"test ({len(test)}). The 6-class figure counts a {PAIR[0]}/{PAIR[1]} mix-up in the 7-class "
          "predictions as correct (no retraining). Danger marks use all matches (no fitting).", ""]

    L += ["## 2. Confusion matrix (test windows; rows = true style, columns = predicted)\n",
          "| true \\ predicted | " + " | ".join(STYLES) + " | accuracy |", "|---|" + "---|" * (k + 1)]
    for c in range(k):
        cnt = [int(np.sum((y[te] == c) & (p == d))) for d in range(k)]
        L.append(f"| {STYLES[c]} | " + " | ".join(str(v) for v in cnt) +
                 f" | {cnt[c] / max(1, sum(cnt)):.0%} |")

    L += ["", "## 3. Features: mean ± SE per style (all matches; match means, SE across matches)\n",
          "| feature | " + " | ".join(STYLES) + " |", "|---|" + "---|" * k]
    seeds = np.unique(m)
    style_of = {s: y[m == s][0] for s in seeds}
    fm = {}
    for j, fn in enumerate(FEATURE_NAMES):
        cells = []
        for c in range(k):
            mm = np.array([X[m == s, j].mean() for s in seeds if style_of[s] == c])
            fm[fn, c] = mm.mean()
            se = mm.std(ddof=1) / np.sqrt(len(mm)) if len(mm) > 1 else np.nan
            cells.append(f"{mm.mean():.2f} ± {se:.2f}")
        L.append(f"| {fn} | " + " | ".join(cells) + " |")
    S = STYLES.index
    h_ok = fm["their_height_def", S("deep_block")] < fm["their_height_def", S("default")]
    w_ok = fm["their_width_def", S("narrow")] < fm["their_width_def", S("wide")]
    L += ["", f"Sign check (brief 3.3): their_height_def deep_block "
          f"{fm['their_height_def', S('deep_block')]:.1f} m < default "
          f"{fm['their_height_def', S('default')]:.1f} m: {'🟢' if h_ok else '🔴 SIGN WRONG'}. "
          f"Width: narrow {fm['their_width_def', S('narrow')]:.1f} m < wide "
          f"{fm['their_width_def', S('wide')]:.1f} m: {'🟢' if w_ok else '🔴'}.", ""]

    L += ["## 4. Danger readout\n", "Role of danger #1 (valid windows with a #1, all matches):\n",
          "| role | windows | share |", "|---|---|---|"]
    tot = sum(roles.values())
    for role, n in sorted(roles.items(), key=lambda t: -t[1]):
        L.append(f"| {ROLE_NAMES.get(role, role)} ({role}) | {n} | {n / max(1, tot):.1%} |")
    back = sum(n for r_, n in roles.items() if r_ in (1, 2, 3)) / max(1, tot)
    L.append(f"\nCB/LB/RB as #1: {back:.1%} ({'over 20%: design problem (brief 3.9)' if back > 0.2 else 'under 20%'}).")
    L += ["", "Danger #1 features, mean per style (valid windows with a #1):\n",
          "| style | " + " | ".join(DANGER_NAMES) + " |", "|---|" + "---|" * len(DANGER_NAMES)]
    for st in STYLES:
        d = [x["danger"][0] for r in rows if r["theirs"] == st for x in r["windows"]
             if x["valid"] and x["danger_ids"][0] >= 0]
        L.append(f"| {st} | " + " | ".join(f"{v:.2f}" for v in (np.mean(d, 0) if d else [np.nan] * 4)) + " |")

    L += ["", "## 5. Accuracy by window index (test set) and windows dropped by the open-play rule\n",
          "| window | test accuracy | SE | test windows | dropped (all matches) | mean open share |",
          "|---|---|---|---|---|---|"]
    allw = [w for r in rows for w in r["windows"]]
    for i in sorted({w["index"] for w in allw}):
        sel = wi[te] == i
        acc = ok_all[sel].mean() if sel.any() else np.nan
        se = np.sqrt(acc * (1 - acc) / sel.sum()) if sel.any() else np.nan
        ws = [w for w in allw if w["index"] == i]
        L.append(f"| {i} | {acc:.1%} | {se:.1%} | {int(sel.sum())} | "
                 f"{sum(not w['valid'] for w in ws)} / {len(ws)} | "
                 f"{np.mean([w['open_share'] for w in ws]):.2f} |")
    dropped = sum(not w["valid"] for w in allw)
    gd = np.array([r["goals_for"] - r["goals_against"] for r in rows])
    L += ["", f"Dropped by the ≥ 50% open-play rule: {dropped} of {len(allw)} windows "
          f"({dropped / max(1, len(allw)):.1%}).",
          f"Time per match: {np.mean([r['secs'] for r in rows]):.1f} s (mean wall time per process). "
          f"Goal difference ({OURS} vs each style): {gd.mean():+.2f} ± {gd.std(ddof=1) / np.sqrt(len(gd)):.2f}.",
          "", "## 6. Changes from the brief\n", "(filled in by hand after the run)", ""]
    (data / "REPORT.md").write_text("\n".join(L))
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--matches-per-style", type=int, default=20)
    r.add_argument("--jobs", type=int, default=8)
    r.add_argument("--window", type=int, default=WINDOW)
    r.add_argument("--out", default="runs/readability_ai")
    s = sub.add_parser("shape")
    s.add_argument("--jobs", type=int, default=4)
    s.add_argument("--config-path", action="store_true", help="also play narrow/wide via style_counter")
    q = sub.add_parser("probe")
    q.add_argument("--style", default="press_high")
    q.add_argument("--seed", type=int, default=5007)
    q.add_argument("--every", type=int, default=150)
    f = sub.add_parser("fit")
    f.add_argument("--data", default="runs/readability_ai")
    f.add_argument("--mark", type=float, default=0.7, help="style accuracy pass mark (PREREGISTERED.md)")
    f.add_argument("--danger-mark", type=float, default=0.6, help="danger pass marks (PREREGISTERED.md)")
    a = p.parse_args()
    {"record": record, "shape": shape, "fit": fit, "probe": probe}[a.cmd](a)


if __name__ == "__main__":
    main()
