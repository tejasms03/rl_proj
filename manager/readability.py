"""Can the opponent's style be read from the scouting statistics? (2026-12-03)

    PYTHONPATH=upstream:. python -m manager.readability record --matches-per-style 20 --jobs 8 --out runs/readability
    PYTHONPATH=upstream:. python -m manager.readability fit --data runs/readability

record: per opponent style, N matches. Opponent (right) = rule-based team (dials) on that preset
for the whole match; our side (left) = rule-based team (dials) on a preset drawn per match from
the match seed. A Scout runs on our raw view only; every `--window` steps (non-overlapping) one
row: the window's features, or a note that the open-play rule dropped it. One JSON line per match
in matches.jsonl; reruns skip finished seeds.

fit: split BY MATCH (first 70% of each style's matches by seed train, the rest test),
standardise with training statistics, nearest centroid and softmax regression (numpy), settings
chosen by cross-validation inside the training matches only, test set scored once. Writes
REPORT.md in the data folder. Brief: docs/handoff/scouting/brief.md.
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

from manager.scouting import FEATURE_NAMES, WINDOW

STYLES = ("high_press", "low_block", "possession", "counter", "wing_play", "false_nine")
PAIR = ("possession", "wing_play")   # same team shape measured (runs/tactic_shape)
SEED0 = 1001
TRAIN_SHARE = 0.7
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0)
INNER_FOLDS = 5
N_SHUFFLES = 100


# ---------------------------------------------------------------- record

def seed_of(style_i: int, k: int, n: int) -> int:
    return style_i * n + k + SEED0


def our_tactic(seed: int) -> str:
    return STYLES[int(np.random.default_rng(seed).integers(len(STYLES)))]


def play(theirs: str, seed: int, window: int, scenario: str) -> dict:
    from manager.scouting import Scout
    from manager.scripted_team import FixedPlan, ScriptedTeam
    from outfield.env.two_team import TwoTeamEnv

    ours = our_tactic(seed)
    env = TwoTeamEnv(scenario, seed=seed, config={"ball_magnet": True},
                     left=dict(sampler=FixedPlan(ours)), right=dict(sampler=FixedPlan(theirs)))
    # the difficulty scales every player's stats on that team: both sides must be equal
    diff = (env.config["left_team_difficulty"], env.config["right_team_difficulty"])
    assert diff[0] == diff[1], f"unequal team difficulty {diff}"
    obs = env.reset(seed=seed)
    teams, info = (ScriptedTeam(dials=True), ScriptedTeam(dials=True)), (None, None)
    scout = Scout(window)
    scout.reset()
    t0, steps, windows, owned = time.time(), 0, [], [0, 0]
    while True:
        a = [teams[k].act(env.sides[k], obs[k], info[k]) for k in (0, 1)]
        obs, _, term, trunc, info = env.step(*a)
        steps += 1
        raw = env.sides[0].raw_list[0]       # our view only
        scout.update(raw)
        t = int(raw["ball_owned_team"])
        if t != -1:
            owned[t] += 1
        if steps % window == 0:
            b = scout._rows()
            w = {"index": steps // window - 1, "valid": bool(scout.valid()),
                 "open_share": round(float(b[:, 0].mean()), 3)}
            if w["valid"]:
                w["features"] = [round(float(v), 5) for v in scout.features()]
            windows.append(w)
        if term or trunc:
            break
    env.close()
    s = raw["score"]
    return {"theirs": theirs, "ours": ours, "seed": seed, "window": window, "difficulty": list(diff),
            "goals_for": int(s[0]), "goals_against": int(s[1]),
            "possession": round(owned[0] / max(1, sum(owned)), 3), "steps": steps,
            "secs": round(time.time() - t0, 1), "windows": windows}


def _run(job):
    return play(*job)


def record(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "matches.jsonl"
    done = {json.loads(line)["seed"] for line in open(path)} if path.exists() else set()
    jobs = [(st, seed_of(i, k, args.matches_per_style), args.window, args.scenario)
            for i, st in enumerate(STYLES) for k in range(args.matches_per_style)]
    jobs = [j for j in jobs if j[1] not in done]
    print(f"{len(jobs)} matches to play ({len(done)} already saved in {path})", flush=True)
    if not jobs:
        return
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(args.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            nv = sum(w["valid"] for w in r["windows"])
            print(f"seed {r['seed']} theirs {r['theirs']:<10} ours {r['ours']:<10} "
                  f"{r['goals_for']}-{r['goals_against']} poss {r['possession']:.2f} "
                  f"valid windows {nv}/{len(r['windows'])} {r['secs']} s", flush=True)
            with open(path, "a") as f:
                f.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------- fit

def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class Centroid:
    def fit(self, X, y, k):
        self.mu = np.stack([X[y == c].mean(0) if np.any(y == c) else np.full(X.shape[1], np.inf)
                            for c in range(k)])
        return self

    def predict(self, X):
        return np.argmin(((X[:, None, :] - self.mu[None]) ** 2).sum(-1), 1)


class Softmax:
    """Multinomial logistic regression, L2 on weights (not bias), full-batch gradient
    descent with a fixed step on standardised inputs."""

    def __init__(self, lam=1e-2, steps=3000, lr=0.5):
        self.lam, self.steps, self.lr = lam, steps, lr

    def fit(self, X, y, k):
        n, d = X.shape
        W, b = np.zeros((d, k)), np.zeros(k)
        Y = np.eye(k)[y]
        for _ in range(self.steps):
            G = (_softmax(X @ W + b) - Y) / n
            W -= self.lr * (X.T @ G + self.lam * W)
            b -= self.lr * G.sum(0)
        self.W, self.b = W, b
        return self

    def predict(self, X):
        return np.argmax(X @ self.W + self.b, 1)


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


def by_match(correct, match):
    """Accuracy as the mean over matches of each match's window accuracy; SE across matches
    (windows of one match are not independent tests)."""
    acc = np.array([correct[match == s].mean() for s in np.unique(match)])
    return acc.mean(), (acc.std(ddof=1) / np.sqrt(len(acc)) if len(acc) > 1 else np.nan), len(acc)


def make(name, lam):
    return Centroid() if name == "centroid" else Softmax(lam)


def standardise(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    return [(Xtr - mu) / sd] + [(o - mu) / sd for o in others]


def inner_cv(X, y, m, k):
    """Pick classifier and L2 strength by 5-fold cross-validation over training MATCHES."""
    seeds = np.unique(m)
    fold = {s: i % INNER_FOLDS for i, s in enumerate(seeds)}
    f = np.array([fold[s] for s in m])
    scores = {}
    for name, lam in [("centroid", None)] + [("softmax", l) for l in LAMBDAS]:
        correct = np.zeros(len(y), bool)
        for i in range(INNER_FOLDS):
            tr, va = f != i, f == i
            Xtr, Xva = standardise(X[tr], X[va])
            correct[va] = make(name, lam).fit(Xtr, y[tr], k).predict(Xva) == y[va]
        scores[(name, lam)] = by_match(correct, m)[0]
    return max(scores, key=scores.get), scores


def leak_check() -> list[str]:
    src = (Path(__file__).parent / "scouting.py").read_text()
    pat = re.compile(r"sides\[1\]|plan|sampler|info")
    return [f"{i + 1}: {line.strip()}" for i, line in enumerate(src.splitlines()) if pat.search(line)]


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
    ok6 = p == y[te]
    pair = [STYLES.index(s) for s in PAIR]
    ok5 = ok6 | (np.isin(p, pair) & np.isin(y[te], pair))
    a6, a5 = by_match(ok6, m[te]), by_match(ok5, m[te])

    # shuffled-label control: style labels permuted across training MATCHES, same pipeline
    rng = np.random.default_rng(0)
    tr_seeds = np.unique(m[tr])
    lab = {s: y[tr][m[tr] == s][0] for s in tr_seeds}
    shuffled = np.zeros(N_SHUFFLES)
    for j in range(N_SHUFFLES):
        perm = dict(zip(tr_seeds, rng.permutation([lab[s] for s in tr_seeds])))
        ys = np.array([perm[s] for s in m[tr]])
        shuffled[j] = by_match(make(name, lam).fit(Xtr, ys, k).predict(Xte) == y[te], m[te])[0]
    # every test match shares the same shuffles, so the SE is across shuffles, not matches
    sh_m, sh_sd = shuffled.mean(), shuffled.std(ddof=1)
    sh_se = sh_sd / np.sqrt(N_SHUFFLES)

    leaks = leak_check()
    thr = args.mark
    marks = [
        ("Leakage control: shuffled-label accuracy within 2 SE of 1/6",
         abs(sh_m - 1 / 6) <= 2 * sh_se,
         f"{sh_m:.1%} ± {sh_se:.1%} (mean of {N_SHUFFLES} shuffles by match, SE across shuffles; "
         f"one shuffle: SD {sh_sd:.1%}); leak grep on "
         f"scouting.py: {'no matches' if not leaks else leaks}"),
        (f"Readable: 6-class test accuracy ≥ {thr:.0%}", a6[0] >= thr,
         f"{a6[0]:.1%} ± {a6[1]:.1%} ({a6[2]} test matches, {int(te.sum())} windows; chance 17%)"),
        (f"Readable except the known pair: 5-class (possession + wing_play merged) ≥ {thr:.0%}",
         a5[0] >= thr, f"{a5[0]:.1%} ± {a5[1]:.1%}"),
    ]
    L = [f"# Readability of the opponent's style ({len(rows)} matches, window "
         f"{rows[0]['window']} steps = {rows[0]['window'] / 10:.0f} s)\n",
         "## 1. Pass marks\n", "| mark | result | value |", "|---|---|---|"]
    L += [f"| {t} | {'🟢' if ok else '🔴'} | {v} |" for t, ok, v in marks]
    cvtxt = ", ".join(f"{n}{'' if l is None else f' λ={l:g}'}: {s:.1%}" for (n, l), s in cv.items())
    L += ["", f"Classifier chosen by 5-fold CV over training matches (rule fixed in PREREGISTERED.md): "
          f"**{name}{'' if lam is None else f', λ = {lam:g}'}**. Inner CV accuracy: {cvtxt}.",
          f"Test accuracy of the other classifier (not used for the marks): " +
          ", ".join(f"{n} {by_match(pred[n] == y[te], m[te])[0]:.1%}" for n in pred if n != name) + ".",
          "Split: first 70% of each style's matches by seed train "
          f"({len(train)} matches), the rest test ({len(test)}); no match on both sides.",
          "The 5-class figure counts a possession/wing_play mix-up as correct in the 6-class "
          "predictions (no retraining).", ""]

    L += ["## 2. Confusion matrix (test windows; rows = true style, columns = predicted)\n",
          "| true \\ predicted | " + " | ".join(STYLES) + " | accuracy |", "|---|" + "---|" * (k + 1)]
    for c in range(k):
        cnt = [int(np.sum((y[te] == c) & (p == d))) for d in range(k)]
        L.append(f"| {STYLES[c]} | " + " | ".join(str(v) for v in cnt) +
                 f" | {cnt[c] / max(1, sum(cnt)):.0%} |")

    L += ["", "## 3. Features: mean ± SE per opponent style (all matches; match means, SE across "
          "matches)\n", "| feature | " + " | ".join(STYLES) + " |", "|---|" + "---|" * k]
    seeds = np.unique(m)
    for j, fn in enumerate(FEATURE_NAMES):
        cells = []
        for c in range(k):
            mm = np.array([X[(m == s), j].mean() for s in seeds if y[m == s][0] == c])
            se = mm.std(ddof=1) / np.sqrt(len(mm)) if len(mm) > 1 else np.nan
            cells.append(f"{mm.mean():.2f} ± {se:.2f}")
        L.append(f"| {fn} | " + " | ".join(cells) + " |")
    hd = {c: np.mean([X[m == s, 0].mean() for s in seeds if y[m == s][0] == c]) for c in range(k)}
    sign_ok = hd[STYLES.index("low_block")] < hd[STYLES.index("high_press")]
    L.append(f"\nSign check (brief 2.2): their_height_def low_block {hd[1]:.1f} m < high_press "
             f"{hd[0]:.1f} m: {'🟢' if sign_ok else '🔴 SIGN WRONG'}")

    L += ["", "## 4. Our tactic × their style (matches; ours drawn per match from the seed)\n",
          "| ours \\ theirs | " + " | ".join(STYLES) + " |", "|---|" + "---|" * k]
    for o in STYLES:
        L.append(f"| {o} | " + " | ".join(str(sum(1 for r in rows if r['ours'] == o and r['theirs'] == t))
                                          for t in STYLES) + " |")

    L += ["", "## 5. Accuracy by window index (test set) and windows dropped by the open-play rule\n",
          "| window | test accuracy | SE | test windows | dropped (all matches) | mean open share |",
          "|---|---|---|---|---|---|"]
    allw = [w for r in rows for w in r["windows"]]
    for i in sorted({w["index"] for w in allw}):
        sel = wi[te] == i
        acc = ok6[sel].mean() if sel.any() else np.nan
        se = np.sqrt(acc * (1 - acc) / sel.sum()) if sel.any() else np.nan  # one window per match
        ws = [w for w in allw if w["index"] == i]
        L.append(f"| {i} | {acc:.1%} | {se:.1%} | {int(sel.sum())} | "
                 f"{sum(not w['valid'] for w in ws)} / {len(ws)} | "
                 f"{np.mean([w['open_share'] for w in ws]):.2f} |")
    dropped = sum(not w["valid"] for w in allw)
    L.append(f"\nDropped by the ≥ 50% open-play rule: {dropped} of {len(allw)} windows "
             f"({dropped / max(1, len(allw)):.1%}).")
    gd = np.array([r["goals_for"] - r["goals_against"] for r in rows])
    L.append(f"Sanity: our possession {np.mean([r['possession'] for r in rows]):.2f}, "
             f"goal difference {gd.mean():+.2f} ± {gd.std(ddof=1) / np.sqrt(len(gd)):.2f} per match.")

    L += ["", "## 6. Changes from the brief\n", "(filled in by hand after the run)", ""]
    (data / "REPORT.md").write_text("\n".join(L))
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--matches-per-style", type=int, default=20)
    r.add_argument("--jobs", type=int, default=8)
    r.add_argument("--window", type=int, default=WINDOW)
    r.add_argument("--scenario", default="11_vs_11_stochastic")
    r.add_argument("--out", default="runs/readability")
    f = sub.add_parser("fit")
    f.add_argument("--data", default="runs/readability")
    f.add_argument("--mark", type=float, default=0.8, help="accuracy pass mark (PREREGISTERED.md)")
    args = p.parse_args()
    record(args) if args.cmd == "record" else fit(args)


if __name__ == "__main__":
    main()
