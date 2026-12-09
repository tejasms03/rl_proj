"""Manager v2 option C (2026-12-09): read the opponent's habit, play the style the table says for it.

    PYTHONPATH=<engine>:upstream:. python -m manager.v2.reader fit   -> runs/manager_v2/reader/{model.json,summary.md}

Data: runs/manager_v2/habit_data/matches.jsonl (always_gegen2 / always_lowblock_cp / always_default, seeds
15001-15020 x 18 habit x gap combos). Rules written before the run in docs/manager_v2/PLAN_2026-12-09.md (C).
Features at a decision: time so far + the mean of every observation since kick-off except the score (a match
has one habit, so averaging the whole history is less noisy than the last window).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from manager.v2.env import CHOICES, HABITS

DATA = Path("runs/manager_v2/habit_data/matches.jsonl")
OUT = Path("runs/manager_v2/reader")
WARMUP = 0.1667   # 15 of 90 min: before this the manager plays gegen2
CONF = 0.6        # reader probability needed to leave gegen2
ARM_STYLE = {"always_gegen2": "gegen2", "always_lowblock_cp": "lowblock_cp", "always_default": "default"}


def features(obs_hist):
    o = np.asarray(obs_hist, np.float64)
    return np.concatenate([[o[-1, 1]], o[:, 2:].mean(0)])


def softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


def predict(model, obs_hist):
    x = (features(obs_hist) - np.asarray(model["mu"])) / np.asarray(model["sd"])
    return softmax(x @ np.asarray(model["W"]) + np.asarray(model["b"]))


def choose(model, obs_hist):
    """Style index for this decision."""
    if obs_hist[-1][1] < WARMUP:
        return CHOICES.index("gegen2")
    p = predict(model, obs_hist)
    k = int(np.argmax(p))
    return CHOICES.index(model["table"][HABITS[k]] if p[k] > CONF else "gegen2")


def fit():
    rows = [json.loads(l) for l in DATA.read_text().splitlines()]
    X, y, seed = [], [], []
    for r in rows:
        o = np.asarray(r["obs"])
        for k in range(len(o)):
            if o[k, 1] >= WARMUP:
                X.append(features(o[:k + 1])); y.append(HABITS.index(r["theirs"])); seed.append(r["seed"])
    X, y, seed = np.asarray(X), np.asarray(y), np.asarray(seed)
    tr, va = seed <= 15015, seed > 15015
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z = (X - mu) / sd
    W, b = np.zeros((Z.shape[1], len(HABITS))), np.zeros(len(HABITS))
    Y = np.eye(len(HABITS))[y]
    for it in range(3000):  # full-batch softmax regression, L2 1e-3
        P = softmax(Z[tr] @ W + b)
        W -= 0.5 * (Z[tr].T @ (P - Y[tr]) / tr.sum() + 1e-3 * W)
        b -= 0.5 * (P - Y[tr]).mean(0)
    P = softmax(Z @ W + b)
    acc = lambda m: float((P[m].argmax(1) == y[m]).mean())
    conf = P.max(1) > CONF
    # style table: per habit, paired by (seed, gap), arm points minus always_gegen2
    by = {}
    for r in rows:
        by.setdefault((r["seed"], r["theirs"], r["gap"]), {})[r["arm"]] = r["points"]
    table, lines = {}, []
    for h in HABITS:
        best, cells = "gegen2", []
        for arm in ("always_lowblock_cp", "always_default"):
            v = np.array([d[arm] - d["always_gegen2"] for (s, hh, g), d in by.items() if hh == h and arm in d and "always_gegen2" in d])
            m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            cells.append(f"{ARM_STYLE[arm]} {m:+.2f} ± {se:.2f} ({len(v)})")
            if m - se > 0 and (best == "gegen2" or m > bestm):
                best, bestm = ARM_STYLE[arm], m
        table[h] = best
        lines.append(f"| {h} | {' | '.join(cells)} | **{best}** |")
    OUT.mkdir(parents=True, exist_ok=True)
    model = {"mu": mu.tolist(), "sd": sd.tolist(), "W": W.tolist(), "b": b.tolist(), "table": table,
             "habits": list(HABITS), "warmup": WARMUP, "conf": CONF}
    (OUT / "model.json").write_text(json.dumps(model))
    # accuracy by minute on the held-out seeds
    t = X[:, 0] * 90
    byminute = []
    for lo, hi in ((15, 30), (30, 45), (45, 60), (60, 75), (75, 91)):
        m = va & (t >= lo) & (t < hi)
        if m.sum():
            byminute.append(f"| {lo}-{min(hi, 90)} min | {float((P[m].argmax(1) == y[m]).mean()):.2f} | {float(conf[m].mean()):.2f} | "
                            f"{float((P[m & conf].argmax(1) == y[m & conf]).mean()) if (m & conf).sum() else float('nan'):.2f} | {int(m.sum())} |")
    cm = np.zeros((len(HABITS), len(HABITS)), int)
    for a, p in zip(y[va], P[va].argmax(1)):
        cm[a, p] += 1
    S = ["# Manager v2 C: habit reader + style table (SCREEN data, training seeds 15001-15020)", "",
         f"Reader: softmax regression on {X.shape[1]} features (time + mean observation since kick-off); fit on seeds 15001-15015 "
         f"({int(tr.sum())} decisions), checked on 15016-15020 ({int(va.sum())} decisions). Chance = {1 / len(HABITS):.2f}.", "",
         f"Accuracy: train {acc(tr):.2f}, held-out {acc(va):.2f}.", "",
         f"| minute | held-out accuracy (want ↑) | share with p > {CONF} | accuracy when p > {CONF} | n decisions |", "|---|---|---|---|---|", *byminute, "",
         "Held-out confusion (rows = true habit, columns = read as): " + ", ".join(HABITS), "",
         "| true \\ read | " + " | ".join(HABITS) + " |", "|---" * (len(HABITS) + 1) + "|",
         *[f"| {HABITS[i]} | " + " | ".join(str(x) for x in cm[i]) + " |" for i in range(len(HABITS))], "",
         "Style table: points per match, style minus always_gegen2, paired by (seed, gap), mean ± SE (n). A style replaces "
         "gegen2 only if better by > 1 SE (rule written before the run).", "",
         "| their habit | low block + counter-press (want ↑) | default (want ↑) | style the manager plays |", "|---|---|---|---|", *lines]
    (OUT / "summary.md").write_text("\n".join(S) + "\n")
    print("\n".join(S))


if __name__ == "__main__":
    if sys.argv[1:] == ["fit"]:
        fit()
