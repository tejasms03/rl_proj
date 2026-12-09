"""How sure is the policy, by situation? (no new matches)

    PYTHONPATH=upstream:. $PY -m manager.v1.probe runs/manager_v1/eval_v1b_0050 \
        runs/manager_v1/v1b/ckpt_0050.pt runs/manager_v1/v1b/ckpt_0100.pt

Takes the observations the manager arm met in an evaluation (matches.jsonl, real obs) and prints,
for each checkpoint, the mean probability of each style by score state x time, by strength gap and
by opponent habit (the gap and habit are used only to group rows here; the policy never sees them).
Means over decisions, so no SE: a description of the policy, not a test.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from manager.v1.env import CHOICES
from manager.v1.train import mlp


def main():
    folder, ckpts = sys.argv[1], sys.argv[2:]
    rows = [json.loads(l) for l in open(f"{folder}/matches.jsonl")]
    rows = [r for r in rows if r["arm"] == "manager"]
    X, keys = [], []
    for r in rows:
        for o, (gd, step) in zip(r["obs"], r["states"]):
            X.append(o)
            st = "ahead" if gd > 0 else "level" if gd == 0 else "behind"
            tb = "0-30" if step < 1000 else "30-60" if step < 2000 else "60-90"
            keys.append((st, tb, r["gap"], r["theirs"]))
    X = torch.tensor(np.asarray(X, np.float32))
    for c in ckpts:
        pi = mlp(len(CHOICES))
        pi.load_state_dict(torch.load(c, weights_only=False)["pi"])
        with torch.no_grad():
            P = torch.softmax(pi(X), -1).numpy()
        print(f"\n## {c}: mean probability per style ({len(P)} decisions from {len(rows)} matches)")
        print("argmax counts:", {CHOICES[i]: int(n) for i, n in enumerate(np.bincount(P.argmax(1), minlength=3))})
        for title, f in (("score x time (minutes)", lambda k: (k[0], k[1])), ("gap", lambda k: k[2]),
                         ("their habit", lambda k: k[3])):
            print(f"\n| {title} | decisions | " + " | ".join(CHOICES) + " |\n|---|---|" + "---|" * len(CHOICES))
            groups = {}
            for i, k in enumerate(keys):
                groups.setdefault(f(k), []).append(i)
            for g in sorted(groups):
                p = P[groups[g]].mean(0)
                print(f"| {g} | {len(groups[g])} | " + " | ".join(f"{x:.2f}" for x in p) + " |")


if __name__ == "__main__":
    main()
