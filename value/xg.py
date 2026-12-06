"""xG table fitted in our game (manager reward, 2026-12-03).

    PYTHONPATH=. python -m value.xg --data runs/value_data --out runs/xg

From the recorded matches (value.record): every shot with where it was taken from and whether it
went in, then P(goal | distance, angle) as a binned table (shrunk toward the overall rate where a
bin has few shots). Fitted on matches 0-499, judged on 500-599, against Rodrigo's angle formula
(rodrigo-rewards: xg_proxy) and the plain overall rate.

Shot position = the ball where the shooting side last had it (the shot is detected a step or two
after the kick, when the ball is already moving). Shots by "them" are mirrored into the attacking
frame. Goal = that side scores before anyone has the ball again, within GOAL_WINDOW steps.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

MX, MY = 54.4, 83.6          # raw -> metres, as in grf_tools.matchstats / rodrigo-rewards
GOAL_X, POST = 55.0, 3.66
GOAL_WINDOW = 60             # 6 s
DIST_EDGES = np.array([0, 6, 9, 12, 15, 18, 22, 27, 35, 200.0])
ANGLE_EDGES = np.array([0, 10, 20, 30, 45, 60, 180.0])  # degrees the goal mouth covers
PRIOR = 10.0                 # shrinkage: a bin counts as PRIOR shots at the overall rate


def geometry(x_m, y_m):
    """Distance to the goal centre (m) and the angle the goal mouth covers (degrees)."""
    dx = GOAL_X - x_m
    dist = math.hypot(dx, y_m)
    ang = math.atan2(y_m + POST, dx) - math.atan2(y_m - POST, dx) if dx > 0 else 0.0
    return dist, math.degrees(abs(ang))


def rodrigo(x_m, y_m):
    dx = GOAL_X - x_m
    if dx <= 0:
        return 0.0
    angle = math.atan2(y_m + POST, dx) - math.atan2(y_m - POST, dx)
    return min(1.0, angle / (math.pi / 2)) ** 2


def shots_of(path):
    d = np.load(path)
    x = d["x"].astype(np.float32)
    shot, score = d["shot"], d["score"].astype(int)
    owner = x[:, 6:9].argmax(1) - 1  # -1 nobody, 0 us, 1 them
    out, goals_total, goals_shot = [], score[-1].copy(), np.zeros(2, int)
    for t, s in np.argwhere(shot):
        back = np.nonzero(owner[:t + 1] == s)[0]
        if len(back) == 0:
            continue
        b = x[back[-1], 0:2]
        sign = 1.0 if s == 0 else -1.0  # mirror their shots into the attacking frame
        xm, ym = sign * b[0] * MX, sign * b[1] * MY
        goal = 0
        prev = score[t - 1, s] if t > 0 else 0
        for u in range(t, min(len(score), t + GOAL_WINDOW)):
            if score[u, s] > prev:
                goal = 1
                break
            if u > t and owner[u] != -1:
                break
        goals_shot[s] += goal
        out.append((int(s), xm, ym, goal))
    return out, goals_total, goals_shot


class Table:
    def __init__(self, shots):
        g = np.array([geometry(x, y) for _, x, y, _ in shots])
        y = np.array([s[3] for s in shots], float)
        self.base = y.mean()
        di = np.clip(np.digitize(g[:, 0], DIST_EDGES) - 1, 0, len(DIST_EDGES) - 2)
        ai = np.clip(np.digitize(g[:, 1], ANGLE_EDGES) - 1, 0, len(ANGLE_EDGES) - 2)
        self.n = np.zeros((len(DIST_EDGES) - 1, len(ANGLE_EDGES) - 1))
        self.k = np.zeros_like(self.n)
        np.add.at(self.n, (di, ai), 1)
        np.add.at(self.k, (di, ai), y)
        self.p = (self.k + PRIOR * self.base) / (self.n + PRIOR)

    @classmethod
    def load(cls, path):
        """A table saved by to_json (value/xg_table.json is the copy the manager uses)."""
        j = json.loads(Path(path).read_text())
        assert j["dist_edges_m"] == DIST_EDGES.tolist() and j["angle_edges_deg"] == ANGLE_EDGES.tolist()
        t = cls.__new__(cls)
        t.p, t.n, t.base = np.array(j["p"]), np.array(j["n"], float), j["base"]
        return t

    def __call__(self, x_m, y_m):
        d, a = geometry(x_m, y_m)
        i = min(np.digitize(d, DIST_EDGES) - 1, len(DIST_EDGES) - 2)
        j = min(np.digitize(a, ANGLE_EDGES) - 1, len(ANGLE_EDGES) - 2)
        return float(self.p[i, j])

    def to_json(self):
        return {"dist_edges_m": DIST_EDGES.tolist(), "angle_edges_deg": ANGLE_EDGES.tolist(),
                "p": np.round(self.p, 4).tolist(), "n": self.n.astype(int).tolist(),
                "base": round(self.base, 4), "prior": PRIOR}


def scores(model, shots):
    p = np.clip([model(x, y) for _, x, y, _ in shots], 1e-4, 1 - 1e-4)
    y = np.array([s[3] for s in shots], float)
    return {"log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "brier": float(np.mean((p - y) ** 2)), "mean_p": float(p.mean()),
            "goal_rate": float(y.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="runs/value_data")
    ap.add_argument("--out", default="runs/xg")
    ap.add_argument("--train", type=int, default=500, help="matches below this index train")
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.data}/m*.npz"))
    per = {}
    for f in files:
        k = int(Path(f).stem[1:])
        per[k] = shots_of(f)
    train = [s for k, v in per.items() if k < a.train for s in v[0]]
    test = [s for k, v in per.items() if k >= a.train for s in v[0]]
    goals = sum(v[1].sum() for v in per.values())
    goals_shot = sum(v[2].sum() for v in per.values())
    table = Table(train)
    base = lambda x, y: table.base  # noqa: E731
    res = {"matches": len(per), "shots_train": len(train), "shots_test": len(test),
           "goals_total": int(goals), "goals_after_a_detected_shot": int(goals_shot),
           "test": {"table": scores(table, test), "rodrigo": scores(rodrigo, test),
                    "overall_rate": scores(base, test)}}
    # match level: does xG difference track goal difference? (test matches)
    xgd, gd, sd = [], [], []
    for k, (sh, tot, _) in per.items():
        if k < a.train:
            continue
        xg = [0.0, 0.0]
        n = [0, 0]
        for s, x, y, _ in sh:
            xg[s] += table(x, y)
            n[s] += 1
        xgd.append(xg[0] - xg[1])
        gd.append(int(tot[0] - tot[1]))
        sd.append(n[0] - n[1])
    res["test_match_r"] = {"xg_diff_vs_goal_diff": float(np.corrcoef(xgd, gd)[0, 1]),
                           "shot_diff_vs_goal_diff": float(np.corrcoef(sd, gd)[0, 1]),
                           "n_matches": len(gd)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.json").write_text(json.dumps(table.to_json(), indent=1))
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("\nP(goal) by distance (rows, m) x angle (cols, deg); n in brackets")
    print("dist \\ angle | " + " | ".join(f"{ANGLE_EDGES[j]:.0f}-{ANGLE_EDGES[j+1]:.0f}"
                                         for j in range(len(ANGLE_EDGES) - 1)))
    for i in range(len(DIST_EDGES) - 1):
        print(f"{DIST_EDGES[i]:.0f}-{DIST_EDGES[i+1]:.0f} | " + " | ".join(
            f"{table.p[i, j]:.2f} ({int(table.n[i, j])})" for j in range(len(ANGLE_EDGES) - 1)))


if __name__ == "__main__":
    main()
