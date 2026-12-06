"""Defence report: what the game's AI does off the ball compared with students, on the same
seeds, in 11 v 11 open play (dagger_eval.match_config: both teams at difficulty 0.95, set
pieces to the AI).

    python -m mappo.defence_report --students runs/3v2_attack/<run>/checkpoint.pt \\
        runs/dagger/<run>/checkpoint.pt --matches 16 --data runs/dagger/<run>/data \\
        --out runs/dagger/defence_<date>

Teams: "ai" (the game's AI plays all our outfield players: dagger_eval.paired_eval with
policy None) and each student (greedy). Seeds: dagger_eval.SEEDS["defence"].

Per step of open play (game_mode 0) while they have the ball (raw owner), our outfield
players only, metres, our goal at x = -54.4:
    pressure     distance of our nearest player to their carrier; share of steps with one
                 within 2 m / 5 m; our players within 10 m
    cover        our players goal-side of the ball (x below the ball's); the carrier -> our
                 goal-centre lane blocked (a player within LANE_M of that segment)
    shape        back-line height (mean x of our 4 deepest, metres from our goal line), team
                 length and width
    movement     share sprinting (> SPRINT_MS); in the TRANSITION_S after they win the ball
                 from us, the share of our players ahead of the ball running back (x-velocity
                 below -BACK_MS)
    actions      the student's pressure / team pressure / sliding choices that reached the
                 engine, per defending minute; the AI's new sliding choices (get_last_commands).
                 The engine reports no pressure command for the AI: pressure is student-only.
Per possession of theirs (from the step they have the ball after we or nobody had it, until we
have it): length, how it ends (we win it / goal against / stoppage / match end), where we win
it back (metres from our goal line).
Before each goal against: the pressure / cover / shape numbers over the defending steps of the
last GOAL_WINDOW_S.

Label side (`--data`, no matches): each student's move (top-1, within one sector) and speed
accuracy against the AI's labels on the test matches (dagger.split_matches), by possession
(the observation's possession memory: us / them / nobody) and distance to the ball.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from mappo import dagger_eval as de
from mappo import imitate_labels as il
from outfield.config import STEP_S
from outfield.env import observation as ob

N = 11
GOAL_X_M = -54.4                       # our goal line (left team), metres
TRANSITION_S = 5.0                     # as duty T2
GOAL_WINDOW_S = 10.0
SPRINT_MS = 5.0
BACK_MS = 1.0
LANE_M = 3.0
SLIDING_FT = il.FT["sliding"]
DEFEND_ACTIONS = {1: "pressure", 2: "team_pressure", 3: "sliding"}    # DEFEND indices
DIST_BINS = (5.0, 15.0, 30.0)          # metres to the ball: <=5, 5-15, 15-30, >30
PHASES = ("us", "them", "nobody")      # observation BALL["owner"] one-hot order


# --- geometry (pure) -----------------------------------------------------------------------

def to_m(p) -> np.ndarray:
    """Raw pitch units -> metres in the team frame (+y up), first two coordinates."""
    return np.asarray(p, np.float64)[..., :2] * ob.METRES


def lane_blocked(us_m: np.ndarray, car_m: np.ndarray, width_m: float = LANE_M) -> bool:
    """Is one of us within width_m of the segment carrier -> our goal centre, between them?"""
    goal = np.array([GOAL_X_M, 0.0])
    seg = goal - car_m
    L2 = float(seg @ seg)
    if L2 == 0 or not len(us_m):
        return False
    t = (us_m - car_m) @ seg / L2
    near = np.linalg.norm(us_m - (car_m + np.clip(t, 0, 1)[:, None] * seg), axis=1)
    return bool(((t > 0) & (t < 1) & (near <= width_m)).any())


def defending_features(us_m: np.ndarray, us_v: np.ndarray, car_m: np.ndarray,
                       ball_m: np.ndarray) -> dict:
    """One defending step. us_m, us_v: our outfield players' positions (m) and velocities
    (m/s), [k, 2]; car_m: their carrier; ball_m: the ball (m)."""
    dist = np.linalg.norm(us_m - car_m, axis=1)
    deep = np.sort(us_m[:, 0])[:4]
    return {"nearest_m": float(dist.min()), "within2": float(dist.min() <= 2.0),
            "within5": float(dist.min() <= 5.0), "players_within10": float((dist <= 10.0).sum()),
            "goal_side": float((us_m[:, 0] < ball_m[0]).sum()),
            "lane_blocked": float(lane_blocked(us_m, car_m)),
            "back_line_m": float(deep.mean() - GOAL_X_M),
            "length_m": float(us_m[:, 0].max() - us_m[:, 0].min()),
            "width_m": float(us_m[:, 1].max() - us_m[:, 1].min()),
            "sprint_share": float((np.linalg.norm(us_v, axis=1) > SPRINT_MS).mean())}


FEATURES = ("nearest_m", "within2", "within5", "players_within10", "goal_side", "lane_blocked",
            "back_line_m", "length_m", "width_m", "sprint_share")
PRE_GOAL = ("nearest_m", "within5", "goal_side", "lane_blocked", "back_line_m")


# --- the per-step hook -------------------------------------------------------------------------

class _Game:
    def __init__(self):
        self.last_team = -1                 # last team on the ball (loose steps ignored)
        self.poss_start = None              # step their possession started
        self.trans_left = 0
        self.prev_score = None
        self.prev_cmd = None
        self.window: deque = deque(maxlen=int(GOAL_WINDOW_S / STEP_S))
        self.t = 0


class DefenceHook:
    """paired_eval step_hook: adds e["defence"] (sums and counts) to every episode. Call
    finish(episodes) after paired_eval to close possessions still open at the end."""

    def __init__(self):
        self.games: dict[int, _Game] = {}

    @staticmethod
    def _zero() -> dict:
        d = {k: 0.0 for k in FEATURES}
        d.update({f"pre_goal_{k}": 0.0 for k in PRE_GOAL})
        d.update(open_steps=0, defend_steps=0, trans_ahead=0, trans_back=0, pre_goal_steps=0,
                 goals_seen=0, possessions=0, possession_steps=0, won=0, goal_against=0,
                 stoppage=0, match_end=0, won_at_m=0.0, ai_sliding=0,
                 **{f"student_{n}": 0 for n in DEFEND_ACTIONS.values()})
        return d

    def __call__(self, e: dict, info: dict, present: np.ndarray, acts: dict | None) -> None:
        g = self.games.setdefault(e["seed"], _Game())
        d = e.setdefault("defence", self._zero())
        raw = info["pitch"]                      # env.step(teacher=...): raw positions etc.
        g.t += 1
        open_play = int(raw["game_mode"]) == 0
        team, player = int(raw["ball_owned_team"]), int(raw["ball_owned_player"])
        score = tuple(int(s) for s in raw["score"])
        goal_against = g.prev_score is not None and score[1] > g.prev_score[1]
        g.prev_score = score
        cmd = np.asarray(info["commands"]) if "commands" in info else None
        new_slide = np.zeros(N, bool)
        if cmd is not None and g.prev_cmd is not None:
            new_slide = (cmd[:, il.N_COL] > g.prev_cmd[:, il.N_COL]) & (cmd[:, il.FT_COL] == SLIDING_FT)
        g.prev_cmd = cmd

        if goal_against:
            self._end(g, d, "goal_against", None)
            if g.window:
                w = np.array(g.window)
                for j, k in enumerate(PRE_GOAL):
                    d[f"pre_goal_{k}"] += float(w[:, j].sum())
                d["pre_goal_steps"] += len(w)
            d["goals_seen"] += 1
            g.window.clear()
        elif not open_play:
            self._end(g, d, "stoppage", None)
        if not open_play:
            g.last_team = -1
            g.trans_left = 0
            return
        d["open_steps"] += 1
        if team == 0:
            ball_m = to_m(raw["ball"])
            self._end(g, d, "won", float(ball_m[0] - GOAL_X_M))
            g.last_team, g.trans_left = 0, 0
        elif team == 1:
            if g.last_team != 1:
                g.poss_start = g.t
                d["possessions"] += 1
                g.trans_left = int(TRANSITION_S / STEP_S) if g.last_team == 0 else 0
            g.last_team = 1
        if team != 1:
            return

        n_left = len(raw["left_team"])
        out = np.zeros(N, bool)
        out[1:n_left] = np.asarray(present, bool)[1:n_left]       # outfield only (slot 0 keeper)
        rows = np.flatnonzero(out[:n_left])
        if not len(rows):
            return
        us_m = to_m(np.asarray(raw["left_team"])[rows])
        us_v = to_m(np.asarray(raw["left_team_direction"])[rows]) / STEP_S
        car_m = to_m(np.asarray(raw["right_team"])[player])
        ball_m = to_m(raw["ball"])
        f = defending_features(us_m, us_v, car_m, ball_m)
        for k in FEATURES:
            d[k] += f[k]
        d["defend_steps"] += 1
        g.window.append([f[k] for k in PRE_GOAL])
        if g.trans_left > 0:
            ahead = us_m[:, 0] > ball_m[0]
            d["trans_ahead"] += int(ahead.sum())
            d["trans_back"] += int((ahead & (us_v[:, 0] < -BACK_MS)).sum())
            g.trans_left -= 1
        if acts is None:
            d["ai_sliding"] += int(new_slide[rows].sum())
        else:
            reached = ~np.asarray(info["overridden"], bool)
            for code, name in DEFEND_ACTIONS.items():
                d[f"student_{name}"] += int(((acts["defend"] == code) & reached & out).sum())

    def _end(self, g: _Game, d: dict, how: str, won_at: float | None) -> None:
        if g.poss_start is None:
            return
        d["possession_steps"] += g.t - g.poss_start
        d[how] += 1
        if won_at is not None:
            d["won_at_m"] += won_at
        g.poss_start = None

    def finish(self, episodes: list[dict]) -> None:
        for e in episodes:
            g = self.games.get(e["seed"])
            if g is not None:
                self._end(g, e.setdefault("defence", self._zero()), "match_end", None)


def episode_metrics(e: dict) -> dict:
    """Per-match numbers from an episode's sums (NaN where a denominator is 0)."""
    d = e["defence"]
    div = lambda a, b: float(a) / b if b else float("nan")  # noqa: E731
    ds = d["defend_steps"]
    minutes = ds * STEP_S / 60.0
    out = {"goals_against": float(e["goals_against"]), "goals_for": float(e["goals_for"]),
           "defending_share": div(ds, d["open_steps"])}
    out.update({k: div(d[k], ds) for k in FEATURES})
    out["transition_back_share"] = div(d["trans_back"], d["trans_ahead"])
    for name in DEFEND_ACTIONS.values():
        out[f"student_{name}_per_min"] = div(d[f"student_{name}"], minutes)
    out["ai_sliding_per_min"] = div(d["ai_sliding"], minutes)
    n = d["possessions"]
    out["possessions"] = float(n)
    out["possession_s"] = div(d["possession_steps"] * STEP_S, n)
    for how in ("won", "goal_against", "stoppage", "match_end"):
        out[f"ends_{how}"] = div(d[how], n)
    out["won_at_m"] = div(d["won_at_m"], d["won"])
    for k in PRE_GOAL:
        out[f"pre_goal_{k}"] = div(d[f"pre_goal_{k}"], d["pre_goal_steps"])
    return out


def _mean_se(xs) -> dict:
    x = np.asarray([v for v in xs if np.isfinite(v)], np.float64)
    if not len(x):
        return {"mean": None, "se": None, "n": 0}
    se = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None
    return {"mean": float(x.mean()), "se": se, "n": int(len(x))}


def summarise(per_team: dict[str, list[dict]]) -> dict:
    """{team: [episode]} (paired by seed) -> per metric: each team's mean ± se per match, and
    each student minus the AI, paired by seed."""
    rows = {t: [episode_metrics(e) for e in eps] for t, eps in per_team.items()}
    keys = list(next(iter(rows.values()))[0])
    out = {"teams": {t: {k: _mean_se([r[k] for r in rs]) for k in keys} for t, rs in rows.items()}}
    if "ai" in rows:
        out["minus_ai"] = {t: {k: _mean_se([r[k] - a[k] for r, a in zip(rs, rows["ai"])]) for k in keys}
                           for t, rs in rows.items() if t != "ai"}
    return out


def play(cfg, seeds: list[int], policy, n_envs: int) -> list[dict]:
    hook = DefenceHook()
    eps = de.paired_eval(cfg, seeds, policy, greedy=True, n_envs=n_envs, step_hook=hook)
    hook.finish(eps)
    return eps


# --- label side --------------------------------------------------------------------------------

BALL_OWNER_COLS = slice(ob.ACTOR_LAYOUT["ball"].start + ob.BALL["owner"].start,
                        ob.ACTOR_LAYOUT["ball"].start + ob.BALL["owner"].stop)
BALL_DIST_COL = ob.ACTOR_LAYOUT["ball"].start + ob.BALL["dist"].start


def _dist_bin(dist_m: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.asarray(DIST_BINS), dist_m, side="left")


def dist_labels() -> list[str]:
    edges = (0.0, *DIST_BINS)
    return [f"{int(a)}-{int(b)} m" for a, b in zip(edges[:-1], edges[1:])] + [f">{int(DIST_BINS[-1])} m"]


@torch.no_grad()
def label_split(data_dir: Path, checkpoints: list[str], batch: int = 4096) -> dict:
    """Move top-1 / within one sector and speed accuracy on the test matches, by possession
    phase x distance to the ball, for each checkpoint (its actor as saved)."""
    from mappo import dagger as dg
    parts = dg.load_parts(data_dir)
    d = {f: np.concatenate([p[f] for p in parts]) for f in dg.Dataset.FIELDS}
    _, _, te = dg.split_matches(d["match"])
    idx = np.flatnonzero(te)
    x = d["x"][idx].astype(np.float32)
    phase = x[:, BALL_OWNER_COLS].argmax(1)
    dbin = _dist_bin(x[:, BALL_DIST_COL] * ob.DIST_SCALE)
    out = {"rows": int(len(idx)), "phases": list(PHASES), "distance": dist_labels(), "actors": {}}
    for ck in checkpoints:
        _, r = de.load_runner(ck, scene="11v11")
        actor = r.actor.eval()
        pm, ps = [], []
        for s in range(0, len(idx), batch):
            xb, masks, _, _ = dg._batch(d, idx[s:s + batch], "cpu")
            lp = dg._logp(actor, xb, masks)
            pm.append(lp["move"].argmax(-1).numpy())
            ps.append(lp["speed"].argmax(-1).numpy())
        pm, ps = np.concatenate(pm), np.concatenate(ps)
        lm, ls = d["label"][idx, 0].astype(int), d["label"][idx, 1].astype(int)
        vm, vs = d["valid"][idx, 0], d["valid"][idx, 1]
        dd = (pm - lm) % 16
        near = np.where((pm == 0) | (lm == 0), pm == lm, (dd == 0) | (dd == 1) | (dd == 15))
        cells = {}
        for a, ph in enumerate(PHASES):
            for b, dl in enumerate(dist_labels()):
                cm, cs = vm & (phase == a) & (dbin == b), vs & (phase == a) & (dbin == b)
                cells[f"{ph} | {dl}"] = {
                    "move_rows": int(cm.sum()),
                    "move_top1": float((pm == lm)[cm].mean()) if cm.any() else None,
                    "move_within_1": float(near[cm].mean()) if cm.any() else None,
                    "speed_rows": int(cs.sum()),
                    "speed_acc": float((ps == ls)[cs].mean()) if cs.any() else None}
        out["actors"][ck] = cells
    return out


# --- report ----------------------------------------------------------------------------------

def _fmt(m: dict | None, digits: int = 2) -> str:
    if not m or m["mean"] is None:
        return "-"
    se = "" if m["se"] is None else f" ± {m['se']:.{digits}f}"
    return f"{m['mean']:.{digits}f}{se}"


def print_table(summary: dict) -> None:
    teams = list(summary["teams"])
    keys = list(summary["teams"][teams[0]])
    diffs = list(summary.get("minus_ai", {}))
    head = ["metric"] + teams + [f"{t} - ai" for t in diffs]
    print(" | ".join(head))
    for k in keys:
        cells = [k] + [_fmt(summary["teams"][t][k]) for t in teams]
        cells += [_fmt(summary["minus_ai"][t][k]) for t in diffs]
        print(" | ".join(cells))


def _name(ck: str) -> str:
    p = Path(ck)
    return p.parent.name if p.name in ("checkpoint.pt", "actor.pt") else p.stem


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--students", nargs="+", required=True, help="checkpoint.pt files")
    p.add_argument("--matches", type=int, default=16)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--data", type=Path, default=None, help="a DAgger data folder for the label side")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    out = a.out or Path("runs/dagger") / f"defence_{dt.datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    seeds = de.seed_list("defence", a.matches)
    cfg, _ = de.load_runner(a.students[0], scene="11v11")
    de.assert_disjoint(cfg, 0)
    per_team = {}
    for name, ck in [("ai", None)] + [(_name(c), c) for c in a.students]:
        t0 = time.time()
        if ck is None:
            pol = None
        else:
            c2, r = de.load_runner(ck, scene="11v11")
            assert c2.env.strict_kick_mask == cfg.env.strict_kick_mask
            pol = r.policy
        per_team[name] = play(cfg, seeds, pol, a.envs)
        ga = np.mean([e["goals_against"] for e in per_team[name]])
        print(f"{name}: {a.matches} matches, {ga:.2f} goals against per match, "
              f"{time.time() - t0:.0f}s", flush=True)
    report = {"seeds": [seeds[0], seeds[-1]], "scenario": cfg.env.scenario,
              "env_config": cfg.env.config, "students": a.students,
              "summary": summarise(per_team),
              "episodes": {t: [{"seed": e["seed"], **e["defence"]} for e in eps]
                           for t, eps in per_team.items()}}
    print_table(report["summary"])
    if a.data is not None:
        report["labels"] = label_split(a.data, a.students)
        print(f"\nlabel side ({a.data}, test matches, {report['labels']['rows']} rows): "
              "move top-1 / within 1 sector / speed accuracy")
        for ck, cells in report["labels"]["actors"].items():
            print(_name(ck))
            for cell, v in cells.items():
                if v["move_rows"]:
                    print(f"  {cell:22s} rows {v['move_rows']:7d}  move {v['move_top1']:.2f} / "
                          f"{v['move_within_1']:.2f}  speed "
                          f"{'-' if v['speed_acc'] is None else format(v['speed_acc'], '.2f')}")
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"wrote {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
