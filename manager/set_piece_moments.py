"""Set-piece moments (branch set-pieces, 2026-12-09): the pool trigger and the MomentEnv task.

Pool (manager/moment_pool.py, trigger "set_piece"): a snapshot at the whistle of each of OUR free
kicks (game_mode 3). Whose free kick it is: the team of the player nearest the ball at that step
(the engine walks its taker in from ~2.2 m; "the next team on the ball" misreads it 8x, Rolando's
D1, docs/policies/REPORT.md). Slots stored: (taker, then our 3 outfield players nearest the ball),
all outfield (1-10); a free kick whose nearest player of ours is the keeper is skipped.

Task "set_piece" (outfield/env/moment.py): the first n_slots of those slots are the policy's from
the whistle. The window ends `open_play_steps` after play restarts (the kick), or when the ball is
theirs, we shoot, play stops again, or `max_window` steps after the whistle. Then the AI plays on
to `horizon` steps after the whistle and the outcome is paid:
    net = xG for - xG against + goals for - goals against   (project xG table, value/xg_table.json)
plus the parts (xg_for, xg_against, goal_for, goal_against, lost) for the audit.
"""
from __future__ import annotations

import numpy as np

MX, MY = 54.4, 83.6
FREE_KICK = 3


def nearest(raw, team: str) -> tuple[int, float]:
    b = np.asarray(raw["ball"][:2], np.float64)
    d = np.hypot(*((np.asarray(raw[team], np.float64)[:, :2] - b) * (MX, MY)).T)
    i = int(np.argmin(d))
    return i, float(d[i])


class SetPieceTrigger:
    """Fires on the first step of each of our free kicks; returns (taker, 3 nearest mates) or None."""

    def __init__(self, modes=(FREE_KICK,), n_store: int = 4):
        self.modes, self.n_store, self.prev_mode = tuple(modes), int(n_store), 0

    def start(self, raw):
        mode = int(raw["game_mode"])
        fire = mode in self.modes and self.prev_mode != mode
        self.prev_mode = mode
        if not fire:
            return None
        ours, d_ours = nearest(raw, "left_team")
        _, d_theirs = nearest(raw, "right_team")
        if d_ours > d_theirs or ours == 0:
            return None
        b = np.asarray(raw["ball"][:2], np.float64)
        d = np.hypot(*((np.asarray(raw["left_team"], np.float64)[:, :2] - b) * (MX, MY)).T)
        order = [int(i) for i in np.argsort(d) if int(i) != 0 and int(i) != ours]
        return (ours,) + tuple(order[: self.n_store - 1])


class SetPieceTask:
    name = "set_piece"
    keys = ("net", "xg_for", "xg_against", "goal_for", "goal_against", "lost", "overrule")

    def __init__(self, n_slots: int = 1, open_play_steps: int = 50, max_window: int = 150, horizon: int = 150):
        self.n_slots, self.open_play_steps = int(n_slots), int(open_play_steps)
        self.max_window, self.horizon = int(max_window), int(horizon)

    def reset(self, env, snap):
        from outfield.env.moment import ShotTracker
        self.shots = ShotTracker()
        self.score0 = tuple(int(v) for v in env.raw_list[0]["score"])
        self.score = self.score0
        self.k_kick = None          # step (from the whistle) at which play restarted
        self.lost = False
        self.k_seen = 0

    def observe(self, raw):
        self.k_seen += 1
        self.shots(raw)
        self.score = tuple(int(v) for v in raw["score"])
        mode, team = int(raw["game_mode"]), int(raw["ball_owned_team"])
        if self.k_kick is None and mode == 0:
            self.k_kick = self.k_seen
        if self.k_kick is not None and team == 1:
            self.lost = True

    def window_end(self, raw, k: int):
        mode, team = int(raw["game_mode"]), int(raw["ball_owned_team"])
        if self.k_kick is None:
            return "time" if k >= self.max_window else None
        if mode != 0:
            return "play_stopped"
        if team == 1:
            return "lost"
        if self.shots.shots[0] > 0:
            return "shot"
        if k - self.k_kick >= self.open_play_steps:
            return "open_play"
        if k >= self.max_window:
            return "time"
        return None

    def outcome(self) -> tuple[dict, str]:
        gf = float(self.score[0] - self.score0[0])
        ga = float(self.score[1] - self.score0[1])
        xf, xa = float(self.shots.xg[0]), float(self.shots.xg[1])
        r = {"net": xf - xa + gf - ga, "xg_for": xf, "xg_against": xa, "goal_for": gf, "goal_against": ga,
             "lost": float(self.lost)}
        name = "goal" if gf else "conceded" if ga else "shot" if self.shots.shots[0] else "lost" if self.lost else "kept"
        return r, name
