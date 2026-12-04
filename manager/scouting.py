"""Scouting statistics: how the opponent is playing, from what we can see (2026-12-03).

    scout = Scout()            # window = 300 steps (30 s)
    scout.reset()              # at kick-off
    scout.update(raw)          # every step; raw = OUR side's raw observation (we are left, attack +x)
    if scout.valid():
        x = scout.features()   # float32[len(FEATURE_NAMES)]

The only input is our own raw observation dict. Nothing about the opponent's chosen tactic is
read, so the numbers can be given to the manager and tested for readability
(docs/handoff/scouting/brief.md, section 3.1). numpy only; cheap enough to run every step.

Conventions (brief 2.2): metres = x * 54.4, y * 83.6. In our view their goal is at x = +54.4 m,
so "their height" = 54.4 - x (a deep team has a small value). ball_direction is per 0.1 s step.
Their goalkeeper is the row with right_team_roles == 0. Only open-play steps (game_mode == 0)
count; a window is valid when at least MIN_OPEN of its steps are open play.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from outfield.env.possession import Possession

WINDOW = 300            # steps (30 s)
MIN_OPEN = 0.5          # share of open-play steps for a valid window (proposal, brief 3.5)
PRESS_M = 3.0           # an opponent within this distance of our carrier counts as pressing
DEF_THIRD_M = -18.3     # our defensive third: carrier x below this (metres)
WIDE_M = 20.0           # ball |y| above this counts as wide
COUNTER_STEPS = 50      # 5 s after they win the ball
PASS_HOLD = 3           # new owner held this many steps before a pass counts (0.3 s, brief 3.6)
SX, SY = 54.4, 83.6     # raw units -> metres
GOAL_X = 54.4

FEATURE_NAMES: tuple[str, ...] = (
    "their_height_def",
    "their_height_att",
    "their_backline_def",
    "their_width_att",
    "their_width_def",
    "their_length_def",
    "their_press",
    "their_press_high",
    "their_possession",
    "their_ball_wide",
    "their_ball_progress",
    "their_counter_speed",
    "their_pass_len",
    "their_passes",
)

# columns of the per-step buffer
_OPEN, _TEAM, _H, _BACK, _W, _LEN, _PR, _PRH, _WIDE, _PROG, _BX, _WON, _PASS = range(13)
_NCOL = 13


def _mean(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    return float(x.mean()) if x.size else 0.0


class Scout:
    def __init__(self, window: int = WINDOW):
        self.window = int(window)
        self.reset()

    def reset(self) -> None:
        self.buf: deque[np.ndarray] = deque(maxlen=self.window)
        self.poss = Possession()
        self.prev_team = -1
        self.holder = (-1, -1)          # confirmed owner (team, player), after PASS_HOLD steps
        self.cand, self.cand_n, self.cand_ball = (-1, -1), 0, None
        self.holder_last_ball = None    # ball position (m) the last time the holder touched it

    def update(self, raw: dict) -> None:
        row = np.full(_NCOL, np.nan)
        team, player = self.poss(raw)
        open_play = int(raw["game_mode"]) == 0
        row[_OPEN] = float(open_play)
        row[_TEAM] = team

        them = np.asarray(raw["right_team"], float)[:, :2] * (SX, SY)
        roles = np.asarray(raw["right_team_roles"])
        them = them[roles != 0]                    # outfield only; keeper found by role
        us = np.asarray(raw["left_team"], float)[:, :2] * (SX, SY)
        ball = np.asarray(raw["ball"], float)[:2] * (SX, SY)
        bdir = np.asarray(raw["ball_direction"], float)[:2] * (SX, SY) * 10.0  # m/s
        row[_BX] = ball[0]

        if them.size:
            height = GOAL_X - them[:, 0]           # distance from their own goal line
            row[_H] = height.mean()
            row[_BACK] = np.sort(height)[:4].mean()
            row[_W] = np.abs(them[:, 1]).mean()
            row[_LEN] = them[:, 0].max() - them[:, 0].min()

        if team == 0 and 0 <= player < len(us) and them.size:
            carrier = us[player]
            close = float(np.min(np.hypot(*(them - carrier).T)) <= PRESS_M)
            if carrier[0] < 0:
                row[_PR] = close
            if carrier[0] < DEF_THIRD_M:
                row[_PRH] = close
        if team == 1:
            row[_WIDE] = float(abs(ball[1]) > WIDE_M)
            row[_PROG] = -bdir[0]                  # toward our goal is -x
        row[_WON] = float(team == 1 and self.prev_team != 1)
        self.prev_team = team

        # passes: owner changes between two of their players, new owner held PASS_HOLD steps
        owner = (int(team), int(player))
        rt, rp = int(raw["ball_owned_team"]), int(raw["ball_owned_player"])
        if (rt, rp) == self.holder:
            self.holder_last_ball = ball
        if owner == self.holder:
            self.cand, self.cand_n = (-1, -1), 0
        elif owner[0] != -1:
            if owner != self.cand:
                self.cand, self.cand_n, self.cand_ball = owner, 0, ball
            self.cand_n += 1
            if self.cand_n >= PASS_HOLD:
                old = self.holder
                if (old[0] == 1 and owner[0] == 1 and old[1] != owner[1]
                        and self.holder_last_ball is not None and open_play):
                    row[_PASS] = float(np.hypot(*(self.cand_ball - self.holder_last_ball)))
                self.holder, self.holder_last_ball = owner, self.cand_ball
                self.cand, self.cand_n = (-1, -1), 0
        self.buf.append(row)

    def _rows(self) -> np.ndarray:
        if not self.buf:
            return np.full((0, _NCOL), np.nan)
        return np.stack(self.buf)

    def valid(self) -> bool:
        b = self._rows()
        return bool(len(b) > 0 and b[:, _OPEN].sum() >= MIN_OPEN * self.window)

    def features(self) -> np.ndarray:
        b = self._rows()
        f = np.zeros(len(FEATURE_NAMES), np.float32)
        if not len(b):
            return f
        op = b[:, _OPEN] == 1
        we, they = op & (b[:, _TEAM] == 0), op & (b[:, _TEAM] == 1)
        f[0] = _mean(b[we, _H])
        f[1] = _mean(b[they, _H])
        f[2] = _mean(b[we, _BACK])
        f[3] = _mean(b[they, _W])
        f[4] = _mean(b[we, _W])
        f[5] = _mean(b[we, _LEN])
        f[6] = _mean(b[op, _PR])
        f[7] = _mean(b[op, _PRH])
        owned = we.sum() + they.sum()
        f[8] = they.sum() / owned if owned else 0.0
        f[9] = _mean(b[they, _WIDE])
        f[10] = _mean(b[they, _PROG])
        moved = [b[i, _BX] - b[i + COUNTER_STEPS, _BX]
                 for i in np.flatnonzero(op & (b[:, _WON] == 1)) if i + COUNTER_STEPS < len(b)]
        f[11] = float(np.mean(moved)) if moved else 0.0
        passes = b[:, _PASS][~np.isnan(b[:, _PASS])]
        f[12] = float(passes.mean()) if passes.size else 0.0
        f[13] = float(passes.size)
        return f
