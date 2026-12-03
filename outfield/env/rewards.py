"""Outfield reward terms (docs/training_plan.md §2.3), one array per term.

    rewards = Rewards()
    terms = rewards(prev_raw, raw, owner_prev, owner_now, present, duty_ok, shots)
    terms["progression"]  ->  float32[11]

Every term is returned separately so it can be logged, re-weighted or faded.
Team terms give every present player the same value; `duty` is per player.
Only needs numpy, so it runs on raw observations with or without the wrapper.
"""

from __future__ import annotations

import math

import numpy as np

N = 11
METRES = (54.4, 83.6)       # raw pitch units -> metres (x, y)
OWN_THIRD_M = -18.0         # ball x below this = our third (pitch is -55..55 m)
GOAL_HALF_WIDTH_M = 3.66

WEIGHTS = {
    "score": 1.0,            # team: +1 goal for, -1 goal against
    "result": 1.0,           # team: +1 / 0 / -1 at the final whistle
    "progression": 0.002,    # team: per metre the ball moves forward while we keep it
    "opp_progression": 0.002,  # team: minus each metre they move it toward our goal while they keep it
    "shot": 0.3,             # team: x xG-proxy of each shot of ours
    "own_third_loss": -0.03, # team: we lose the ball in our third
    "duty": 0.002,           # own: per step with the active duty met
    "pass": 0.002,           # team: a pass of ours reaches a teammate
}


def xg_proxy(x_m: float, y_m: float) -> float:
    """Chance quality in 0..1 from the shot's position: the angle the goal
    mouth covers, squared (6 m out ~0.5, 11 m ~0.17, 20 m ~0.05)."""
    dx = 55.0 - x_m
    if dx <= 0:
        return 0.0
    angle = math.atan2(y_m + GOAL_HALF_WIDTH_M, dx) - math.atan2(y_m - GOAL_HALF_WIDTH_M, dx)
    return min(1.0, angle / (math.pi / 2)) ** 2


class Rewards:
    def __init__(self, weights: dict | None = None, duty_scale: float = 1.0):
        self.weights = {**WEIGHTS, **(weights or {})}
        self.duty_scale = duty_scale  # 1 at the start of training, faded to 0
        self.last_ours = None         # which of ours had the ball last

    def reset(self) -> None:
        """Call at the start of every episode."""
        self.last_ours = None

    def __call__(self, prev, raw, owner_prev: int, owner_now: int, present,
                 duty_ok=None, shots=(), final: bool = False) -> dict[str, np.ndarray]:
        """prev, raw: raw observations one step apart. owner_*: who has the
        ball by the possession memory (0 us, 1 them, -1 nobody). duty_ok:
        float[11] from the wrapper (NaN = doesn't apply). shots: slots of
        ours that pressed a shot this step. final: the match just ended."""
        w = self.weights
        team = np.asarray(present, np.float32)
        x0, x1 = prev["ball"][0] * METRES[0], raw["ball"][0] * METRES[0]
        goals = (raw["score"][0] - prev["score"][0]) - (raw["score"][1] - prev["score"][1])
        in_play = prev["game_mode"] == 0 and raw["game_mode"] == 0 and goals == 0

        terms = {"score": w["score"] * goals * team}

        diff = raw["score"][0] - raw["score"][1]
        terms["result"] = w["result"] * float(np.sign(diff) if final else 0) * team

        # Restarts and goals teleport the ball: only count open play we keep.
        kept = in_play and owner_prev == 0 and owner_now == 0
        terms["progression"] = w["progression"] * (x1 - x0 if kept else 0.0) * team
        # The mirror: x falls when they advance, so the same difference is negative for us.
        theirs = in_play and owner_prev == 1 and owner_now == 1
        terms["opp_progression"] = w["opp_progression"] * (x1 - x0 if theirs else 0.0) * team

        quality = sum(xg_proxy(raw["left_team"][i][0] * METRES[0], raw["left_team"][i][1] * METRES[1])
                      for i in shots)
        terms["shot"] = w["shot"] * quality * team

        lost = in_play and owner_prev == 0 and owner_now == 1 and x1 < OWN_THIRD_M
        terms["own_third_loss"] = w["own_third_loss"] * float(lost) * team

        met = np.zeros(N, np.float32) if duty_ok is None else (np.asarray(duty_ok) == 1).astype(np.float32)
        terms["duty"] = w["duty"] * self.duty_scale * met * team
        # A completed pass: a different one of ours has the ball now.
        team_now, who = int(raw["ball_owned_team"]), int(raw["ball_owned_player"])
        completed = team_now == 0 and self.last_ours is not None and who != self.last_ours
        if team_now == 0:
            self.last_ours = who
        elif team_now == 1:
            self.last_ours = None
        terms["pass"] = w["pass"] * float(completed) * team
        return {k: v.astype(np.float32) for k, v in terms.items()}


def total(terms: dict[str, np.ndarray]) -> np.ndarray:
    """The reward each player trains on: the sum of every term."""
    return np.sum(list(terms.values()), axis=0).astype(np.float32)
