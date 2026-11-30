"""Reward terms, one key each (docs/mappo_plan.md §2; docs/env_wrapper.md §6).

The wrapper returns every term separately as float32[11] (zero for absent
slots); the trainer owns weights, stages and the fade. Team terms are the
same number for every present player and are never scaled by team size.

    goal          team  +1 goal for, -1 against
    result        team  at the final whistle (11 v 11, ss_*_match): +1 win, 0 draw, -1 loss
    checkpoint    team  GRF checkpoint reward: while one of ours has the ball (raw
                        owner), 10 distance bands to their goal pay +0.1 each, once per
                        episode; a goal pays the bands not yet collected
    progression   team  0.002 per metre the ball moves toward their goal while we keep
                        possession (possession memory), in open play
    shot_quality  team  per shot of ours leaving the foot: 0.05 x an xG proxy
    turnover      team  -0.03 when possession passes to them in our third
    duty          own   +0.002 per step while duty_ok == 1.0 (NaN-safe)

Which "who has the ball": checkpoint uses the raw owner (as upstream);
progression and turnover use the 1 s possession memory, so a dribble's
touches don't reset or penalise anything.
"""

from __future__ import annotations

import math

import numpy as np

N = 11
KEYS = ("goal", "result", "checkpoint", "progression", "shot_quality", "turnover", "duty")

CHECKPOINTS, CHECKPOINT_REWARD = 10, 0.1
PROGRESSION_PER_M = 0.002
SHOT_SCALE = 0.05
SHOT_BUTTONS = ("shot", "curl_shot", "chip")
XG_BIAS, XG_DIST, XG_ANGLE = -1.0, -0.11, 1.5   # logit = bias + dist_coef * d_m + angle_coef * mouth angle
GOAL_HALF_WIDTH_M = 3.66
TURNOVER_PENALTY, OUR_THIRD_X_M = -0.03, -18.3
DUTY_BONUS = 0.002
X_M = 54.4
Y_M = 83.6


def xg(x_m: float, y_m: float) -> float:
    """A rough chance of scoring from (x, y) metres, team frame: logistic in the
    distance to goal and the angle the goal mouth covers."""
    dx, dy = X_M - x_m, abs(y_m)
    d = math.hypot(dx, dy)
    a = math.atan2(GOAL_HALF_WIDTH_M - dy, dx) + math.atan2(GOAL_HALF_WIDTH_M + dy, dx)
    angle = max(0.0, a) if dx > 0 else 0.0
    return 1.0 / (1.0 + math.exp(-(XG_BIAS + XG_DIST * d + XG_ANGLE * angle)))


class RewardTerms:
    """Per-episode state lives here; reset() at every episode start."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.bands = 0
        self.prev_team = -1
        self.prev_ball_x = None

    def __call__(self, raw, memory_team: int, present: np.ndarray, delta: int, whistle: bool,
                 kicks: list[dict], duty_ok: np.ndarray) -> dict[str, np.ndarray]:
        """raw: this step's raw left-team observation; memory_team: the
        possession memory's team; delta: goal difference change this step;
        whistle: the episode ended at a real final whistle."""
        team = {k: 0.0 for k in KEYS if k != "duty"}
        team["goal"] = float(delta)

        if whistle:
            diff = int(raw["score"][0]) - int(raw["score"][1])
            team["result"] = float(np.sign(diff))

        # Checkpoints (raw owner), as upstream's CheckpointRewardWrapper.
        if delta > 0:
            team["checkpoint"] = CHECKPOINT_REWARD * (CHECKPOINTS - self.bands)
            self.bands = CHECKPOINTS
        elif raw["ball_owned_team"] == 0:
            ball = raw["ball"]
            d = math.hypot(ball[0] - 1.0, ball[1])
            while self.bands < CHECKPOINTS:
                threshold = 0.99 - 0.8 / (CHECKPOINTS - 1) * self.bands
                if d > threshold:
                    break
                team["checkpoint"] += CHECKPOINT_REWARD
                self.bands += 1

        # Progression and turnovers (possession memory), open play only.
        ball_x = float(raw["ball"][0]) * X_M
        open_play = int(raw["game_mode"]) == 0
        if open_play and memory_team == 0 and self.prev_team == 0 and self.prev_ball_x is not None:
            team["progression"] = PROGRESSION_PER_M * (ball_x - self.prev_ball_x)
        if memory_team == 1 and self.prev_team == 0 and ball_x < OUR_THIRD_X_M:
            team["turnover"] = TURNOVER_PENALTY
        if memory_team != -1:
            self.prev_team = memory_team
        self.prev_ball_x = ball_x if open_play else None

        for e in kicks:
            if e["event"] == "left_foot" and e["button"] in SHOT_BUTTONS:
                team["shot_quality"] += SHOT_SCALE * xg(ball_x, -float(raw["ball"][1]) * Y_M)

        p = present.astype(np.float32)
        out = {k: (v * p).astype(np.float32) for k, v in team.items()}
        duty = np.asarray(duty_ok, np.float32)
        out["duty"] = np.where((duty == 1.0) & present, DUTY_BONUS, 0.0).astype(np.float32)
        return out
