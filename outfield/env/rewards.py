"""Reward terms, one key each (docs/mappo_plan.md §2; docs/env_wrapper.md §6).

The wrapper returns every term separately as float32[11] (zero for absent
slots); the trainer owns weights, stages and the fade. Team terms are the
same number for every present player and are never scaled by team size.

    goal          team  +1 goal for, -1 against
    result        team  at the final whistle (11 v 11, ss_*_match): +1 win, 0 draw, -1 loss
    checkpoint    team  GRF checkpoint reward: while one of ours has the ball (raw
                        owner), 10 distance bands to their goal pay +0.1 each, once per
                        episode; a goal pays the bands not yet collected
    advance       team  checkpoint's smooth, back-loaded cousin: while one of ours has the
                        ball (raw owner), p = 1 - (ball's distance to their goal) / 54.4 m
                        (0 at the centre spot and behind, 1 at the goal) and the
                        episode's best p pays ADVANCE_TOTAL x p^2. Paid as the best
                        improves, so the reward per metre rises linearly toward their
                        goal and the whole term never exceeds the goal's +1; a goal pays
                        whatever is left.
    progression   team  0.002 per metre the ball moves toward their goal while we keep
                        possession (possession memory), in open play. Metres made while
                        the ball is loose (a dribble between touches, a pass in flight)
                        are held back and paid when one of ours touches it next (raw
                        owner); they are dropped if they win it, it goes out of play or
                        the episode ends. A punt forward earns nothing.
    shot_quality  team  per shot of ours leaving the foot: 0.05 x an xG proxy
    turnover      team  -0.03 when possession passes to them in our third
    chase         team  potential-based shaping toward a loose ball: phi = -0.005 x (metres
                        from our nearest outfield player to the ball) while the ball is
                        loose in open play (raw owner nobody), else 0; pays
                        CHASE_GAMMA x phi' - phi each step (phi' = 0 on a terminal step).
                        Closing 10 m pays ~0.05, drifting away costs the same; any loop
                        nets zero, so it can't be farmed (Ng et al. 1999).
    attack_fail   team  -0.1 on the last step of an episode that a drill ends because
                        we lost the ball or it went out of play (terminated, outcome
                        lost_ball / out_of_play: attack scenes). Never fires in matches.
    duty          own   +0.002 per step while duty_ok == 1.0 (NaN-safe)

Which "who has the ball": checkpoint uses the raw owner (as upstream);
progression and turnover use the 1 s possession memory, so a dribble's
touches don't reset or penalise anything; progression settles held-back metres
on the raw owner.
"""

from __future__ import annotations

import math

import numpy as np

N = 11
KEYS = ("goal", "result", "checkpoint", "advance", "progression", "shot_quality", "turnover", "attack_fail",
        "chase", "duty")

CHECKPOINTS, CHECKPOINT_REWARD = 10, 0.1
ADVANCE_TOTAL = 1.0                  # = the goal's value; the term can't pay more
PROGRESSION_PER_M = 0.002
SHOT_SCALE = 0.05
SHOT_BUTTONS = ("shot", "curl_shot", "chip")
XG_BIAS, XG_DIST, XG_ANGLE = -1.0, -0.11, 1.5   # logit = bias + dist_coef * d_m + angle_coef * mouth angle
GOAL_HALF_WIDTH_M = 3.66
TURNOVER_PENALTY, OUR_THIRD_X_M = -0.03, -18.3
ATTACK_FAIL_PENALTY = -0.1
CHASE_PER_M = 0.005
CHASE_GAMMA = 0.99   # = the trainer's ppo.gamma, which keeps the shaping policy-invariant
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


def advance_value(raw) -> float:
    """ADVANCE_TOTAL x p^2, p = 1 - (ball's distance to their goal) / 54.4 m, clipped to [0, 1]."""
    d = math.hypot(X_M - float(raw["ball"][0]) * X_M, float(raw["ball"][1]) * Y_M)
    p = min(1.0, max(0.0, 1.0 - d / X_M))
    return ADVANCE_TOTAL * p * p


def chase_potential(raw) -> float:
    """-CHASE_PER_M x metres from our nearest outfield player (slot >= 1) to the ball while
    it is loose in open play; 0 when someone has it, in a stoppage, or with no outfield player."""
    if int(raw["ball_owned_team"]) != -1 or int(raw["game_mode"]) != 0:
        return 0.0
    ours = np.asarray(raw["left_team"], np.float64)[1:, :2]
    if not len(ours):
        return 0.0
    d = np.hypot((ours[:, 0] - float(raw["ball"][0])) * X_M, (ours[:, 1] - float(raw["ball"][1])) * Y_M)
    return -CHASE_PER_M * float(d.min())


class RewardTerms:
    """Per-episode state lives here; reset() at every episode start."""

    def __init__(self):
        self.reset()

    def reset(self, raw=None):
        """raw: the episode's first raw observation, if any. Advance is then measured
        from where the ball starts, so a drill that starts deep pays nothing for free."""
        self.bands = 0
        self.advanced = 0.0 if raw is None else advance_value(raw)  # advance paid (or given) so far
        self.prev_team = -1
        self.prev_ball_x = None
        self.pending = 0.0   # progression metres made while the ball was loose, not yet paid
        self.phi = 0.0 if raw is None else chase_potential(raw)  # chase potential of the last state

    def __call__(self, raw, memory_team: int, present: np.ndarray, delta: int, whistle: bool,
                 kicks: list[dict], duty_ok: np.ndarray,
                 attack_failed: bool = False, terminal: bool = False) -> dict[str, np.ndarray]:
        """raw: this step's raw left-team observation; memory_team: the
        possession memory's team; delta: goal difference change this step;
        whistle: the episode ended at a real final whistle; attack_failed: a
        drill ended on a lost ball or the ball going out (see attack_fail);
        terminal: the episode terminated here (not truncated), so chase's phi' = 0."""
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

        # Advance (raw owner): pay the rise in ADVANCE_TOTAL x p^2 over the episode's best.
        ball_x = float(raw["ball"][0]) * X_M
        if delta > 0:
            team["advance"] = ADVANCE_TOTAL - self.advanced
            self.advanced = ADVANCE_TOTAL
        elif raw["ball_owned_team"] == 0:
            value = advance_value(raw)
            if value > self.advanced:
                team["advance"] = value - self.advanced
                self.advanced = value

        # Progression and turnovers (possession memory), open play only.
        open_play = int(raw["game_mode"]) == 0
        if open_play and memory_team == 0 and self.prev_team == 0 and self.prev_ball_x is not None:
            self.pending += ball_x - self.prev_ball_x
            if raw["ball_owned_team"] == 0:  # one of ours has it: pay what was held back
                team["progression"] = PROGRESSION_PER_M * self.pending
                self.pending = 0.0
        else:
            self.pending = 0.0  # theirs, loose too long, or a stoppage: drop it
        if attack_failed:
            team["attack_fail"] = ATTACK_FAIL_PENALTY

        # Chase: potential-based, gamma x phi(s') - phi(s).
        phi = 0.0 if terminal else chase_potential(raw)
        team["chase"] = CHASE_GAMMA * phi - self.phi
        self.phi = phi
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
