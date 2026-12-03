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
    approach      team  potential-based pull of the ball toward their goal (stage A): phi =
                        APPROACH_TOTAL x p, p = 1 - (ball's distance to their goal) / 54.4 m
                        clipped to [0, 1], whoever has the ball; pays APPROACH_GAMMA x phi' -
                        phi each step, ~0.018 per metre. phi' keeps the ball's real
                        position on the last step (a goal counts as p = 1), so ending an
                        episode is never free: the episode's total is where the ball ended
                        up minus where it started, and a loop nets zero. Attack drills only
                        (the mixer drops it in match-like scenes, where kick-offs move the
                        ball for nothing).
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
    pass          team  per pass of ours (short / high / long / through ball) leaving the foot,
                        settled when it lands: +0.3 when a different one of ours is next on
                        the ball (raw owner), paid for the first PASS_PAID_MAX completed passes
                        of an episode only (no farming by passing back and forth). Neutral if
                        the passer takes it back himself or we score.
    pass_fail     team  -0.3 when a pass of ours fails instead: they are next on it, it goes out
                        of play or the episode ends with it in flight. A key of its own so a
                        stage can reward passing without punishing attempts yet.
    loose         team  -0.03 x min(t / 4 s, 1) per step the ball is loose in open play (raw
                        owner nobody), t = how long it has been loose. The clock resets
                        whenever anyone has the ball or play stops, starts only after our
                        first touch, and is paused while one of our passes is in flight (for
                        up to PASS_FLIGHT_S, so a "pass" knocked into space doesn't dodge it).
                        At most LOOSE_EPISODE_MAX (-1, a goal's worth) per episode: one long
                        dead-ball time-out would otherwise outweigh several goals.
    hold          team  -0.03 x min((t - 1.5 s) / 2 s, 1) per step once one of ours has held the
                        ball for t > HOLD_FREE_S without kicking, in open play; at most -1 per
                        episode. The clock resets when a kick leaves his foot, another player
                        has the ball, or it gets away from him (loose and > HOLD_GAP_M off).
                        Meant for the no-dribble drill, where a player standing on the ball
                        otherwise costs nothing (easy defenders don't close him down).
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
KEYS = ("goal", "result", "checkpoint", "advance", "approach", "progression", "shot_quality", "turnover", "attack_fail",
        "chase", "pass", "pass_fail", "loose", "hold", "duty")

CHECKPOINTS, CHECKPOINT_REWARD = 10, 0.1
ADVANCE_TOTAL = 1.0                  # = the goal's value; the term can't pay more
APPROACH_TOTAL = 1.0                 # approach's phi at their goal mouth (0 at the centre spot)
APPROACH_GAMMA = 0.99                # = the trainer's ppo.gamma, which keeps the shaping policy-invariant
PROGRESSION_PER_M = 0.002
SHOT_SCALE = 0.05
SHOT_BUTTONS = ("shot", "curl_shot", "chip")
XG_BIAS, XG_DIST, XG_ANGLE = -1.0, -0.11, 1.5   # logit = bias + dist_coef * d_m + angle_coef * mouth angle
GOAL_HALF_WIDTH_M = 3.66
TURNOVER_PENALTY, OUR_THIRD_X_M = -0.03, -18.3
ATTACK_FAIL_PENALTY = -0.1
CHASE_PER_M = 0.005
CHASE_GAMMA = 0.99   # = the trainer's ppo.gamma, which keeps the shaping policy-invariant
PASS_BUTTONS = ("short_pass", "high_pass", "long_pass", "through_ball")
PASS_COMPLETED, PASS_FAILED = 0.3, -0.3
PASS_PAID_MAX = 2        # completed passes paid per episode: their total (0.6) stays below a goal
PASS_FLIGHT_S = 2.0      # the loose clock is paused at most this long per pass
LOOSE_MAX = -0.03        # per step, reached after LOOSE_RAMP_S
LOOSE_RAMP_S = 4.0
LOOSE_EPISODE_MAX = -1.0  # the most the term takes in one episode
HOLD_FREE_S = 1.5         # on the ball this long without kicking is free...
HOLD_RAMP_S = 2.0         # ...then the hold penalty ramps to HOLD_MAX over this long
HOLD_MAX = -0.03          # per step
HOLD_EPISODE_MAX = -1.0
HOLD_GAP_M = 0.9          # loose but this close to the holder: still his (touch gaps)
STEP_S = 0.1             # one env step (outfield/config.py)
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


def closeness(raw) -> float:
    """p = 1 - (ball's distance to their goal) / 54.4 m, clipped to [0, 1]."""
    d = math.hypot(X_M - float(raw["ball"][0]) * X_M, float(raw["ball"][1]) * Y_M)
    return min(1.0, max(0.0, 1.0 - d / X_M))


def advance_value(raw) -> float:
    """ADVANCE_TOTAL x p^2 (p: closeness)."""
    p = closeness(raw)
    return ADVANCE_TOTAL * p * p


def approach_potential(raw) -> float:
    """APPROACH_TOTAL x p (p: closeness), whoever has the ball."""
    return APPROACH_TOTAL * closeness(raw)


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
        self.approach_phi = None if raw is None else approach_potential(raw)  # None: first call sets it
        self.touched = raw is not None and int(raw["ball_owned_team"]) == 0  # loose clock armed
        self.loose_steps = 0        # how long the ball has been loose (clock steps)
        self.loose_paid = 0.0       # loose penalty taken this episode (<= 0)
        self.pass_from = None       # slot whose pass is in flight
        self.pass_steps = 0         # steps that pass has been in flight
        self.passes = {"attempted": 0, "completed": 0, "failed": 0}
        self.hold_player, self.hold_steps, self.hold_paid = -1, 0, 0.0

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

        # Approach: potential-based, gamma x phi(s') - phi(s); phi' stays real at the end.
        phi = APPROACH_TOTAL if delta > 0 else approach_potential(raw)
        if self.approach_phi is not None:
            team["approach"] = APPROACH_GAMMA * phi - self.approach_phi
        self.approach_phi = phi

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
            if e["event"] == "left_foot" and e["button"] in PASS_BUTTONS:
                if self.pass_from is not None:   # a second pass before the first landed
                    self._settle_pass(team, None)
                self.pass_from, self.pass_steps = int(e["slot"]), 0
                self.passes["attempted"] += 1

        owner = (int(raw["ball_owned_team"]), int(raw.get("ball_owned_player", -1)))
        if self.pass_from is not None:
            self.pass_steps += 1
            if delta > 0 or owner == (0, self.pass_from):
                self.pass_from = None            # we scored, or he took it back: neutral
            elif owner[0] == 0:
                self._settle_pass(team, True)
            elif owner[0] == 1 or not open_play or terminal:
                self._settle_pass(team, False)

        # Hold: a penalty rising with how long one of ours has kept the ball without kicking.
        kicked = any(e["event"] == "left_foot" for e in kicks)
        if owner[0] == 0 and open_play and not kicked:
            if owner[1] != self.hold_player:
                self.hold_player, self.hold_steps = owner[1], 0
            self.hold_steps += 1
        elif not (owner[0] == -1 and open_play and not kicked and self._near_holder(raw)):
            self.hold_player, self.hold_steps = -1, 0
        over = self.hold_steps * STEP_S - HOLD_FREE_S
        if owner[0] == 0 and over > 0:
            pen = HOLD_MAX * min(1.0, over / HOLD_RAMP_S)
            pen = max(pen, HOLD_EPISODE_MAX - self.hold_paid)
            team["hold"] = pen
            self.hold_paid += pen

        # Loose: a penalty rising with how long nobody has had the ball.
        self.touched |= owner[0] == 0
        in_flight = self.pass_from is not None and self.pass_steps * STEP_S <= PASS_FLIGHT_S
        if owner[0] != -1 or not open_play:
            self.loose_steps = 0
        elif self.touched and not in_flight:
            self.loose_steps += 1
            pen = LOOSE_MAX * min(1.0, self.loose_steps * STEP_S / LOOSE_RAMP_S)
            pen = max(pen, LOOSE_EPISODE_MAX - self.loose_paid)
            team["loose"] = pen
            self.loose_paid += pen

        p = present.astype(np.float32)
        out = {k: (v * p).astype(np.float32) for k, v in team.items()}
        duty = np.asarray(duty_ok, np.float32)
        out["duty"] = np.where((duty == 1.0) & present, DUTY_BONUS, 0.0).astype(np.float32)
        return out

    def _near_holder(self, raw) -> bool:
        team = raw["left_team"]
        if not 0 <= self.hold_player < len(team):
            return False
        me = np.asarray(team[self.hold_player][:2], np.float64)
        d = (np.asarray(raw["ball"][:2], np.float64) - me) * (X_M, Y_M)
        return float(np.hypot(*d)) < HOLD_GAP_M

    def _settle_pass(self, team: dict, completed: bool | None) -> None:
        """completed: True reached a teammate, False they got it / it went out / the
        episode ended, None superseded by another pass (counted as failed, no penalty)."""
        if completed:
            self.passes["completed"] += 1
            if self.passes["completed"] <= PASS_PAID_MAX:
                team["pass"] += PASS_COMPLETED
        else:
            self.passes["failed"] += 1
            if completed is False:
                team["pass_fail"] += PASS_FAILED
        self.pass_from = None
