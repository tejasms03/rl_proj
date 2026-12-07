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
    pass          team  per pass of ours (short / high / long / through ball) leaving the foot,
                        settled when it lands: +0.3 when a different one of ours is next on
                        the ball (raw owner), paid for the first PASS_PAID_MAX completed passes
                        of an episode only (no farming by passing back and forth); -0.3 when
                        they are next on it, it goes out of play or the episode ends with it
                        in flight. Neutral if the passer takes it back himself or we score.
    loose         team  -0.03 x min(t / 4 s, 1) per step the ball is loose in open play (raw
                        owner nobody), t = how long it has been loose. The clock resets
                        whenever anyone has the ball or play stops, starts only after our
                        first touch, and is paused while one of our passes is in flight (for
                        up to PASS_FLIGHT_S, so a "pass" knocked into space doesn't dodge it).
                        At most LOOSE_EPISODE_MAX (-1, a goal's worth) per episode: one long
                        dead-ball time-out would otherwise outweigh several goals.
    attack_fail   team  -0.1 on the last step of an episode that a drill ends because
                        we lost the ball or it went out of play (terminated, outcome
                        lost_ball / out_of_play: attack scenes). Never fires in matches.
    on_target     team  +0.1 when a shot of ours (shot / curl shot / chip leaving the foot) is
                        on target: it goes in, their keeper is next on the ball (raw owner),
                        or it goes behind for a corner (a save; only the keeper can have
                        touched it in a drill without defenders). Paid for the first
                        ON_TARGET_PAID_MAX shots on target of an episode. With
                        on_target_range_m set (env config key of that name) the +0.1 is
                        scaled by max(0, 1 - d / range), d = metres from the ball to the
                        centre of their goal when the shot leaves the foot: nothing from
                        the range or beyond, rising linearly to the full +0.1 at the goal.
                        Unset (the default): every shot on target pays the full +0.1. A shot stops
                        counting once one of ours has the ball again, play stops for
                        anything but a corner, or SHOT_FLIGHT_S have passed.
    out           team  -0.05 on the last step of an episode that a drill ends because the
                        ball went out of play (terminated, no goal), except the corner won
                        by a shot on target. Never fires in matches (they don't end there).
    pass_first    team  the episode's first pass of ours only: +0.1 when a different one of
                        ours is next on the ball, -0.1 when one of theirs is. Nothing when
                        it goes out (that is `out`), the passer takes it back, we score or
                        the episode ends with it in flight. Later passes pay nothing.
    lost          team  -0.3 on the last step of an episode that a drill ends because they
                        took the ball in open play (terminated, outcome lost_ball), except
                        their keeper saving a shot of ours that counted as on target.
                        Never fires in matches.
    hurry         team  a time cost that pushes the attack to finish: step t of the episode
                        (t = 1, 2, ...) costs -0.2 x (e^(-(t-1)/tau) - e^(-t/tau)), tau =
                        hurry_tau_s (env config key, default 10 s) in steps. The cost per
                        step decays exponentially and the total after T steps is
                        -0.2 x (1 - e^(-T/tau)): -0.05 after 3 s, -0.13 after 10 s, -0.17
                        after 20 s with the default, never more than -0.2.
    far_goal      team  a drill rule against long-range goals: -0.7 on a goal of ours whose
                        last shot left the foot further than FAR_SHOT_M (or on_target_range_m
                        when set) from the centre of their goal, so that goal nets +0.3
                        instead of +1. Goals from inside the range, and goals without a shot
                        of ours (carried in, an own goal of theirs), are not touched. Not for
                        matches: there a goal is a goal.
    duty          own   +0.002 per step while duty_ok == 1.0 (NaN-safe)

Zero-sum terms (PPO fine-tune in 11 v 11, 2026-12-06). Each key already holds our part minus
theirs, so our team's total per step is minus their team's total. Their part of a per-player
term is their team's sum spread over our ten outfield players (minus their mean).

    holding       team  +0.0001 while one of ours has the ball (raw owner), -0.0001 while
                        one of theirs has it
    pass_goal     team  at our goal: +0.05 x completed passes in the possession that ended in
                        it; at theirs: -0.05 x their completed passes in that possession. A
                        completed pass = the raw owner goes from one player to a different one
                        of the same team with only loose steps between; the other team touching
                        the ball, a kick-off or a goal starts a new possession
    grouping      own   -0.001 if one of our outfield teammates is within GROUP_M of this
                        outfield player; + the mean of the same penalty over their outfield
    out_of_bounds own   -0.001 if this outfield player is off the pitch (raw |x| > 1 or
                        |y| > 0.42); + the mean of the same penalty over their outfield
    chase_zs      team  chase made zero-sum: potential phi = CHASE_PER_M x (metres from their
                        nearest outfield player to the ball - metres from ours) while the ball is
                        loose in open play, else 0 (their part counts 0 when they have no outfield
                        player); pays gamma x phi' - phi, gamma = shaping_gamma (phi' = 0 on a
                        terminal step). Winning the race to a loose ball pays, losing it costs
                        the same; any loop nets zero, and their team's version is exactly minus
                        ours.
    recovery      team  +0.05 when we win the ball from them, -0.05 when they win it from us
                        (2026-12-07): the raw owner's team changes from the possession's last
                        team to the other, with only loose open-play steps between (no step
                        with game mode != 0 since the last touch). A kick-off or a goal starts a
                        new possession; a restart after the ball goes out or a foul doesn't
                        count, so a shot wide or a clearance into touch costs nothing.
    territory_zs  team  potential phi = TERRITORY x raw ball x (our frame: -1 our goal line, +1
                        theirs), paid gamma x phi' - phi (phi' = 0 on a terminal step). Already
                        zero-sum: their version is exactly minus ours. Pushing the ball back pays,
                        letting them carry it toward our goal costs, every step (2026-12-07)
    press_zs      team  potential phi = PRESS_PER_M x (metres from their nearest outfield player to
                        our carrier while we own it (raw owner), or minus the metres from our
                        nearest outfield player to their carrier while they own it), in open play;
                        0 when loose (chase_zs) or stopped. Closing down their carrier pays, being
                        closed down costs; their version is exactly minus ours (2026-12-07)
    def_outcome   team  defence drill (def_11v11): +1 on the step the episode ends because we won
                        the ball (outcome won_ball); goals against come from `goal` (2026-12-07)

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
        "chase", "pass", "loose", "on_target", "out", "pass_first", "lost", "hurry", "far_goal", "duty",
        "holding", "pass_goal", "grouping", "out_of_bounds", "chase_zs", "recovery",
        "territory_zs", "press_zs", "def_outcome")
OWN_KEYS = ("duty", "grouping", "out_of_bounds")   # per player; the rest are team terms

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
PASS_BUTTONS = ("short_pass", "high_pass", "long_pass", "through_ball")
PASS_COMPLETED, PASS_FAILED = 0.3, -0.3
PASS_PAID_MAX = 2        # completed passes paid per episode: their total (0.6) stays below a goal
PASS_FLIGHT_S = 2.0      # the loose clock is paused at most this long per pass
LOOSE_MAX = -0.03        # per step, reached after LOOSE_RAMP_S
LOOSE_RAMP_S = 4.0
LOOSE_EPISODE_MAX = -1.0  # the most the term takes in one episode
ON_TARGET = 0.1
ON_TARGET_PAID_MAX = 1   # shots on target paid per episode
SHOT_FLIGHT_S = 3.0      # a shot counts as "in flight" at most this long
OUT_PENALTY = -0.05
PASS_FIRST_COMPLETED, PASS_FIRST_TO_THEM = 0.1, -0.1
LOST_PENALTY = -0.3
FAR_GOAL = -0.7          # with the goal's +1: a long-range goal is worth 0.3
FAR_SHOT_M = 27.2        # the last quarter of the pitch; on_target_range_m replaces it when set
HURRY_TOTAL = -0.2       # the most the time cost takes in one episode
HURRY_TAU_S = 10.0       # its default time constant
MODE_CORNER = 4          # engine game mode (docs/manager_reward_shaping_plan.md §6)
STEP_S = 0.1             # one env step (outfield/config.py)
DUTY_BONUS = 0.002
X_M = 54.4
Y_M = 83.6
HOLDING = 0.0001         # zero-sum terms (2026-12-06)
PASS_GOAL = 0.05
GROUPING = -0.001
GROUP_M = 3.0
OUT_OF_BOUNDS = -0.001
PITCH_X, PITCH_Y = 1.0, 0.42   # raw units
MODE_KICKOFF = 1
RECOVERY = 0.05          # zero-sum ball winning (2026-12-07)
TERRITORY = 0.05         # territory_zs: phi per raw unit of ball x (the pitch is 2 units long)
PRESS_PER_M = 0.005      # press_zs, as CHASE_PER_M
PRESSED_M = 5.0          # defence counter: one of ours this close to their carrier
DEF_WON = 1.0            # def_outcome
POTENTIAL_KEYS = ("chase", "chase_zs", "territory_zs", "press_zs")   # gamma must equal ppo.gamma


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


def _nearest_m(team: np.ndarray, raw) -> float | None:
    if not len(team):
        return None
    d = np.hypot((team[:, 0] - float(raw["ball"][0])) * X_M, (team[:, 1] - float(raw["ball"][1])) * Y_M)
    return float(d.min())


def chase_zs_potential(raw) -> float:
    """CHASE_PER_M x (their nearest outfield player's metres to the ball - ours) while it is
    loose in open play; 0 otherwise. Their part is 0 without opponents (drills)."""
    if int(raw["ball_owned_team"]) != -1 or int(raw["game_mode"]) != 0:
        return 0.0
    ours = _nearest_m(np.asarray(raw["left_team"], np.float64).reshape(-1, 2)[1:, :2], raw)
    if ours is None:
        return 0.0
    theirs = _nearest_m(np.asarray(raw.get("right_team", np.zeros((0, 2))), np.float64).reshape(-1, 2)[1:, :2], raw)
    return CHASE_PER_M * ((theirs if theirs is not None else 0.0) - ours)


def territory_potential(raw) -> float:
    """TERRITORY x the ball's raw x (our frame)."""
    return TERRITORY * float(raw["ball"][0])


def _to_carrier_m(team: np.ndarray, carrier: np.ndarray) -> float | None:
    """Metres from the nearest of `team` (raw [n, 2], outfield) to `carrier` (raw [2])."""
    if not len(team):
        return None
    return float(np.hypot((team[:, 0] - carrier[0]) * X_M, (team[:, 1] - carrier[1]) * Y_M).min())


def carrier_gap(raw) -> tuple[int, float] | None:
    """(owner team, metres from the other team's nearest outfield player to the carrier) while
    someone has the ball in open play; None when loose, stopped or unmeasurable."""
    team, player = int(raw["ball_owned_team"]), int(raw.get("ball_owned_player", -1))
    if team not in (0, 1) or int(raw["game_mode"]) != 0 or player < 0:
        return None
    ours = np.asarray(raw["left_team"], np.float64).reshape(-1, 2)[:, :2]
    theirs = np.asarray(raw.get("right_team", np.zeros((0, 2))), np.float64).reshape(-1, 2)[:, :2]
    carriers, chasers = (ours, theirs) if team == 0 else (theirs, ours)
    if player >= len(carriers):
        return None
    d = _to_carrier_m(chasers[1:], carriers[player])
    return None if d is None else (team, d)


def press_potential(raw) -> float:
    """PRESS_PER_M x (their nearest to our carrier) or -PRESS_PER_M x (our nearest to theirs)."""
    gap = carrier_gap(raw)
    if gap is None:
        return 0.0
    team, d = gap
    return PRESS_PER_M * d if team == 0 else -PRESS_PER_M * d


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


def grouped(pos: np.ndarray) -> np.ndarray:
    """pos: [n, 2] raw positions of one team's outfield players -> bool[n], True where
    another of them is within GROUP_M."""
    if len(pos) < 2:
        return np.zeros(len(pos), bool)
    m = np.asarray(pos, np.float64) * np.array([X_M, Y_M])
    d = np.hypot(m[:, None, 0] - m[None, :, 0], m[:, None, 1] - m[None, :, 1])
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1) < GROUP_M


def off_pitch(pos: np.ndarray) -> np.ndarray:
    """pos: [n, 2] raw positions -> bool[n], True outside the pitch lines."""
    p = np.asarray(pos, np.float64).reshape(-1, 2)
    return (np.abs(p[:, 0]) > PITCH_X) | (np.abs(p[:, 1]) > PITCH_Y)


class RewardTerms:
    """Per-episode state lives here; reset() at every episode start."""

    def __init__(self, on_target_range_m: float | None = None, hurry_tau_s: float | None = None,
                 shaping_gamma: float | None = None):
        """on_target_range_m: None pays every shot on target in full; a distance in metres
        scales the payment by how close to their goal the shot was taken (see on_target).
        hurry_tau_s: the time constant of the hurry cost in seconds (None: HURRY_TAU_S)."""
        if on_target_range_m is not None and not float(on_target_range_m) > 0.0:
            raise ValueError(f"on_target_range_m must be positive, got {on_target_range_m}")
        self.on_target_range_m = None if on_target_range_m is None else float(on_target_range_m)
        tau = HURRY_TAU_S if hurry_tau_s is None else float(hurry_tau_s)
        if not tau > 0.0:
            raise ValueError(f"hurry_tau_s must be positive, got {hurry_tau_s}")
        self.hurry_tau_steps = tau / STEP_S
        # gamma of the potential-based terms (chase, chase_zs); must equal the trainer's ppo.gamma
        self.shaping_gamma = CHASE_GAMMA if shaping_gamma is None else float(shaping_gamma)
        if not 0.0 < self.shaping_gamma <= 1.0:
            raise ValueError(f"shaping_gamma must be in (0, 1], got {shaping_gamma}")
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
        self.phi_zs = 0.0 if raw is None else chase_zs_potential(raw)
        self.phi_terr = 0.0 if raw is None else territory_potential(raw)
        self.phi_press = 0.0 if raw is None else press_potential(raw)
        self.touched = raw is not None and int(raw["ball_owned_team"]) == 0  # loose clock armed
        self.loose_steps = 0        # how long the ball has been loose (clock steps)
        self.loose_paid = 0.0       # loose penalty taken this episode (<= 0)
        self.pass_from = None       # slot whose pass is in flight
        self.pass_steps = 0         # steps that pass has been in flight
        self.passes = {"attempted": 0, "completed": 0, "failed": 0}
        self.t = 0                  # steps played this episode (the hurry clock)
        self.shot_steps = None      # steps our last shot has been in flight (None: no shot)
        self.shot_scale = 1.0       # share of ON_TARGET that shot would earn (its distance)
        self.shot_dist = None       # metres from their goal of our last shot this episode
        self.shots = {"attempted": 0, "on_target": 0}
        self.chain_owner = None     # (team, player) last on the ball in this possession
        self.chain_passes = 0       # completed passes of chain_owner's team in it
        self.stopped = False        # play stopped (game mode != 0) since the last touch
        self.zero_sum = {k: 0 for k in ("holding_us", "holding_them", "passes_us", "passes_them",
                                        "goal_passes_us", "goal_passes_them", "grouped_us",
                                        "grouped_them", "off_pitch_us", "off_pitch_them",
                                        "won_us", "won_them", "their_possessions",
                                        "their_carrier_steps", "pressed_steps")}
        if raw is not None:
            self._chain(raw)

    def _chain(self, raw) -> int:
        """Follow the raw owner: count completed passes, start a new possession when the
        other team has it or at a kick-off. Returns +1 when we won the ball from them in open
        play this step, -1 when they won it from us, else 0 (recovery)."""
        mode = int(raw["game_mode"])
        if mode == MODE_KICKOFF:
            self.chain_owner, self.chain_passes = None, 0
        self.stopped |= mode != 0
        owner = (int(raw["ball_owned_team"]), int(raw.get("ball_owned_player", -1)))
        if owner[0] == -1:
            return 0
        last = self.chain_owner
        won = 0
        if last is not None and last[0] != owner[0] and not self.stopped:
            won = 1 if owner[0] == 0 else -1
            self.zero_sum["won_us" if won > 0 else "won_them"] += 1
        if last is None or last[0] != owner[0]:
            self.chain_passes = 0
            if owner[0] == 1:
                self.zero_sum["their_possessions"] += 1
        elif last[1] != owner[1]:
            self.chain_passes += 1
            self.zero_sum["passes_us" if owner[0] == 0 else "passes_them"] += 1
        self.chain_owner = owner
        self.stopped = False
        return won

    def __call__(self, raw, memory_team: int, present: np.ndarray, delta: int, whistle: bool,
                 kicks: list[dict], duty_ok: np.ndarray,
                 attack_failed: bool = False, terminal: bool = False,
                 outcome: str | None = None) -> dict[str, np.ndarray]:
        """raw: this step's raw left-team observation; memory_team: the
        possession memory's team; delta: goal difference change this step;
        whistle: the episode ended at a real final whistle; attack_failed: a
        drill ended on a lost ball or the ball going out (see attack_fail);
        terminal: the episode terminated here (not truncated), so chase's phi' = 0;
        outcome: the episode's outcome on its last step (def_outcome)."""
        team = {k: 0.0 for k in KEYS if k not in OWN_KEYS}
        team["goal"] = float(delta)

        # Zero-sum team terms: holding, and passes in a possession that ends in a goal.
        zs = self.zero_sum
        held_by = int(raw["ball_owned_team"])
        if held_by in (0, 1):
            team["holding"] = HOLDING if held_by == 0 else -HOLDING
            zs["holding_us" if held_by == 0 else "holding_them"] += 1
        if delta != 0:
            scorer = 0 if delta > 0 else 1
            if self.chain_owner is not None and self.chain_owner[0] == scorer:
                team["pass_goal"] = PASS_GOAL * self.chain_passes * (1 if scorer == 0 else -1)
                zs["goal_passes_us" if scorer == 0 else "goal_passes_them"] += self.chain_passes
            self.chain_owner, self.chain_passes = None, 0
        else:
            team["recovery"] = RECOVERY * self._chain(raw)

        # Hurry: an exponentially decaying cost per step, at most HURRY_TOTAL per episode.
        self.t += 1
        team["hurry"] = HURRY_TOTAL * (math.exp(-(self.t - 1) / self.hurry_tau_steps)
                                       - math.exp(-self.t / self.hurry_tau_steps))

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
        team["chase"] = self.shaping_gamma * phi - self.phi
        self.phi = phi
        phi_zs = 0.0 if terminal else chase_zs_potential(raw)
        team["chase_zs"] = self.shaping_gamma * phi_zs - self.phi_zs
        self.phi_zs = phi_zs
        phi_terr = 0.0 if terminal else territory_potential(raw)
        team["territory_zs"] = self.shaping_gamma * phi_terr - self.phi_terr
        self.phi_terr = phi_terr
        phi_press = 0.0 if terminal else press_potential(raw)
        team["press_zs"] = self.shaping_gamma * phi_press - self.phi_press
        self.phi_press = phi_press
        gap = carrier_gap(raw)
        if gap is not None and gap[0] == 1:
            zs["their_carrier_steps"] += 1
            zs["pressed_steps"] += int(gap[1] <= PRESSED_M)
        if outcome == "won_ball":
            team["def_outcome"] = DEF_WON
        if memory_team == 1 and self.prev_team == 0 and ball_x < OUR_THIRD_X_M:
            team["turnover"] = TURNOVER_PENALTY
        if memory_team != -1:
            self.prev_team = memory_team
        self.prev_ball_x = ball_x if open_play else None

        for e in kicks:
            if e["event"] == "left_foot" and e["button"] in SHOT_BUTTONS:
                team["shot_quality"] += SHOT_SCALE * xg(ball_x, -float(raw["ball"][1]) * Y_M)
                self.shot_steps = 0
                self.shot_scale = self._shot_scale(raw)
                self.shot_dist = math.hypot(X_M - float(raw["ball"][0]) * X_M, float(raw["ball"][1]) * Y_M)
                self.shots["attempted"] += 1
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
                self._settle_pass(team, False, to_them=owner[0] == 1)

        # On target: our shot in flight goes in, reaches their keeper or is saved behind.
        saved_behind = saved = False
        if self.shot_steps is not None:
            self.shot_steps += 1
            saved_behind = delta == 0 and int(raw["game_mode"]) == MODE_CORNER
            if delta > 0 or owner == (1, 0) or saved_behind:
                saved = delta == 0 and owner == (1, 0)
                self.shots["on_target"] += 1
                if self.shots["on_target"] <= ON_TARGET_PAID_MAX:
                    team["on_target"] = ON_TARGET * self.shot_scale
                self.shot_steps = None
            elif owner[0] != -1 or not open_play or self.shot_steps * STEP_S > SHOT_FLIGHT_S:
                self.shot_steps = None   # ours again, a defender's, wide, or too long ago

        # Far goal: our goal came from a shot taken outside the range.
        far = FAR_SHOT_M if self.on_target_range_m is None else self.on_target_range_m
        if delta > 0 and self.shot_dist is not None and self.shot_dist > far:
            team["far_goal"] = FAR_GOAL

        # Out: a drill that ends with the ball out of play (not the corner a save gave us).
        if terminal and not whistle and delta == 0 and not open_play and not saved_behind:
            team["out"] = OUT_PENALTY

        # Lost: a drill that ends with their player on the ball (not a save of our shot).
        if attack_failed and open_play and not saved:
            team["lost"] = LOST_PENALTY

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
        out.update(self._own_zero_sum(raw, present))
        return out

    def _own_zero_sum(self, raw, present: np.ndarray) -> dict[str, np.ndarray]:
        """grouping / out_of_bounds: our outfield player's own penalty, plus minus the mean
        of their outfield players' (their team's sum spread over our outfield)."""
        ours = np.asarray(raw["left_team"], np.float64).reshape(-1, 2)[1:, :2]
        theirs = np.asarray(raw.get("right_team", np.zeros((0, 2))), np.float64).reshape(-1, 2)[1:, :2]
        n = len(ours)
        out = {}
        for key, test, penalty, name in (("grouping", grouped, GROUPING, "grouped"),
                                         ("out_of_bounds", off_pitch, OUT_OF_BOUNDS, "off_pitch")):
            own = np.zeros(N, np.float64)
            hit_us = test(ours) if n else np.zeros(0, bool)
            own[1:1 + n] = penalty * hit_us
            hit_them = test(theirs) if len(theirs) else np.zeros(0, bool)
            their_sum = penalty * float(hit_them.sum())
            spread = their_sum / max(1, n)
            v = own.copy()
            v[1:1 + n] -= spread
            out[key] = np.where(present, v, 0.0).astype(np.float32)
            self.zero_sum[f"{name}_us"] += int(hit_us.sum())
            self.zero_sum[f"{name}_them"] += int(hit_them.sum())
        return out

    def _shot_scale(self, raw) -> float:
        """1 without a range; else max(0, 1 - d / range), d = metres from the ball to the
        centre of their goal."""
        if self.on_target_range_m is None:
            return 1.0
        d = math.hypot(X_M - float(raw["ball"][0]) * X_M, float(raw["ball"][1]) * Y_M)
        return max(0.0, 1.0 - d / self.on_target_range_m)

    def _settle_pass(self, team: dict, completed: bool | None, to_them: bool = False) -> None:
        """completed: True reached a teammate, False they got it / it went out / the
        episode ended, None superseded by another pass (counted as failed, no penalty).
        to_them: a failed pass that one of theirs is on (pass_first's penalty)."""
        first = self.passes["completed"] + self.passes["failed"] == 0  # the episode's first pass
        if completed:
            self.passes["completed"] += 1
            if self.passes["completed"] <= PASS_PAID_MAX:
                team["pass"] += PASS_COMPLETED
            if first:
                team["pass_first"] += PASS_FIRST_COMPLETED
        else:
            self.passes["failed"] += 1
            if completed is False:
                team["pass"] += PASS_FAILED
                if first and to_them:
                    team["pass_first"] += PASS_FIRST_TO_THEM
        self.pass_from = None
