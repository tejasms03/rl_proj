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
                        Only "left_foot" kicks count (the passer owned the ball): a first-time
                        pass, the game's AI's usual pass in the academy drills, is invisible
                        to it (checkpoint log, "Stage B pass reward"); see pass_done.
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
    on_target     team  +0.1 when a shot of ours (shot / curl shot / chip leaving the foot) is
                        on target: it goes in, their keeper is next on the ball (raw owner),
                        or it goes behind for a corner (a save; only the keeper can have
                        touched it in a drill without defenders). Paid for the first
                        ON_TARGET_PAID_MAX shots on target of an episode. With
                        on_target_range_m set (env config key of that name) the +0.1 is
                        scaled by max(0, 1 - d / range), d = metres from the ball to the
                        centre of their goal when the shot leaves the foot: nothing from
                        the range or beyond, rising linearly to the full +0.1 at the goal.
                        Unset (the default): every shot on target pays the full +0.1. With
                        on_target_box_m set (env config key) the payment is flat inside the box
                        instead: the full +0.1 from within on_target_box_m, falling linearly to 0
                        at on_target_range_m (FAR_SHOT_M when unset), measured from the shooter as
                        no_shot does; first-time shots are then tracked too. A shot stops
                        counting once one of ours has the ball again, play stops for
                        anything but a corner, or SHOT_FLIGHT_S have passed.
    out           team  -0.05 on the last step of an episode that a drill ends because the
                        ball went out of play (terminated, no goal), except the corner won
                        by a shot on target. Never fires in matches (they don't end there).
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
                        last struck shot (first time included) was taken further than FAR_SHOT_M
                        (or on_target_range_m when set) from the centre of their goal, measured
                        from the shooter as no_shot does, so that goal nets +0.3
                        instead of +1. Goals from inside the range, and goals without a shot
                        of ours (carried in, an own goal of theirs), are not touched. Not for
                        matches: there a goal is a goal.
    duty          own   +0.002 per step while duty_ok == 1.0 (NaN-safe)

Curriculum keys (2026-12-03). Each is an indicator: 1 on the step its event happens, else 0
(pass_first +1 / -1), so a preset's weight carries the size and the sign. An "attack" is one
team's spell on the ball: the once-per-attack keys start afresh whenever the ball changes
teams (last raw owner, which is the possession memory without its 1 s forgetting), so they
work in matches as well as in one-attack drills. Only struck kicks count: kick events
"left_foot" and "first_time" (a loose ball struck without the engine ever reporting him as
its owner, actions.py), never "missed". A first-time kick is also our touch of the ball
(for out_off_us and lose_ball) unless they were the last team on it: then it is a
clearance, and counts for nothing.
    shot_on_target  team  the attack's first struck shot scores, their keeper is next on the
                          ball, or it goes behind for a corner to us (turned behind by their
                          keeper or a defender: the raw observation has no touch without
                          ownership, so a block counts too)
    shot_wide       team  play stops (goal kick, throw-in, corner to them) with one of our
                          struck shots the last thing that happened to the ball
    out_off_us      team  play stops for a goal kick to them or a throw-in to them, ours last
                          on the ball, not from a shot. Throw-in "to them": always, unless the
                          engine hands it to us while they have outfield players (against a
                          keeper alone it hands us our own kick-out)
    timeout         team  the truncation step of an attack drill (its 30 s limit)
    pass_first      team  the attack's first struck pass, settled when someone is next on the
                          ball: +1 a different one of ours, -1 one of theirs; 0 if the passer
                          takes it back, play stops, we score or the episode ends first
    lose_ball       team  they take the ball in open play while ours had it; never when one of
                          our struck shots is the last thing that happened to the ball (a
                          save or a block isn't a lost ball)
    win_ball        team  one of ours (keeper included) takes the ball in open play while they
                          had it: once per their attack by construction
    foul            team  play stops for a free kick or penalty while they were the last team
                          on the ball (the team on the ball is the one fouled; the raw
                          observation doesn't say whose kick it is), or one of ours gets a
                          card; once per stoppage
    advance_attack  team  advance per attack: the same p^2 curve, measured from where the ball
                          is when the attack starts, and starting afresh at every change of
                          team. Identical to advance in a one-attack drill; for matches, where
                          advance's once-per-episode best runs out in the first minute
    duty_pot        own   potential-based pull toward info["duty_target"] for a player whose
                          judged duty is D2 press or D5 mark: phi = -0.002 x metres to the
                          target (0 when no such duty applies); pays DUTY_POT_GAMMA x phi' -
                          phi. phi' is the real value on the last step too, so no ending is free

Stage B passing keys (2026-12-07). Built from how the game's AI passes in
academy_pass_and_shoot_with_keeper: the passer strikes a loose ball first time (he never owns
it), and in 8 of 20 passes the receiver shoots first time without ever owning it either. The
older `pass` term needs both owners, so it saw none of those passes.
    pass_done     team  1 per completed pass, for the first PASS_DONE_PAID_MAX of the episode,
                        paid when the attack then gets a shot of ours from within FAR_SHOT_M (or
                        on_target_range_m) or scores; passes never followed by one pay nothing
                        (B_4v4 full run: two passes and then losing the ball beat shooting).
                        A pass starts with a struck kick of ours with a pass button (events
                        "left_foot" or "first_time"). It is completed when a different one of
                        ours either becomes the raw owner or strikes the ball himself (any
                        button, first time included) before anyone else has it. It fails when
                        they have it, play stops, the episode ends or it has been loose for
                        PASS_DONE_FLIGHT_S. The passer getting it back, or the pass itself going
                        in, is neutral. A pass struck on from a received pass starts a new one.
    pass_bonus    team  on our goal: the episode's completed passes beyond PASS_DONE_PAID_MAX,
                        at most PASS_BONUS_MAX (so the weight x count can't outgrow a goal)
    no_shot       team  1 on the last step of an episode (terminated, or an attack drill's time
                        limit) that ends without a goal and without one struck shot of ours
                        (shot / curl shot / chip, "left_foot" or "first_time"; on target or not)
                        taken from within FAR_SHOT_M (or on_target_range_m when set) of the centre
                        of their goal: a long shot doesn't avoid it. With no_shot_range_m set (env
                        config key), only a struck shot from within that distance, or a shot
                        that goes on target from within FAR_SHOT_M (or on_target_range_m), avoids
                        it; the same shot releases pass_done (so a junk shot just inside the line,
                        or a soft long shot at their keeper, pays nothing)

Midfield keys (2026-12-08, ss_*_midfield, preset Midfielder_Policy). Indicators; the preset's
weights carry size and sign.
    final_third   team  1 on the step a midfield drill ends with one of ours on the ball (raw
                        owner, or striking it first time) in their final third (ball x >=
                        THIRD_X). Counts as a goal for pass_done (released), pass_bonus (paid)
                        and no_shot (not charged). With final_third_needs_pass (env config) a
                        reach needs a completed pass in the same attack (since the ball last went
                        to them; one completing on that step counts); without one play goes on.
    their_third   team  1 on the step a midfield drill ends with one of theirs on the ball in
                        our third (ball x <= -THIRD_X); weight -1 mirrors final_third
    possession    team  per open-play step: +1 while one of ours has the ball (raw owner), -1
                        while one of theirs has it, 0 while loose or in a stoppage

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
        "chase", "pass", "pass_fail", "loose", "hold", "duty",
        "shot_on_target", "shot_wide", "out_off_us", "timeout", "pass_first", "lose_ball", "win_ball", "foul",
        "advance_attack", "duty_pot",
        "on_target", "out", "lost", "hurry", "far_goal", "pass_done", "pass_bonus", "no_shot",
        "final_third", "their_third", "possession")
OWN_KEYS = ("duty", "duty_pot")      # per player; every other key is a team term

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
PASS_DONE_PAID_MAX = 2    # completed passes paid by pass_done per episode
PASS_DONE_FLIGHT_S = 4.0  # a pass still loose after this long has failed
PASS_BONUS_MAX = 5        # extra completed passes pass_bonus counts at a goal
HOLD_FREE_S = 1.5         # on the ball this long without kicking is free...
HOLD_RAMP_S = 2.0         # ...then the hold penalty ramps to HOLD_MAX over this long
HOLD_MAX = -0.03          # per step
HOLD_EPISODE_MAX = -1.0
HOLD_GAP_M = 0.9          # loose but this close to the holder: still his (touch gaps)
ON_TARGET = 0.1
ON_TARGET_PAID_MAX = 1   # shots on target paid per episode
SHOT_FLIGHT_S = 3.0      # a shot counts as "in flight" at most this long
OUT_PENALTY = -0.05
LOST_PENALTY = -0.3
FAR_GOAL = -0.7          # with the goal's +1: a long-range goal is worth 0.3
THIRD_X = 1 / 3          # the thirds of the pitch, x in pitch units (midfield drills)
FAR_SHOT_M = 27.2        # the last quarter of the pitch; on_target_range_m replaces it when set
HURRY_TOTAL = -0.2       # the most the time cost takes in one episode
HURRY_TAU_S = 10.0       # its default time constant
STEP_S = 0.1             # one env step (outfield/config.py)
DUTY_BONUS = 0.002
GOAL_KICK, FREE_KICK, CORNER, THROW_IN, PENALTY = 2, 3, 4, 5, 6   # the engine's game modes (0 = open play)
STRUCK = ("left_foot", "first_time")   # kick events that are a struck ball (the curriculum keys)
SHOT_REOWN_STEPS = 5      # the shooter "has" the ball again this soon after striking it: still the same shot
DUTY_POT_PER_M = 0.002
DUTY_POT_GAMMA = 0.99     # = the trainer's ppo.gamma, which keeps the shaping policy-invariant
DUTY_POT_DUTIES = (2, 5)  # info["duty_active"] codes of D2 press and D5 mark (duties.DUTY_CODES)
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


def cards(raw) -> int:
    """Our yellow cards plus our players sent off, so far this episode."""
    yellow = raw.get("left_team_yellow_card")
    active = raw.get("left_team_active")
    return (0 if yellow is None else int(np.sum(yellow))) + (0 if active is None else int(np.sum(~np.asarray(active, bool))))


def duty_potential(raw, duty_active, duty_target) -> np.ndarray:
    """float64[11]: -DUTY_POT_PER_M x metres from each player judged on D2 press or D5 mark to
    his duty target (metres, team frame, +y up: duties.to_m); 0 for everyone else."""
    phi = np.zeros(N)
    if duty_active is None or duty_target is None:
        return phi
    ours = np.asarray(raw["left_team"], np.float64)[:, :2]
    for i in range(min(N, len(ours))):
        target = np.asarray(duty_target[i], np.float64)
        if int(duty_active[i]) in DUTY_POT_DUTIES and np.isfinite(target).all():
            phi[i] = -DUTY_POT_PER_M * math.hypot(ours[i, 0] * X_M - target[0], -ours[i, 1] * Y_M - target[1])
    return phi


class RewardTerms:
    """Per-episode state lives here; reset() at every episode start."""

    def __init__(self, on_target_range_m: float | None = None, hurry_tau_s: float | None = None,
                 shaping_gamma: float | None = None, no_shot_range_m: float | None = None,
                 on_target_box_m: float | None = None):
        """on_target_range_m: None pays every shot on target in full; a distance in metres
        scales the payment by how close to their goal the shot was taken (see on_target).
        hurry_tau_s: the time constant of the hurry cost in seconds (None: HURRY_TAU_S).
        shaping_gamma: the gamma of the potential-based terms (chase, approach, duty_pot); must
        equal the trainer's ppo.gamma to keep them policy-invariant (None: their 0.99).
        no_shot_range_m: None lets any struck shot within the shooting range cancel no_shot and
        release pass_done; a distance needs a shot from within it or one that goes on target
        from within the shooting range.
        on_target_box_m: None keeps on_target's scaling; a distance pays it in full within that
        distance and linearly less out to the shooting range, and tracks first-time shots."""
        if on_target_box_m is not None:
            box, reach = float(on_target_box_m), float(on_target_range_m or FAR_SHOT_M)
            if not 0.0 < box < reach:
                raise ValueError(f"on_target_box_m must be in (0, {reach}), got {on_target_box_m}")
        self.on_target_box_m = None if on_target_box_m is None else float(on_target_box_m)
        if no_shot_range_m is not None and not float(no_shot_range_m) > 0.0:
            raise ValueError(f"no_shot_range_m must be positive, got {no_shot_range_m}")
        self.no_shot_range_m = None if no_shot_range_m is None else float(no_shot_range_m)
        if shaping_gamma is not None and not 0.0 < float(shaping_gamma) <= 1.0:
            raise ValueError(f"shaping_gamma must be in (0, 1], got {shaping_gamma}")
        g = None if shaping_gamma is None else float(shaping_gamma)
        self.chase_gamma = CHASE_GAMMA if g is None else g
        self.approach_gamma = APPROACH_GAMMA if g is None else g
        self.duty_pot_gamma = DUTY_POT_GAMMA if g is None else g
        if on_target_range_m is not None and not float(on_target_range_m) > 0.0:
            raise ValueError(f"on_target_range_m must be positive, got {on_target_range_m}")
        self.on_target_range_m = None if on_target_range_m is None else float(on_target_range_m)
        tau = HURRY_TAU_S if hurry_tau_s is None else float(hurry_tau_s)
        if not tau > 0.0:
            raise ValueError(f"hurry_tau_s must be positive, got {hurry_tau_s}")
        self.hurry_tau_steps = tau / STEP_S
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
        # Curriculum keys: whose attack it is, and what has already happened in it.
        owner = -1 if raw is None else int(raw["ball_owned_team"])
        self.mode = 0 if raw is None else int(raw["game_mode"])   # last step's game mode
        self.side = owner                 # the last team on the ball (-1: nobody yet)
        self.attacking = owner == 0 and self.mode == 0   # ours had it last in open play, no stoppage since
        self.defending = owner == 1 and self.mode == 0   # the same for them
        self.shot = None                  # our struck shot still "live": {slot, steps, first}
        self.first_shot_done = False      # this attack's first struck shot has been taken
        self.first_pass = None            # None: none yet; int: the passer, in flight; "done"
        self.cards = 0 if raw is None else cards(raw)
        self.foul_paid = False            # a foul already counted in this stoppage
        self.attack_best = 0.0 if raw is None else advance_value(raw)  # advance_attack paid or given; None: set at our next touch
        self.duty_phi = None              # duty_pot's potential of the last state; None: first call sets it
        self.t = 0                  # steps played this episode (the hurry clock)
        self.shot_steps = None      # steps our last shot has been in flight (None: no shot)
        self.shot_scale = 1.0       # share of ON_TARGET that shot would earn (its distance)
        self.shots = {"attempted": 0, "on_target": 0}
        self.pd_from = None         # pass_done: slot whose pass is in flight
        self.pd_steps = 0           # steps it has been in flight
        self.pd = {"attempted": 0, "completed": 0, "failed": 0, "first_time_received": 0}
        self.shot_struck = False    # no_shot: a struck shot of ours in range this episode
        self.last_shot_m = None     # far_goal: the shooter's distance at our last struck shot
        self.ot_shot_m = None       # the shooter's distance at the shot on_target is tracking
        self.pd_pending = 0         # pass_done: completed passes not paid yet
        self.att_completed = 0      # completed passes since the ball last went to them
        self.pd_paid = 0            # pass_done: completed passes paid this episode

    def __call__(self, raw, memory_team: int, present: np.ndarray, delta: int, whistle: bool,
                 kicks: list[dict], duty_ok: np.ndarray,
                 attack_failed: bool = False, terminal: bool = False, *, timeout: bool = False,
                 duty_active=None, duty_target=None, third: int = 0) -> dict[str, np.ndarray]:
        """raw: this step's raw left-team observation; memory_team: the
        possession memory's team; delta: goal difference change this step;
        whistle: the episode ended at a real final whistle; attack_failed: a
        drill ended on a lost ball or the ball going out (see attack_fail);
        terminal: the episode terminated here (not truncated), so chase's phi' = 0;
        timeout: an attack drill hit its time limit on this step (truncated);
        duty_active, duty_target: this step's info["duty_active"] / ["duty_target"]
        (duties.py), for duty_pot (None: no duties, the term is 0); third: a midfield drill
        ended here with one of ours on the ball in their final third (+1) or one of theirs in
        ours (-1), 0 otherwise (env.py)."""
        team = {k: 0.0 for k in KEYS if k not in OWN_KEYS}
        team["goal"] = float(delta)
        team["final_third"] = float(third > 0)
        team["their_third"] = float(third < 0)
        scored = delta > 0 or third > 0     # a reach counts as a goal for pass_done / no_shot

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

        # Approach: potential-based, gamma x phi(s') - phi(s); phi' stays real at the end.
        phi = APPROACH_TOTAL if delta > 0 else approach_potential(raw)
        if self.approach_phi is not None:
            team["approach"] = self.approach_gamma * phi - self.approach_phi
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
        team["chase"] = self.chase_gamma * phi - self.phi
        self.phi = phi
        if memory_team == 1 and self.prev_team == 0 and ball_x < OUR_THIRD_X_M:
            team["turnover"] = TURNOVER_PENALTY
        if memory_team != -1:
            self.prev_team = memory_team
        self.prev_ball_x = ball_x if open_play else None

        tracked = ("left_foot",) if self.on_target_box_m is None else STRUCK
        for e in kicks:
            if e["event"] in tracked and e["button"] in SHOT_BUTTONS:
                team["shot_quality"] += SHOT_SCALE * xg(ball_x, -float(raw["ball"][1]) * Y_M)
                self.shot_steps = 0
                self.ot_shot_m = self._shooter_m(raw, e)
                self.shot_scale = self._shot_scale(raw, self.ot_shot_m)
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
                self._settle_pass(team, False)

        # On target: our shot in flight goes in, reaches their keeper or is saved behind.
        saved_behind = saved = went_on_target = False
        if self.shot_steps is not None:
            self.shot_steps += 1
            saved_behind = delta == 0 and int(raw["game_mode"]) == CORNER
            if delta > 0 or owner == (1, 0) or saved_behind:
                saved = delta == 0 and owner == (1, 0)
                self.shots["on_target"] += 1
                went_on_target = True
                if self.shots["on_target"] <= ON_TARGET_PAID_MAX:
                    team["on_target"] = ON_TARGET * self.shot_scale
                self.shot_steps = None
            elif owner[0] != -1 or not open_play or self.shot_steps * STEP_S > SHOT_FLIGHT_S:
                self.shot_steps = None   # ours again, a defender's, wide, or too long ago

        self._pass_done(team, kicks, owner, int(scored), open_play, terminal)
        if owner[0] == 1:
            self.att_completed = 0
        if open_play and owner[0] in (0, 1):
            team["possession"] = 1.0 if owner[0] == 0 else -1.0

        # Our struck shots (first time included), measured one way for no_shot, far_goal and
        # pass_done: the shooter's distance to the centre of their goal (the env's dist_m;
        # the ball's when absent).
        near = FAR_SHOT_M if self.on_target_range_m is None else self.on_target_range_m
        ball_d = math.hypot(X_M - float(raw["ball"][0]) * X_M, float(raw["ball"][1]) * Y_M)
        # A shot that counts as an attempt (cancels no_shot, releases pass_done): struck from
        # within no_shot_range_m or going on target when that is set; otherwise within near.
        real = self.no_shot_range_m
        in_range = False
        for e in kicks:
            if e["event"] in STRUCK and e["button"] in SHOT_BUTTONS:
                self.last_shot_m = float(e.get("dist_m", ball_d))
                in_range |= self.last_shot_m <= (near if real is None else real)
        if real is not None:
            in_range |= went_on_target and self.ot_shot_m is not None and self.ot_shot_m <= near
        self.shot_struck |= in_range

        # pass_done is paid when the attack gets a shot in range or scores; held until then.
        if (in_range or scored) and self.pd_pending:
            pay = min(self.pd_pending, PASS_DONE_PAID_MAX - self.pd_paid)
            team["pass_done"] += float(max(pay, 0))
            self.pd_paid += max(pay, 0)
            self.pd_pending = 0

        # No shot: the episode ends without a goal and without one struck shot of ours in range.
        if (terminal or timeout) and not scored and not self.shot_struck:
            team["no_shot"] = 1.0

        # Far goal: our goal came from a shot taken outside the range.
        if delta > 0 and self.last_shot_m is not None and self.last_shot_m > near:
            team["far_goal"] = FAR_GOAL

        # Out: a drill that ends with the ball out of play (not the corner a save gave us).
        if terminal and not whistle and delta == 0 and not open_play and not saved_behind:
            team["out"] = OUT_PENALTY

        # Lost: a drill that ends with their player on the ball (not a save of our shot).
        if attack_failed and open_play and not saved:
            team["lost"] = LOST_PENALTY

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

        self._curriculum(team, raw, delta, kicks, owner)
        team["timeout"] = 1.0 if timeout else 0.0

        p = present.astype(np.float32)
        out = {k: (v * p).astype(np.float32) for k, v in team.items()}
        duty = np.asarray(duty_ok, np.float32)
        out["duty"] = np.where((duty == 1.0) & present, DUTY_BONUS, 0.0).astype(np.float32)
        # duty_pot: gamma x phi(s') - phi(s) per player; phi' stays real at the end.
        phi = duty_potential(raw, duty_active, duty_target)
        paid = np.zeros(N) if self.duty_phi is None else self.duty_pot_gamma * phi - self.duty_phi
        self.duty_phi = phi
        out["duty_pot"] = (paid * p).astype(np.float32)
        return out

    def _curriculum(self, team: dict, raw, delta: int, kicks: list[dict], owner: tuple[int, int]) -> None:
        """The indicator keys (module docstring). Order within a step: our struck kicks (they
        left the foot before this observation), then what this observation shows."""
        mode = int(raw["game_mode"])
        open_play = mode == 0
        stopped = mode != 0 and self.mode == 0     # play stopped on this step
        ball_x = float(raw["ball"][0])
        for e in kicks:
            if e["event"] not in STRUCK:
                continue
            if e["event"] == "first_time":
                if self.side == 1:
                    continue                       # a clearance: their attack, not ours
                self.side, self.attacking = 0, True   # our touch, though the engine named no owner
            if e["button"] in SHOT_BUTTONS:
                self.shot = {"slot": int(e["slot"]), "steps": 0, "first": not self.first_shot_done}
                self.first_shot_done = True
            elif e["button"] in PASS_BUTTONS:
                self.shot = None                   # a later touch of ours: the shot is over
                if self.first_pass is None:
                    self.first_pass = int(e["slot"])
        if self.shot is not None:
            self.shot["steps"] += 1
        first_shot = self.shot is not None and self.shot["first"]
        in_flight = isinstance(self.first_pass, int)

        if delta != 0:                             # a goal ends the attack
            if delta > 0 and first_shot:
                team["shot_on_target"] = 1.0
            self.shot = None
            self.attacking = self.defending = False
        elif stopped:
            if self.shot is not None:
                if mode == CORNER and ball_x > 0:  # turned behind by their keeper or a defender
                    team["shot_on_target"] = 1.0 if first_shot else 0.0
                elif mode in (GOAL_KICK, CORNER, THROW_IN):
                    team["shot_wide"] = 1.0
            elif self.attacking:
                ours_to_take = owner[0] == 0 and len(raw.get("right_team", ())) > 1
                if (mode == GOAL_KICK and ball_x > 0) or (mode == THROW_IN and not ours_to_take):
                    team["out_off_us"] = 1.0
            if mode in (FREE_KICK, PENALTY) and self.side == 1:
                team["foul"] = 1.0
                self.foul_paid = True
            self.shot = None
            self.attacking = self.defending = False
        elif open_play and owner[0] == 0:
            if self.shot is not None and (owner[1] != self.shot["slot"] or self.shot["steps"] > SHOT_REOWN_STEPS):
                self.shot = None                   # it came back to us: play goes on
            if in_flight and owner[1] != self.first_pass:
                team["pass_first"] = 1.0
            if self.defending:
                team["win_ball"] = 1.0
            self.attacking, self.defending = True, False
        elif open_play and owner[0] == 1:
            if self.shot is not None:              # saved or blocked: not a lost ball
                if owner[1] == 0 and first_shot:
                    team["shot_on_target"] = 1.0
            else:
                if in_flight:
                    team["pass_first"] = -1.0
                if self.attacking:
                    team["lose_ball"] = 1.0
            self.shot = None
            self.attacking, self.defending = False, True
        if in_flight and (delta != 0 or stopped or (open_play and owner[0] != -1)):
            self.first_pass = "done"               # settled, one way or another

        now = cards(raw)
        if now > self.cards and not self.foul_paid:
            team["foul"] = 1.0
            self.foul_paid = mode != 0
        self.cards = now
        if open_play:
            self.foul_paid = False

        # advance_attack (raw owner): as advance, from where this attack started.
        if delta > 0:
            if self.attack_best is not None:
                team["advance_attack"] = ADVANCE_TOTAL - self.attack_best
            self.attack_best = ADVANCE_TOTAL
        elif owner[0] == 0:
            value = advance_value(raw)
            if self.attack_best is None:
                self.attack_best = value
            elif value > self.attack_best:
                team["advance_attack"] = value - self.attack_best
                self.attack_best = value
        elif owner[0] == 1:
            self.attack_best = None                # our next attack is measured from where it starts

        if owner[0] != -1:
            if self.side != -1 and owner[0] != self.side:   # the ball changed teams: a new attack
                self.first_shot_done = False
                self.first_pass = None
            self.side = owner[0]
        self.mode = mode

    def _near_holder(self, raw) -> bool:
        team = raw["left_team"]
        if not 0 <= self.hold_player < len(team):
            return False
        me = np.asarray(team[self.hold_player][:2], np.float64)
        d = (np.asarray(raw["ball"][:2], np.float64) - me) * (X_M, Y_M)
        return float(np.hypot(*d)) < HOLD_GAP_M

    def _pass_done(self, team: dict, kicks: list[dict], owner: tuple[int, int], delta: int,
                   open_play: bool, terminal: bool) -> None:
        """pass_done and pass_bonus (module docstring). Kicks first (they left the foot before
        this observation), then what the observation shows."""
        for e in kicks:
            if e["event"] not in STRUCK:
                continue
            slot = int(e["slot"])
            if self.pd_from is not None and slot != self.pd_from:
                self._pd_settle(team, True)             # struck on by a teammate: received
                self.pd["first_time_received"] += owner != (0, slot)
            if e["button"] in PASS_BUTTONS:
                self.pd_from, self.pd_steps = slot, 0   # a new pass (a repeat replaces his last)
                self.pd["attempted"] += 1
            elif slot == self.pd_from:
                self.pd_from = None                     # the passer shot it himself: neutral
        if self.pd_from is not None:
            self.pd_steps += 1
            if owner[0] == 0 and owner[1] != self.pd_from:
                self._pd_settle(team, True)
            elif owner == (0, self.pd_from) or delta > 0:
                self.pd_from = None                     # he took it back, or it went in: neutral
            elif (owner[0] == 1 or not open_play or terminal
                  or self.pd_steps * STEP_S > PASS_DONE_FLIGHT_S):
                self._pd_settle(team, False)
        if delta > 0:
            extra = self.pd["completed"] - PASS_DONE_PAID_MAX
            team["pass_bonus"] = float(min(max(extra, 0), PASS_BONUS_MAX))

    def attack_has_pass(self, raw, kicks: list[dict]) -> bool:
        """Before this step's call: has this attack (since the ball last went to them) completed a
        pass, counting one that completes on this step (a teammate owns it or strikes it)? For
        env.py's final_third_needs_pass."""
        if self.att_completed > 0:
            return True
        if self.pd_from is None:
            return False
        if int(raw["ball_owned_team"]) == 0 and int(raw.get("ball_owned_player", -1)) != self.pd_from:
            return True
        return any(e["event"] in STRUCK and int(e["slot"]) != self.pd_from for e in kicks)

    def _pd_settle(self, team: dict, completed: bool) -> None:
        if completed:
            self.pd["completed"] += 1
            self.att_completed += 1
            self.pd_pending += 1        # paid at the attack's next shot in range or goal
        else:
            self.pd["failed"] += 1
        self.pd_from = None

    @staticmethod
    def _shooter_m(raw, e: dict) -> float:
        """The shooter's distance to the centre of their goal (the env's dist_m; the ball's when absent)."""
        if "dist_m" in e:
            return float(e["dist_m"])
        return math.hypot(X_M - float(raw["ball"][0]) * X_M, float(raw["ball"][1]) * Y_M)

    def _shot_scale(self, raw, d_shooter: float | None = None) -> float:
        """With on_target_box_m: 1 within the box distance, linear to 0 at the range (FAR_SHOT_M
        when unset), d = the shooter's distance. Else 1 without a range, or max(0, 1 - d / range)
        with d = metres from the ball to the centre of their goal."""
        if self.on_target_box_m is not None:
            reach = self.on_target_range_m or FAR_SHOT_M
            d = d_shooter if d_shooter is not None else self._shooter_m(raw, {})
            return min(1.0, max(0.0, (reach - d) / (reach - self.on_target_box_m)))
        if self.on_target_range_m is None:
            return 1.0
        d = math.hypot(X_M - float(raw["ball"][0]) * X_M, float(raw["ball"][1]) * Y_M)
        return max(0.0, 1.0 - d / self.on_target_range_m)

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
