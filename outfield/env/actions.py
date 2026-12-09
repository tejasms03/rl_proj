"""Five action heads in, one engine command per player out.

Heads (docs/training_plan.md §2.2):
    move    17  idle + 16 directions, 22.5° apart, counter-clockwise from "toward
                their goal" in the team frame (+y up the screen). Sent as the
                engine's analog direction (verified: within ~2° of the target,
                and it survives a builtin_ai hand-off).
    speed    3  walk, sprint, close control (sticky sprint / dribble, toggled on change)
    ball     8  none, short pass, high pass, long pass, shot, curl shot, chip, through ball
    defend   5  none, pressure, team pressure, sliding, keeper rush
    power    1  kick power in [0, 1], used only when a kick is pressed

The engine takes one button per player per step. Priority: a kick, then
sliding, then one sticky toggle (sprint, dribble, pressure, team pressure,
keeper rush, in that order), else idle. Movement goes alongside every one of
them as the analog direction, so it is never delayed.

Rules from the duty lab (docs/CONTEXT.md §7):
- Kick wind-up: after a kick is pressed the player stays on our control,
  holding the kick's direction, until the ball has left his foot (or 1 s),
  whatever the policy says; a hand-off to the game's AI then would cancel
  the kick silently. The ball leaving him only counts as the kick
  ("left_foot") if it moves away at >= KICK_STRIKE_REL_MS relative to him;
  slower, he lost it before striking it (a dribble touch rolling off while he
  turns to aim) and the event is "missed": no pass, no shot, the kick ends.
  Measured (outfield/scripted/pass_strike_check.py): misses 2.3-4.2 m/s,
  sprint touches <= 3.5, the slowest real strike (chip, power 0) 6.9.
  A first-time kick (a loose ball within reach, e.g. the ball an attack drill starts with) is
  struck without the engine ever reporting him as the owner, so it can never be "left_foot".
  It gets its own event, "first_time": during a wind-up in which he hasn't had the ball, the
  ball was within BALL_REACH_M of him and slower than KICK_STRIKE_REL_MS relative to him one
  step, and faster the next, with nobody owning it. Added 2026-12-03 for the curriculum reward
  keys (rewards.py); the wind-up and the other events are exactly as before (it still ends in
  "expired"), so older terms and metrics don't see first-time kicks.
- AI plays the ball (`ai_on_ball`): our player on the ball, not winding up a
  kick, is handed to the game's AI (held buttons released first, one per step).
- No dribbling (`no_dribble`, a training drill): our player on the ball stands still unless he
  presses a kick; the move head then only aims the kick (GRF passes go roughly where the
  direction points). His move choice on those standing steps is not executed (left out of the
  loss), so a warm-started policy's dribbling is kept for when the drill is switched off.
- Moment policies (docs/policies/CONTRACT.md): `ai_slots` can change inside a game
  (`OutfieldEnv.set_policy_slots`), and `actions["defer"]` (optional bool[11]) hands a
  player to the game's AI for that step only. Either way a kick wind-up already under way
  is finished first (at most WINDUP_S), then the AI takes him; held buttons are released
  one per step before builtin_ai (`_hand_to_ai`), as for any AI slot.
- Keeper rush tells the game's *AI* keeper to come out: outfield players only.
- The keeper (slot 0) may only walk or sprint, pass (short, high, long), and
  choose no defensive action: see `masks`.

`overridden[i]` is True on every step where the policy's choice for player
i was not what reached the engine (keeper left to the AI, AI on the ball,
kick wind-up): training should leave those steps out of the policy loss.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from gfootball.env import football_action_set

from outfield.config import STEP_S

N = 11
_V4 = [a._name for a in football_action_set.get_action_set({"action_set": "v4"})]
ACTION = {name: i for i, name in enumerate(_V4)}
STICKY = [a._name for a in football_action_set.get_sticky_actions({"action_set": "v4"})]
DIRECTIONS = STICKY[:8]

MOVE_N = 17
SPEED = ("walk", "sprint", "close_control")
BALL = ("none", "short_pass", "high_pass", "long_pass", "shot", "curl_shot", "chip", "through_ball")
DEFEND = ("none", "pressure", "team_pressure", "sliding", "keeper_rush")
HEADS = {"move": MOVE_N, "speed": len(SPEED), "ball": len(BALL), "defend": len(DEFEND)}
KICK_CLASS = {"short_pass": "pass", "high_pass": "pass", "long_pass": "pass", "through_ball": "pass",
              "shot": "shot", "curl_shot": "shot", "chip": "shot"}
TOGGLES = ("sprint", "dribble", "pressure", "team_pressure", "keeper_rush")

BALL_REACH_M = 2.0     # kicks allowed with the ball this close...
HOLD_M = 0.9           # no_dribble: still "his" ball while loose this close (the engine's owner
                       # flickers to nobody between touches; ~1 m is where it gives the ball to him).
                       # Wider freezes him next to a ball he can't reach: tried 3 m, it deadlocked.
BALL_HEIGHT_M = 2.5    # ...and no higher than this (headers count)
INCOMING_S = 1.5       # ...or a loose ball whose path comes that close within this time
WINDUP_S = 1.0         # give up waiting for a kick after this
KICK_STRIKE_REL_MS = 5.5   # the ball left him this fast relative to him: struck ("left_foot"); slower:
                           # "missed" (pass_strike_check: misses 2.3-4.2, sprint touch <= 3.5, chip 6.9)

METRES = np.array([54.4, -83.6])


def ball_speed_rel(raw, i: int) -> float:
    """|ball velocity - player i's velocity| in m/s (ball_direction and left_team_direction are
    the move per step, pitch units)."""
    vb = np.asarray(raw["ball_direction"], np.float64)[:2] * METRES / STEP_S
    vp = np.asarray(raw["left_team_direction"][i], np.float64)[:2] * METRES / STEP_S
    return float(np.hypot(*(vb - vp)))


def ball_gap(raw, i: int) -> float:
    """Metres from player i to the ball (on the ground)."""
    return float(np.hypot(*((np.asarray(raw["ball"], np.float64)[:2]
                             - np.asarray(raw["left_team"][i], np.float64)[:2]) * METRES)))


def player_speed(raw, i: int) -> float:
    return float(np.hypot(*(np.asarray(raw["left_team_direction"][i], np.float64)[:2] * METRES / STEP_S)))


def move_vector(k: int) -> tuple[float, float]:
    """Head-A index -> unit analog direction (team frame, +y up = engine frame)."""
    if k <= 0:
        return 0.0, 0.0
    angle = (k - 1) * 2 * math.pi / 16
    return math.cos(angle), math.sin(angle)


def direction_index(dx: float, dy: float) -> int:
    """Inverse of move_vector for a direction in the team frame (metres, y up)."""
    if dx == 0 and dy == 0:
        return 0
    return 1 + int(round(math.atan2(dy, dx) / (2 * math.pi / 16))) % 16


# --- masks -----------------------------------------------------------------------------

def ball_reachable(raw, present: np.ndarray) -> np.ndarray:
    """[11] bool: the ball is at the player's feet (≤ 2 m, low enough), or a
    loose ball's path comes that close within INCOMING_S."""
    us = np.zeros((N, 2))
    n = len(raw["left_team"])
    us[:n] = np.asarray(raw["left_team"])[:, :2] * METRES
    ball = np.asarray(raw["ball"])
    ball_m = ball[:2] * METRES
    near = (np.linalg.norm(us - ball_m, axis=1) <= BALL_REACH_M) & (ball[2] <= BALL_HEIGHT_M)
    if raw["ball_owned_team"] == -1:
        step_m = np.asarray(raw["ball_direction"])[:2] * METRES
        for k in range(1, int(INCOMING_S / STEP_S) + 1):
            near |= np.linalg.norm(us - (ball_m + k * step_m), axis=1) <= BALL_REACH_M
    return near & present


def masks(raw, possession_team: int, present: np.ndarray, keeper_agent: bool,
          ai_slots=()) -> dict[str, np.ndarray]:
    """Which choices each head allows next step. Absent players: only index 0."""
    m = {name: np.zeros((N, size), bool) for name, size in HEADS.items()}
    for name in m:
        m[name][:, 0] = True
    m["move"][present] = True
    m["speed"][present] = True
    reach = ball_reachable(raw, present)
    m["ball"][reach, 1:] = True
    if possession_team == 1:  # they have it (possession memory)
        rows = present.copy()
        m["defend"][rows, 1] = True                       # pressure
        m["defend"][rows, 2] = True                       # team pressure
        m["defend"][rows, 3] = True                       # sliding
        m["defend"][rows, 4] = True                       # keeper rush (outfield only, below)
    # The keeper (slot 0) has a smaller set (agreed with G, 2026-11-24): he
    # walks or sprints, distributes with passes, and saves through
    # keeper_auto_save, not with tackles.
    m["speed"][0, 2] = False                              # no close control
    m["ball"][0, 4:8] = False                             # no shot, curl shot, chip, through ball
    m["defend"][0, 1] = False                             # no pressure
    m["defend"][0, 2] = False                             # no team pressure
    m["defend"][0, 3] = False                             # no sliding
    m["defend"][0, 4] = False                             # no keeper rush: it calls the *AI* keeper out
    if not keeper_agent:                                  # slot 0 is the game's AI: nothing to choose
        for name in m:
            m[name][0, 1:] = False
    for i in ai_slots:                                    # outfield slots left to the game's AI
        for name in m:
            m[name][i, 1:] = False
    return m


# --- the adapter -----------------------------------------------------------------------------

@dataclass
class Kick:
    button: str
    power: float
    direction: tuple[float, float]
    steps: int = 0
    had_ball: bool = False
    press_speed: float = 0.0   # his running speed (m/s) when he pressed it
    gap: float = float("inf")  # the last step's distance from him to the ball (m)...
    rel: float = float("inf")  # ...and the ball's speed relative to him (first-time strike check)
    struck: bool = False       # a first-time strike has been reported for this press


class Adapter:
    def __init__(self, ai_on_ball: bool = True, keeper_agent: bool = False,
                 fetch_first_touch: bool = False, no_dribble: bool = False, ai_slots=()):
        self.ai_on_ball, self.keeper_agent = ai_on_ball, keeper_agent
        # Slots the game's AI plays all the time (as slot 0 when keeper="builtin").
        self.ai_slots = set(ai_slots) | (set() if keeper_agent else {0})
        self.no_dribble = no_dribble
        self.last_owner = -1   # our last player on the ball (no_dribble's between-touches check)
        # Attack drills: until one of ours first has the ball, our outfield player nearest it
        # is walked straight to it (the ball starts ~1 m from the starter, and a near-random
        # policy walks away from it; the game's AI would sometimes one-touch it away). Those
        # steps are overridden, so they stay out of the actor loss.
        self.fetch_first_touch = fetch_first_touch
        self.touched = False
        self.their_touch = False   # they had the ball before we did: no fetching (their kick-off)
        self.kicks: dict[int, Kick] = {}
        self.deferred = np.zeros(N, bool)   # handed to the AI this step by actions["defer"]

    def reset(self):
        self.kicks = {}
        self.touched = False
        self.their_touch = False
        self.last_owner = -1
        self.executed = {head: np.zeros(N, bool) for head in (*HEADS, "power")}
        self.deferred = np.zeros(N, bool)

    def commands(self, raw_list, actions: dict[str, np.ndarray], mask: dict[str, np.ndarray],
                 present: np.ndarray, step: int):
        """Engine actions for our n players, plus per-player bookkeeping:
        overridden [11], the button class pressed ([11] of None / 'pass' /
        'shot' / 'defend') and kick events. `self.executed` then holds, per
        head, bool[11]: False where that head's choice did not reach the
        engine this step (overridden, or a held-button change deferred
        because a kick, a slide or another change took the step's button)."""
        n = len(raw_list)
        raw = raw_list[0]
        owner = (int(raw["ball_owned_team"]), int(raw["ball_owned_player"]))
        self.touched |= owner[0] == 0
        self.their_touch |= owner[0] == 1 and not self.touched
        if owner[0] != -1:
            self.last_owner = owner[1] if owner[0] == 0 else -1
        holder = self._holder(raw, owner) if self.no_dribble else -1
        fetcher, fetch_dir = -1, (0.0, 0.0)
        if self.fetch_first_touch and not self.touched and not self.their_touch:
            fetcher, fetch_dir = _nearest_to_ball(raw, present, n)
        out: list = [ACTION["idle"]] * n
        overridden = np.zeros(N, bool)
        pressed: list[str | None] = [None] * N
        events: list[dict] = []
        self.executed = {head: np.zeros(N, bool) for head in (*HEADS, "power")}
        defer = actions.get("defer")
        self.deferred = np.zeros(N, bool)
        for i in range(n):
            if not present[i]:
                continue
            held = {name for name, on in zip(STICKY, raw_list[i]["sticky_actions"]) if on}
            # The game's AI plays him this step: an AI slot, or the policy deferred this step
            # (actions["defer"], moment policies). A kick he is winding up is finished first
            # (at most WINDUP_S), so a pass or shot the policy chose is never silently dropped.
            ai_now = i in self.ai_slots or (defer is not None and bool(defer[i]))
            self.deferred[i] = ai_now and i not in self.ai_slots
            if ai_now and i not in self.kicks:
                # An AI slot is overridden (not the policy's step); a deferral the policy chose is
                # its own action (the defer head trains on it; the other heads didn't execute).
                out[i], overridden[i] = _hand_to_ai(held), i in self.ai_slots
                continue
            if i == fetcher:
                out[i], overridden[i] = (ACTION["idle"], -1.0, *fetch_dir), True
                continue
            kick = self.kicks.get(i)
            if kick is not None:
                kick.steps += 1
                on_ball = owner == (0, i)
                kick.had_ball |= on_ball
                left_foot = kick.had_ball and not on_ball
                gap, rel = ball_gap(raw, i), ball_speed_rel(raw, i)
                if (not kick.had_ball and not kick.struck and owner[0] == -1
                        and kick.gap <= BALL_REACH_M and kick.rel < KICK_STRIKE_REL_MS <= rel):
                    kick.struck = True   # struck first time: he never "had" it
                    events.append(dict(slot=i, button=kick.button, power=kick.power, step=step,
                                       event="first_time", rel_speed=rel, press_speed=kick.press_speed))
                kick.gap, kick.rel = gap, rel
                if not left_foot and kick.steps * STEP_S < WINDUP_S and owner[0] != 1:
                    out[i], overridden[i] = (ACTION["idle"], -1.0, *kick.direction), True
                    continue
                del self.kicks[i]
                # The ball leaving him is the kick only if it was struck: a dribble touch rolling
                # off while he turns to aim also takes it off him (Test 1a-bis).
                rel = ball_speed_rel(raw, i) if left_foot else float("nan")
                event = ("left_foot" if rel >= KICK_STRIKE_REL_MS else "missed") if left_foot else "expired"
                events.append(dict(slot=i, button=kick.button, power=kick.power, step=step, event=event,
                                   rel_speed=rel, press_speed=kick.press_speed))
            if ai_now:                  # the kick is over: now the AI takes him
                out[i], overridden[i] = _hand_to_ai(held), i in self.ai_slots
                continue
            if self.ai_on_ball and owner == (0, i):
                out[i], overridden[i] = _hand_to_ai(held), True
                continue
            out[i], pressed[i] = self._policy(i, held, actions, mask, owner, step, events,
                                              stand=i == holder)
            if i in self.kicks and self.kicks[i].steps == 0 and pressed[i] in ("pass", "shot"):
                self.kicks[i].press_speed = player_speed(raw, i)
                events[-1]["press_speed"] = self.kicks[i].press_speed
                self.kicks[i].gap, self.kicks[i].rel = ball_gap(raw, i), ball_speed_rel(raw, i)
        return out, overridden, pressed, events

    def _holder(self, raw, owner) -> int:
        """no_dribble: the player of ours on the ball: the engine's owner, or between touches
        (owner nobody) our last owner while the ball is within HOLD_M of him; else -1."""
        if owner[0] == 0:
            return owner[1]
        if owner[0] == -1 and self.last_owner >= 0:
            me = np.asarray(raw["left_team"][self.last_owner][:2], np.float64)
            d = (np.asarray(raw["ball"][:2], np.float64) - me) * (54.4, 83.6)
            if math.hypot(*d) < HOLD_M:
                return self.last_owner
        return -1

    def _policy(self, i, held, actions, mask, owner, step, events, stand=False):
        def choice(head):
            k = int(actions[head][i])
            return k if 0 <= k < mask[head].shape[1] and mask[head][i, k] else 0
        dx, dy = move_vector(choice("move"))
        speed, ball, defend = choice("speed"), choice("ball"), choice("defend")
        power = float(np.clip(actions["power"][i], 0.0, 1.0))
        want = {"sprint": speed == 1, "dribble": speed == 2, "pressure": defend == 1,
                "team_pressure": defend == 2, "keeper_rush": defend == 4}
        pending = [name for name in TOGGLES if want[name] != (name in held)]
        ex = self.executed
        ex["move"][i] = ex["ball"][i] = True

        def settled(sent=None):
            left = [p for p in pending if p != sent]
            ex["speed"][i] = not any(p in ("sprint", "dribble") for p in left)
            ex["defend"][i] = not any(p in ("pressure", "team_pressure", "keeper_rush") for p in left)

        if stand and not ball:          # no_dribble: on the ball and not kicking: stay put
            dx, dy = 0.0, 0.0
            ex["move"][i] = False
        if ball:
            button = BALL[ball]
            self.kicks[i] = Kick(button, power, (dx, dy), had_ball=owner == (0, i))
            events.append(dict(slot=i, button=button, power=power, step=step, event="pressed"))
            settled()
            ex["power"][i] = True
            if DEFEND[defend] == "sliding":
                ex["defend"][i] = False  # the kick took the step's button
            return (ACTION[button], power, dx, dy), KICK_CLASS[button]
        if DEFEND[defend] == "sliding":
            settled()
            ex["defend"][i] = True
            return (ACTION["sliding"], -1.0, dx, dy), "defend"
        for name in pending:
            settled(name)
            cls = "defend" if want[name] and name in ("pressure", "team_pressure", "keeper_rush") else None
            return (ACTION[name if want[name] else f"release_{name}"], -1.0, dx, dy), cls
        settled()
        return (ACTION["idle"], -1.0, dx, dy), None


def _nearest_to_ball(raw, present, n) -> tuple[int, tuple[float, float]]:
    """Our outfield player nearest the ball and the unit direction to it (team frame, +y up)."""
    ball = np.asarray(raw["ball"][:2], np.float64)
    best, best_d, best_v = -1, math.inf, (0.0, 0.0)
    for i in range(1, n):
        if not present[i]:
            continue
        dx, dy = (ball - np.asarray(raw["left_team"][i][:2])) * (54.4, -83.6)
        d = math.hypot(dx, dy)
        if d < best_d:
            best, best_d, best_v = i, d, ((dx / d, dy / d) if d > 1e-6 else (0.0, 0.0))
    return best, best_v


def _hand_to_ai(held) -> int:
    """Release held buttons first (one per step), else builtin_ai: buttons
    still held would leak into the AI's play."""
    for name in TOGGLES:
        if name in held:
            return ACTION[f"release_{name}"]
    if any(d in held for d in DIRECTIONS):
        return ACTION["release_direction"]
    return ACTION["builtin_ai"]
