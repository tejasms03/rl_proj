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
  the kick silently.
- AI plays the ball (`ai_on_ball`): our player on the ball, not winding up a
  kick, is handed to the game's AI (held buttons released first, one per step).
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
BALL_HEIGHT_M = 2.5    # ...and no higher than this (headers count)
INCOMING_S = 1.5       # ...or a loose ball whose path comes that close within this time
WINDUP_S = 1.0         # give up waiting for a kick after this

METRES = np.array([54.4, -83.6])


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


def ball_kickable(raw, present: np.ndarray) -> np.ndarray:
    """[11] bool: ball_reachable, and the ball is this player's own or loose. A press while
    an opponent or a teammate has the ball never becomes a kick: the wind-up drops it at
    once if they have it, else waits up to 1 s (2026-12-05: 146 of 153 pass presses of a
    DAgger copy were made without the ball, none struck)."""
    team, player = int(raw["ball_owned_team"]), int(raw["ball_owned_player"])
    own = np.zeros(N, bool)
    if team == -1:
        own[:] = True
    elif team == 0 and 0 <= player < N:
        own[player] = True
    return ball_reachable(raw, present) & own


RULES = ("shot_zone", "slide_near", "recover", "leash", "touchline", "press_near")
SHOT_ZONE_X, SHOT_ZONE_Y = 0.4, 0.3      # raw: shots only from x >= 0.4 and |y| <= 0.3
SLIDE_M = 2.7                            # slides only with the ball this close
RECOVER_AHEAD_X = 0.05                   # raw: this far ahead of the ball...
RECOVER_DEEPER = 2                       # ...with fewer outfield teammates deeper than him
LEASH_X, LEASH_Y = 0.75, 0.5             # raw distance to the ball that pulls a player back to it
EDGE, EDGE_BALL = 0.03, 0.05             # raw margins to a line, without / with the ball
PITCH_X, PITCH_Y = 1.0, 0.42
PRESS_K = 2                              # press_near: pressure / sliding for this many nearest the ball
_VEC = np.array([move_vector(k) for k in range(MOVE_N)])   # [17, 2] team frame, row 0 = idle


def _sectors_toward(dx: float, dy: float, spread: int = 2) -> np.ndarray:
    """bool[17]: the move sectors within `spread` (22.5° each) of the direction (dx, dy),
    team frame; idle excluded."""
    out = np.zeros(MOVE_N, bool)
    k = direction_index(dx, dy)
    if k == 0:
        return out
    for d in range(-spread, spread + 1):
        out[1 + (k - 1 + d) % 16] = True
    return out


def rule_masks(m: dict[str, np.ndarray], raw, present: np.ndarray, rules,
               counts: dict | None = None) -> None:
    """Hard-coded masks borrowed from OpenRL's football wrapper (plan F1b, 2026-12-06), applied
    in place to the outfield rows. shot_zone / slide_near remove choices; touchline removes
    moves that leave the pitch; leash and recover force a sprint in a 90° cone (toward the
    ball / straight back to our goal), recover winning. Open play only for the move rules;
    the player on the ball is exempt from leash and recover. press_near (2026-12-07): team
    pressure and keeper rush never (any player's keeper rush calls our AI keeper out), pressure
    and sliding only for the PRESS_K present outfield players nearest the ball.
    counts[rule] += rows changed."""
    rules = set(rules)
    unknown = rules - set(RULES)
    if unknown:
        raise ValueError(f"unknown mask rules {sorted(unknown)}; known: {RULES}")
    if not rules:
        return
    left = np.asarray(raw["left_team"], np.float64)[:, :2]
    n = len(left)
    ball = np.asarray(raw["ball"], np.float64)
    owner = (int(raw["ball_owned_team"]), int(raw["ball_owned_player"]))
    open_play = int(raw["game_mode"]) == 0
    pressers: set[int] = set()
    if "press_near" in rules:
        rows = [i for i in range(1, n) if present[i]]
        d = {i: float(np.hypot(*((ball[:2] - left[i]) * METRES))) for i in rows}
        pressers = set(sorted(rows, key=lambda i: d[i])[:PRESS_K])

    def count(rule, i):
        if counts is not None:
            counts[rule] = counts.get(rule, 0) + 1

    for i in range(1, n):
        if not present[i]:
            continue
        x, y = left[i]
        on_ball = owner == (0, i)
        if "shot_zone" in rules and m["ball"][i, 4:7].any() and not (x >= SHOT_ZONE_X and abs(y) <= SHOT_ZONE_Y):
            m["ball"][i, 4:7] = False
            count("shot_zone", i)
        if "slide_near" in rules and m["defend"][i, 3]:
            d = np.hypot(*((ball[:2] - left[i]) * METRES))
            if d > SLIDE_M or owner[0] == 0:
                m["defend"][i, 3] = False
                count("slide_near", i)
        if "press_near" in rules:
            before = m["defend"][i].copy()
            m["defend"][i, 2] = m["defend"][i, 4] = False
            if i not in pressers:
                m["defend"][i, 1] = m["defend"][i, 3] = False
            if (before != m["defend"][i]).any():
                count("press_near", i)
        if not open_play:
            continue
        allowed = m["move"][i].copy()
        if "touchline" in rules:
            margin = EDGE_BALL if on_ball else EDGE
            out_x = -1 if x <= -PITCH_X + margin else (1 if x >= PITCH_X - margin else 0)
            out_y = 0   # team frame y = -raw y
            if y >= PITCH_Y - margin:
                out_y = -1
            elif y <= -PITCH_Y + margin:
                out_y = 1
            if out_x or out_y:
                leaving = (_VEC[:, 0] * out_x > 1e-9) | (_VEC[:, 1] * out_y > 1e-9)
                if (allowed & leaving).any():
                    allowed &= ~leaving
                    count("touchline", i)
        forced = None
        if "leash" in rules and not on_ball:
            dx, dy = ball[0] - x, ball[1] - y
            if abs(dx) > LEASH_X or abs(dy) > LEASH_Y:
                forced, rule = _sectors_toward(dx * METRES[0], dy * METRES[1]), "leash"
        if "recover" in rules and not on_ball and owner[0] != 0 and x > ball[0] + RECOVER_AHEAD_X:
            deeper = int((left[1:, 0] < x).sum())
            if deeper < RECOVER_DEEPER:
                forced, rule = _sectors_toward(-1.0, 0.0), "recover"
        if forced is not None:
            both = forced & allowed
            allowed = both if both.any() else forced
            m["speed"][i] = False
            m["speed"][i, 1] = True                       # sprint
            count(rule, i)
        m["move"][i] = allowed


def masks(raw, possession_team: int, present: np.ndarray, keeper_agent: bool,
          ai_slots=(), strict_kick_mask: bool = True, rules=(),
          rule_counts: dict | None = None) -> dict[str, np.ndarray]:
    """Which choices each head allows next step. Absent players: only index 0.
    strict_kick_mask: kicks only on one's own or a loose ball (ball_kickable); False is the
    mask before 2026-12-05 (any ball within reach, whoever has it). rules: rule_masks names
    (none by default: today's masks)."""
    m = {name: np.zeros((N, size), bool) for name, size in HEADS.items()}
    for name in m:
        m[name][:, 0] = True
    m["move"][present] = True
    m["speed"][present] = True
    reach = (ball_kickable if strict_kick_mask else ball_reachable)(raw, present)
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
    rule_masks(m, raw, present, rules, rule_counts)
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


class Adapter:
    def __init__(self, ai_on_ball: bool = True, keeper_agent: bool = False, ai_slots=(),
                 fetch_first_touch: bool = False):
        self.ai_on_ball, self.keeper_agent = ai_on_ball, keeper_agent
        # Slots the game's AI plays all the time (as slot 0 when keeper="builtin").
        self.ai_slots = set(ai_slots) | (set() if keeper_agent else {0})
        # Attack drills: until one of ours first has the ball, our outfield player nearest it
        # is walked straight to it (the ball starts ~1 m from the starter, and a near-random
        # policy walks away from it; the game's AI would sometimes one-touch it away). Those
        # steps are overridden, so they stay out of the actor loss.
        self.fetch_first_touch = fetch_first_touch
        self.touched = False
        self.kicks: dict[int, Kick] = {}

    def reset(self):
        self.kicks = {}
        self.touched = False
        self.executed = {head: np.zeros(N, bool) for head in (*HEADS, "power")}
        self.handed = np.zeros(N, bool)

    def commands(self, raw_list, actions: dict[str, np.ndarray], mask: dict[str, np.ndarray],
                 present: np.ndarray, step: int, teacher: np.ndarray | None = None):
        """Engine actions for our n players, plus per-player bookkeeping:
        overridden [11], the button class pressed ([11] of None / 'pass' /
        'shot' / 'defend') and kick events. `self.executed` then holds, per
        head, bool[11]: False where that head's choice did not reach the
        engine this step (overridden, or a held-button change deferred
        because a kick, a slide or another change took the step's button).

        teacher (DAgger, optional bool[11]): hand these players to the game's AI
        this step, after the kick wind-up (handing over mid wind-up would cancel
        the kick) and before ai_on_ball. Held buttons are released first, one per
        step, so a request can take a few steps to become a hand-off.
        `self.handed` [11] is True only where builtin_ai was actually sent
        because of the request."""
        n = len(raw_list)
        raw = raw_list[0]
        owner = (int(raw["ball_owned_team"]), int(raw["ball_owned_player"]))
        self.touched |= owner[0] == 0
        fetcher, fetch_dir = -1, (0.0, 0.0)
        if self.fetch_first_touch and not self.touched:
            fetcher, fetch_dir = _nearest_to_ball(raw, present, n)
        out: list = [ACTION["idle"]] * n
        overridden = np.zeros(N, bool)
        pressed: list[str | None] = [None] * N
        events: list[dict] = []
        self.executed = {head: np.zeros(N, bool) for head in (*HEADS, "power")}
        self.handed = np.zeros(N, bool)
        for i in range(n):
            if not present[i]:
                continue
            held = {name for name, on in zip(STICKY, raw_list[i]["sticky_actions"]) if on}
            if i in self.ai_slots:
                out[i], overridden[i] = _hand_to_ai(held), True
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
                if not left_foot and kick.steps * STEP_S < WINDUP_S and owner[0] != 1:
                    out[i], overridden[i] = (ACTION["idle"], -1.0, *kick.direction), True
                    continue
                del self.kicks[i]
                events.append(dict(slot=i, button=kick.button, power=kick.power, step=step,
                                   event="left_foot" if left_foot else "expired"))
            if teacher is not None and teacher[i]:
                out[i], overridden[i] = _hand_to_ai(held), True
                self.handed[i] = out[i] == ACTION["builtin_ai"]
                continue
            if self.ai_on_ball and owner == (0, i):
                out[i], overridden[i] = _hand_to_ai(held), True
                continue
            out[i], pressed[i] = self._policy(i, held, actions, mask, owner, step, events)
        return out, overridden, pressed, events

    def _policy(self, i, held, actions, mask, owner, step, events):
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
