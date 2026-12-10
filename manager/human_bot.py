"""A bot that plays like Tejas: one Madrid player at a time, through the same buttons and stick as
the PS controller, everyone else default AI (2026-12-09). Used to test Barca's tactics against the
opponent the demo actually has: one human.

Measured in his 2026-12-09 recordings (logs/match_*.npz; numbers in docs/human_bot/PREREGISTERED.md):
  attack ("direct"): longest passes of any habit, a quarter of them in behind, no crosses, short
    carries, many shots from over 20 m;
  defence: sprint held most of the time, run at the carrier, team-press bursts, ~18 slides a match,
    frequent switching.

    from manager.human_bot import HumanBot, demo_config
    env = football_env.FootballEnv(gconfig.Config(demo_config(seed)))
    bot = HumanBot(seed); obs = env.reset()
    obs, r, done, info = env.step([bot.act(obs[0])])
"""
import os
import random

import numpy as np

from gfootball.env import football_action_set as FA

MX, MY = 54.4, 81.0          # observation units -> metres (x: half length, y: 0.42 = 34 m)
A = {str(a): a for a in FA.get_action_set({"action_set": "full"})}
KICK_STEPS = 2               # steps the kick button is held before release (10 steps / s)

# Behaviour knobs (fitted to his recordings; values are part of the pre-registration).
P_LONG_SHOT = 0.06   # per step, 22-30 m out with nobody within 1.5 m
P_MID_SHOT = 0.30    # per step, 16-22 m out (any pressure)
P_TEAM_PRESS = 0.018  # per step, carrier in our half within 20 m
TEAM_PRESS_STEPS = 10
P_SLIDE = 0.04       # per step within 1.6 m of the carrier
SWITCH_GAP_M = 3.0   # switch when a team-mate is this much closer to the ball
SWITCH_COOLDOWN = 10
HOLD_MIN, HOLD_MAX = 3, 14   # steps on the ball before looking for a pass
STAND_OFF_M = 6.5    # goal-side distance kept from the carrier before closing in
JOCKEY_M = 3.0       # within this of the carrier, sprint is let go
P_RUSH = 0.03       # per step, carrier 3-8 m away: hold circle (pressure) to close him down
RUSH_STOP_M = 2.2   # ... until this close (or RUSH_MAX_STEPS), then let go and jockey
RUSH_MAX_STEPS = 3
JOCKEY_STEPS = 12   # a jockey spell after a rush lasts this long (1.2 s)
JOCKEY_HOLD_M = 7.0 # hold L2 (jockey) while the carrier is within this
FINAL_THIRD_X = 0.35 # beyond this (observation x) he carries at goal instead of passing, unless pressed


def demo_config(seed, difficulty=1.0):
    """The demo game's settings (grf_tools/play_gamepad.py --madrid), headless, 10 steps / s."""
    import grf_tools.play_gamepad as pg
    from gfootball.env.scenario_builder import CLASICO_SQUADS
    os.environ.setdefault("RL_SLIDE_LATCH_MS", "300")
    os.environ.setdefault("RL_SLIDE_VS_CARRIER", "1")
    values = {
        "action_set": "full", "players": ["agent:left_players=1"], "real_time": False,
        "level": "11_vs_11_stochastic", "keep_match_length": True, "injury_time": True,
        "game_engine_random_seed": int(seed),
        "left_team_difficulty": difficulty, "right_team_difficulty": difficulty,
        "left_team_name": "Real Madrid", "left_team_short_name": "RMA", "left_team_kit": "madrid_home",
        "right_team_name": "FC Barcelona", "right_team_short_name": "FCB", "right_team_kit": "barca_home",
    }
    for side, key in (("left", "right"), ("right", "left")):   # as --madrid: home = Madrid squad
        names = {str(i): pg._player_entry(n) for i, n in enumerate(CLASICO_SQUADS[key].split(",")) if n.strip()}
        values.setdefault("player_overrides", {})[side] = names
    # play_gamepad's argparse defaults: --pitch normal, --power-assist 0.5, --windup 2.0
    values.update(pg.V1, pitch_condition="normal", pass_power_assist=0.5, kick_windup_speed=2.0)
    return values


def _m(p):
    return np.array([p[0] * MX, p[1] * MY])


class HumanBot:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.reset_state()

    def reset_state(self):
        self.hold = 0
        self.hold_limit = self.rng.randint(HOLD_MIN, HOLD_MAX)
        self.kick = None           # (action, power, dx, dy, steps_left)
        self.sprint = False
        self.team_press = 0        # steps left
        self.sliding = False
        self.switch_cd = 0
        self.setpiece_wait = 0
        self.rush = 0              # steps of circle held so far (0 = not rushing)
        self.just_rushed = False
        self.jockey = False
        self.jockey_left = 0

    # --- helpers -----------------------------------------------------------------------------
    @staticmethod
    def _dir(frm, to):
        d = _m(to) - _m(frm)
        n = np.linalg.norm(d)
        if n < 1e-6:
            return 0.0, 0.0
        return float(d[0] / n), float(-d[1] / n)    # analog +y is up = observation -y

    def _out(self, action, dx=0.0, dy=0.0, power=-1.0):
        return (A[action] if isinstance(action, str) else action, power, dx, dy)

    def _toggles_off(self):
        if self.rush:
            self.rush = 0
            return "release_pressure"
        if self.jockey:
            self.jockey = False
            return "release_dribble"
        if self.team_press:
            self.team_press = 0
            return "release_team_pressure"
        if self.sliding:
            self.sliding = False
            return "release_sliding"
        return None

    # --- policy ------------------------------------------------------------------------------
    def act(self, o):
        me_i = o["active"]
        me = o["left_team"][me_i]
        ball = o["ball"][:2]
        self.switch_cd = max(0, self.switch_cd - 1)

        # a kick in progress: hold the button, then release it
        if self.kick:
            a, pw, dx, dy, left = self.kick
            if left > 0:
                self.kick = (a, pw, dx, dy, left - 1)
                return self._out(a, dx, dy, pw)
            self.kick = None
            self.hold = 0
            self.hold_limit = self.rng.randint(HOLD_MIN, HOLD_MAX)
            return self._out("idle", dx, dy)

        if o["game_mode"] != 0:
            off = self._toggles_off()
            if off:
                return self._out(off)
            if o["ball_owned_team"] == 0 and o["ball_owned_player"] == me_i:
                self.setpiece_wait += 1
                if self.setpiece_wait > 10:
                    self.setpiece_wait = 0
                    mate = self._nearest_mate(o, ball)
                    dx, dy = self._dir(ball, o["left_team"][mate])
                    self.kick = ("short_pass", 0.4, dx, dy, KICK_STEPS)
                    return self._out("short_pass", dx, dy, 0.4)
            return self._out("idle")
        self.setpiece_wait = 0

        want_sprint = True
        if o["ball_owned_team"] == 1:
            c = o["right_team"][o["ball_owned_player"]]
            want_sprint = np.linalg.norm(_m(c) - _m(me)) > JOCKEY_M and not self.jockey
        if want_sprint != self.sprint:
            self.sprint = want_sprint
            return self._out("sprint" if want_sprint else "release_sprint")

        if o["ball_owned_team"] == 0 and o["ball_owned_player"] == me_i:
            off = self._toggles_off()
            if off:
                return self._out(off)
            return self._attack(o, me_i, me, ball)
        self.hold = 0
        if o["ball_owned_team"] == 0:          # a team-mate has it: run forward into space
            off = self._toggles_off()
            if off:
                return self._out(off)
            dx, dy = self._dir(me, (min(0.95, me[0] + 0.2), me[1] * 0.8))
            return self._out("idle", dx, dy)
        return self._defend(o, me_i, me, ball)

    def _nearest_mate(self, o, at):
        d = [np.linalg.norm(_m(p) - _m(at)) if j not in (0, o["active"]) else 1e9 for j, p in enumerate(o["left_team"])]
        return int(np.argmin(d))

    def _open(self, o, p, r=4.0):
        return min(np.linalg.norm(_m(q) - _m(p)) for q in o["right_team"]) > r

    def _attack(self, o, me_i, me, ball):
        self.hold += 1
        bm = _m(ball)
        goal = np.array([MX, 0.0])
        D = float(np.linalg.norm(goal - bm))
        near_opp = min(np.linalg.norm(_m(q) - bm) for q in o["right_team"])
        shoot = (D < 16 and self.hold >= 1) or (16 <= D < 22 and self.rng.random() < P_MID_SHOT) or \
                (22 <= D < 30 and self.hold >= 3 and near_opp > 1.5 and self.rng.random() < P_LONG_SHOT)
        if shoot:
            ty = self.rng.uniform(-2.5, 2.5) / MY
            dx, dy = self._dir(ball, (1.0, ty))
            self.kick = ("shot", 0.8, dx, dy, KICK_STEPS)
            return self._out("shot", dx, dy, 0.8)
        attack_goal = ball[0] > FINAL_THIRD_X and near_opp > 2.0
        if self.hold >= self.hold_limit and not attack_goal:
            k = self._pick_pass(o, me_i, ball)
            if k:
                a, tgt, pw = k
                dx, dy = self._dir(ball, tgt)
                self.kick = (a, pw, dx, dy, KICK_STEPS)
                return self._out(a, dx, dy, pw)
            if self.hold > 30:
                mate = self._nearest_mate(o, ball)
                dx, dy = self._dir(ball, o["left_team"][mate])
                self.kick = ("short_pass", 0.4, dx, dy, KICK_STEPS)
                return self._out("short_pass", dx, dy, 0.4)
        # carry toward goal, edging away from the nearest opponent
        opp = min(o["right_team"], key=lambda q: np.linalg.norm(_m(q) - bm))
        away = bm - _m(opp)
        aim = (goal - bm) / max(1e-6, D) + (away / max(1e-6, np.linalg.norm(away))) * (0.5 if near_opp < 4 else 0.0)
        aim = aim / max(1e-6, np.linalg.norm(aim))
        return self._out("idle", float(aim[0]), float(-aim[1]))

    def _pick_pass(self, o, me_i, ball):
        bm = _m(ball)
        line = max(_m(q)[0] for q in o["right_team"][1:])            # their last outfield player
        wide_final_third = abs(bm[1]) > 14 and bm[0] + MX > 73.8       # (own-goal frame, as habit_check)
        cands = []
        for j, p in enumerate(o["left_team"]):
            if j in (0, me_i):
                continue
            pm = _m(p)
            dist = float(np.linalg.norm(pm - bm))
            ahead = pm[0] - bm[0]
            in_box = pm[0] + MX > 92.3 and abs(pm[1]) < 20
            if wide_final_third and in_box:
                continue                                              # he never crosses
            if pm[0] > line + 2.0 and ahead > 5 and 10 < dist < 40:
                cands.append((3, dist, "through_ball", p, min(1.0, 0.55 + dist / 100)))
            elif ahead > 5 and 15 < dist < 40 and self._open(o, p):
                cands.append((2, dist, "long_pass", p, min(1.0, 0.5 + dist / 80)))
            elif dist < 20 and self._open(o, p, 3.0):
                cands.append((1, -ahead, "short_pass", p, 0.4))
        if not cands:
            return None
        cands.sort(key=lambda c: (-c[0], -c[1]) if c[0] > 1 else (-c[0], c[1]))
        _, _, a, p, pw = cands[0]
        return a, p, pw

    def _defend(self, o, me_i, me, ball):
        mm, bm = _m(me), _m(ball)
        carrier = o["right_team"][o["ball_owned_player"]] if o["ball_owned_team"] == 1 else ball
        cm = _m(carrier)
        dist = float(np.linalg.norm(cm - mm))
        # switch to a team-mate much closer to the ball
        if self.switch_cd == 0:
            best = min((np.linalg.norm(_m(p) - bm), j) for j, p in enumerate(o["left_team"]) if j != 0)
            if best[1] != me_i and float(np.linalg.norm(mm - bm)) - best[0] > SWITCH_GAP_M:
                self.switch_cd = SWITCH_COOLDOWN
                return self._out("switch")
        if self.sliding:
            self.sliding = False
            return self._out("release_sliding")
        theirs = o["ball_owned_team"] == 1
        # rush (circle) to close him down, then let go and jockey (L2)
        if self.rush:
            self.rush += 1
            if not theirs or dist <= RUSH_STOP_M or self.rush > RUSH_MAX_STEPS:
                self.rush = 0
                self.just_rushed = theirs
                return self._out("release_pressure")
            dx, dy = self._dir(me, carrier)
            return self._out("idle", dx, dy)
        if self.jockey:
            self.jockey_left -= 1
            if not theirs or dist > JOCKEY_HOLD_M + 1.0 or self.jockey_left <= 0:
                self.jockey = False
                return self._out("release_dribble")
        if theirs and not self.jockey and self.just_rushed and dist <= JOCKEY_HOLD_M:
            self.just_rushed = False      # right after a rush: jockey for a short spell
            self.jockey = True
            self.jockey_left = JOCKEY_STEPS
            dx, dy = self._dir(me, carrier)
            return self._out("dribble", dx, dy)
        if theirs and not self.jockey and 3.0 < dist < 8.0 and self.rng.random() < P_RUSH:
            self.rush = 1
            dx, dy = self._dir(me, carrier)
            return self._out("pressure", dx, dy)
        if self.team_press:
            self.team_press -= 1
            if self.team_press == 0:
                return self._out("release_team_pressure")
        elif o["ball_owned_team"] == 1 and dist < 20 and cm[0] < 0 and self.rng.random() < P_TEAM_PRESS:
            self.team_press = TEAM_PRESS_STEPS
            dx, dy = self._dir(me, carrier)
            return self._out("team_pressure", dx, dy)
        if o["ball_owned_team"] == 1 and dist < 1.6 and self.rng.random() < P_SLIDE:
            self.sliding = True
            dx, dy = self._dir(me, carrier)
            return self._out("sliding", dx, dy)
        if self.jockey:   # jockeying: hold the stand-off, goal-side
            tgt = (carrier[0] - STAND_OFF_M / MX, carrier[1])
            dx, dy = self._dir(me, tgt)
            return self._out("idle", dx, dy)
        if o["ball_owned_team"] == 1 and dist > STAND_OFF_M + 1.0:   # get goal-side of the carrier first
            tgt = (carrier[0] - STAND_OFF_M / MX, carrier[1] * 0.9)
        else:
            tgt = carrier
        dx, dy = self._dir(me, tgt)
        return self._out("idle", dx, dy)
