"""A rule-based team that follows its instructions, for the manager (CONTEXT.md §8, plan 1 + 2).

Off the ball every outfield player runs to the spot his duty check says he should be at
(`info["duty_target"]`, the wrapper's own checks), sprinting when far, pressing the carrier
when his duty is D2. A loose ball is chased by whichever of our players gets there first.
On the ball the game's AI plays (the wrapper's `ai_on_ball`). The keeper is the game's.

    env = OutfieldEnv("11_vs_11_stochastic", seed=1, sampler=FixedPlan("high_press"),
                      config={"ball_magnet": True})
    team = ScriptedTeam()
    obs = env.reset(); info = None
    while True:
        obs, r, term, trunc, info = env.step(team.act(env, obs, info))

`ball_magnet` is needed: with the magnet off, players our code moves rarely receive passes
(ppo/README.md, the 3-attacker check).
"""

from __future__ import annotations

import numpy as np

from outfield.env import instructions as ins
from outfield.env.actions import direction_index
from grf_tools.duty_lab import duties as lab
from outfield.env.duties import CODE, to_m, to_raw, velocity

N = 11
SPRINT_FROM_M = 4.0     # sprint when the spot is further than this
SETTLE_M = 0.8          # stand still when this close
PRESS_FROM_M = 6.0      # hold the pressure button within this of the spot (D2)
RUN_MS = 7.0            # rough running speed for the loose-ball race
ENGAGE_M = 8.0          # a zonal defender closes down their carrier this close, in their half
ENGAGE_OWN_HALF_M = 12.0  # ... in our half
OWN_THIRD_M = 18.3      # our third: x below -18.3 m (team frame, our goal at -54.4)
BOX_ENGAGE_M = 20.0     # in our third the nearest of anyone within this engages
BEHIND_M = 3.0          # in our half, support spots at most this far behind the carrier
ONSIDE_M = 1.0          # a striker on hold shape waits this far onside of their last line
CF = 9                  # GRF role: centre forward
COVER_M = 6.0           # the coverer stands this far goal-side of their carrier
ZONE_SHIFT = 0.3       # no duty applies: formation spot moved this share toward the ball
_TO_M = np.array([54.4, -83.6])
# Team shape from the tactic's dials (dials=True, 2026-12-03). Without it, zones were the kick-off
# spots (strikers on the centre spot, everyone else in our half) and the dials did nothing, so the
# six tactics played almost alike (runs/style_confirm).
# role -> (metres ahead of the back line, side: +1 left / -1 right / 0 centre / None = by kick-off y,
#          y at width 0, extra y per unit width) ; attacking: (ahead, y0, y per width)
GRF_ROLES = ("GK", "CB", "LB", "RB", "DM", "CM", "LM", "RM", "AM", "CF")
SHAPE_DEF = {"CB": (0, None, 4, 3), "LB": (0, 1, 12, 6), "RB": (0, -1, 12, 6), "DM": (7, 0, 0, 0),
             "CM": (15, None, 6, 6), "LM": (18, 1, 12, 8), "RM": (18, -1, 12, 8), "AM": (22, 0, 0, 0),
             "CF": (30, 0, 0, 0)}
SHAPE_ATT = {"CB": (0, None, 6, 6), "LB": (10, 1, 14, 16), "RB": (10, -1, 14, 16), "DM": (8, 0, 0, 0),
             "CM": (18, None, 7, 8), "LM": (26, 1, 14, 18), "RM": (26, -1, 14, 18), "AM": (28, 0, 0, 0),
             "CF": (36, 0, 0, 0)}
LINE_NEAR_M, LINE_SPAN_M = 12.0, 40.0   # as the wrapper's D7: height 0 -> 12 m from our goal, 1 -> 52 m
PUSH_M = 15.0                            # the back line steps up this far while we have the ball
_OUR_GOAL_M = np.array([-54.4, 0.0])


class FixedPlan:
    """A sampler that keeps one of the six presets for the whole match."""

    def __init__(self, name: str):
        assert name in ins.PRESETS, name
        self.name, self.plan = name, None

    def reset(self, seed=None):
        self.plan = None

    def __call__(self, step, roles, formation, us_pos, them_pos, present, them_present):
        if self.plan is None:
            self.plan = ins.preset(self.name, roles, formation, us_pos, them_pos, present, them_present)
        return self.plan


def chaser(raw, slots) -> int | None:
    """Our player who reaches the loose ball first (ball path without friction, 2 s ahead)."""
    if int(raw["ball_owned_team"]) != -1 or raw["ball"][2] > 2.5:
        return None
    ball = to_m(raw["ball"])
    vel = velocity(raw["ball_direction"]) * _TO_M
    best, best_t = None, np.inf
    for i in slots:
        me = to_m(raw["left_team"][i])
        for t in np.arange(0.0, 2.01, 0.1):
            if np.linalg.norm(ball + vel * t - me) <= RUN_MS * t + 1.0:
                if t < best_t:
                    best, best_t = i, t
                break
    return best


def ball_spot(raw, me) -> np.ndarray:
    ball = to_m(raw["ball"])
    vel = velocity(raw["ball_direction"]) * _TO_M
    for t in np.arange(0.0, 2.01, 0.1):
        p = ball + vel * t
        if np.linalg.norm(p - me) <= RUN_MS * t + 1.0:
            return p
    return ball + vel * 2.0


class ForwardSupport(lab.Support):
    """The lab's support spot, but in our half never more than BEHIND_M behind the carrier:
    support from behind near our own goal lost the ball in our half (13-18 a match vs 9)."""

    def candidates(self, obs):
        c = lab.our_carrier(obs)
        for spot in super().candidates(obs):
            if c[0] >= 0 or (spot[0] - c[0]) * 54.4 >= -BEHIND_M:
                yield spot


class ScriptedTeam:
    """Fixes found by measuring against the game's AI team (2026-12-02, manager/loss_diag.py):

    engage   the nearest defender closes down their carrier: zonal (D1 / D7) players within 8 m
             in their half, 12 m in ours; in our third the nearest of anyone within 20 m, even if
             a D2 presser is already on it. Without it the game's AI stood still on the ball in
             front of a passive zone for 210 s (5 % possession).
    cover    in our half a second player takes a spot 6 m goal-side of their carrier, so the
             engager isn't beaten straight to goal (most goals came against a set defence:
             our nearest player stood 4-5 m off their carrier vs 2.6 m for the AI team).
    get_open attacking: A2 support uses the duty lab's support spot (8-15 m from the carrier,
             clear passing line); A1 hold shape picks the most open spot inside his zone. The
             wrapper's checks give A2 no spot, so players stood in formation (4-5 open team-mates
             near the carrier vs 6.2 for the AI team, a third fewer passes).
    """

    def __init__(self, slots=range(1, N), engage: bool = True, cover: bool = True,
                 get_open: bool = True, dials: bool = False):
        """dials: shape the team from the tactic's dials (line height, width, press trigger):
        every zonal player's spot comes from a role shape around the back line, which sits at
        the line height and steps up PUSH_M while we have the ball; width spreads the wide
        players; the press trigger sets how far away a zonal player closes down their carrier."""
        self.slots = list(slots)
        self.dials = dials
        self.engage, self.cover, self.get_open = engage, cover, get_open
        self.support = {i: ForwardSupport(i) for i in self.slots}
        self.shape_spot: dict[int, np.ndarray | None] = {i: None for i in self.slots}

    def reset(self):
        self.support = {i: ForwardSupport(i) for i in self.slots}
        self.shape_spot = {i: None for i in self.slots}

    @staticmethod
    def plan_dials(env) -> dict:
        plan = getattr(getattr(env, "sampler", None), "plan", None)
        return dict(plan.dials) if plan is not None else {}

    def block_spot(self, env, raw, i, attacking: bool) -> np.ndarray | None:
        role = GRF_ROLES[int(raw["left_team_roles"][i])]
        table = SHAPE_ATT if attacking else SHAPE_DEF
        if role not in table:
            return None
        d = self.plan_dials(env)
        h, w = d.get("line_height", 0.5), d.get("width", 0.5)
        line = -54.4 + LINE_NEAR_M + LINE_SPAN_M * float(np.clip(h, 0, 1)) + (PUSH_M if attacking else 0.0)
        ahead, side, y0, yw = table[role]
        if side is None:
            side = 1.0 if env.formation[i][1] >= 0 else -1.0
        home = np.array([line + ahead, side * (y0 + yw * w)])
        home[0] = np.clip(home[0], -50.0, 48.0)
        ball = to_m(raw["ball"])
        shift = (ball - home) * ZONE_SHIFT
        size = float(np.linalg.norm(shift))
        return home + (shift if size <= 10.0 else shift * 10.0 / size)

    def defenders(self, raw, active, press_trigger: float | None = None) -> tuple[int | None, int | None]:
        """(engager, coverer) while they have the ball."""
        if int(raw["ball_owned_team"]) != 1:
            return None, None
        ball = to_m(raw["ball"])
        d = {i: float(np.linalg.norm(to_m(raw["left_team"][i]) - ball)) for i in self.slots}
        pressing = any(active[i] == CODE["D2"] for i in self.slots)
        if ball[0] < -OWN_THIRD_M:
            pool, reach = list(self.slots), BOX_ENGAGE_M
        elif pressing:
            pool, reach = [], 0.0
        else:
            pool = [i for i in self.slots if active[i] in (CODE["D1"], CODE["D7"])]
            reach = ENGAGE_OWN_HALF_M if ball[0] < 0 else ENGAGE_M
            if press_trigger is not None:  # dials: 0.2 -> barely in their half, 0.9 -> 14 m
                reach = (8.0 + 6.0 * press_trigger) if ball[0] < 0 else 16.0 * press_trigger
        engager = None
        if pool:
            i = min(pool, key=d.get)
            engager = i if d[i] <= reach else None
        coverer = None
        if self.cover and ball[0] < 0:
            rest = [i for i in self.slots if i != engager and active[i] != CODE["D2"]]
            if rest:
                coverer = min(rest, key=lambda i: d[i])
        return engager, coverer

    def open_shape_spot(self, view, i, centre_m, radius_m) -> np.ndarray:
        """Most open spot within his zone: clear passing line from our carrier, a little forward."""
        c = lab.our_carrier(view)
        if c is None:
            return centre_m
        me = to_m(view["left_team"][i])
        best, best_s = None, -np.inf
        for r in (0.0, 0.5 * radius_m, 0.85 * radius_m):
            for k in range(8 if r else 1):
                a = k * np.pi / 4
                spot = centre_m + r * np.array([np.cos(a), np.sin(a)])
                if abs(spot[1]) > 32 or abs(spot[0]) > 52:
                    continue
                if to_m(c)[0] < 0 and spot[0] < centre_m[0] - 1.0:
                    continue  # building from the back: don't drop deeper than the zone
                s = (min(lab.lane_clearance(view, c, to_raw(spot)), 6.0)
                     + 0.05 * (spot[0] - to_m(c)[0]) - 0.1 * np.linalg.norm(spot - me))
                if s > best_s:
                    best, best_s = spot, s
        old = self.shape_spot[i]
        if old is None or np.linalg.norm(old - centre_m) > radius_m:
            self.shape_spot[i] = best
        else:
            s_old = (min(lab.lane_clearance(view, c, to_raw(old)), 6.0)
                     + 0.05 * (old[0] - to_m(c)[0]) - 0.1 * np.linalg.norm(old - me))
            if best_s > s_old + 1.0:
                self.shape_spot[i] = best
        return self.shape_spot[i]

    def act(self, env, obs, info) -> dict[str, np.ndarray]:
        raw = env.raw_list[0]
        if env.steps == 0:
            self.reset()
        view = dict(raw, ball_owned_team=env.possession.owner[0], ball_owned_player=env.possession.owner[1])
        masks = obs["masks"]
        a = {h: np.zeros(N, int) for h in masks}
        a["power"] = np.zeros(N)
        target = info["duty_target"] if info is not None else np.full((N, 2), np.nan)
        active = info["duty_active"] if info is not None else np.full(N, -1)
        ball = to_m(raw["ball"])
        first = chaser(raw, self.slots)
        pt = self.plan_dials(env).get("press_trigger") if self.dials else None
        engager, coverer = self.defenders(raw, active, pt) if self.engage else (None, None)
        attacking = env.possession.owner[0] == 0
        decoded = None
        for i in self.slots:
            if not obs["present"][i]:
                continue
            me = to_m(raw["left_team"][i])
            press = False
            if self.dials and active[i] in (CODE["D1"], CODE["A1"], -1):  # zonal or no duty
                b = self.block_spot(env, raw, i, attacking)
                if b is not None:
                    target = target.copy()
                    target[i] = b
                    if active[i] == -1:
                        active = active.copy()
                        active[i] = CODE["A1"] if attacking else CODE["D1"]
            if i == first:
                spot = ball_spot(raw, me)
            elif i == engager:
                spot, press = ball, True
            elif i == coverer:
                spot = ball + COVER_M * (_OUR_GOAL_M - ball) / max(np.linalg.norm(_OUR_GOAL_M - ball), 1e-6)
            elif self.get_open and active[i] == CODE["A2"] and lab.our_carrier(view) is not None:
                spot = to_m(self.support[i].target(view))
            elif (self.get_open and active[i] == CODE["A1"] and int(raw["left_team_roles"][i]) == CF
                  and lab.our_carrier(view) is not None and to_m(lab.our_carrier(view))[0] > 0):
                line = lab.offside_line(view) * 54.4
                # dials: his width from the role shape, not his kick-off spot (the team that
                # doesn't kick off starts its striker on the wing: left/right mirror failed,
                # +0.49 +- 0.11, runs/style_matrix_dials, 2026-12-03)
                b = self.block_spot(env, raw, i, True) if self.dials else None
                spot = np.array([line - ONSIDE_M, env.formation[i][1] if b is None else b[1]])
            elif self.get_open and active[i] == CODE["A1"] and not np.isnan(target[i]).any():
                if decoded is None:
                    decoded = [ins.decode(obs["actor"][j, -ins.SIZE:]) for j in range(N)]
                spot = self.open_shape_spot(view, i, np.asarray(target[i]), decoded[i].radius_m or 8.0)
            elif not np.isnan(target[i]).any():
                spot = np.asarray(target[i])
            else:
                home = env.formation[i]
                spot = home + (ball - home) * ZONE_SHIFT
            d = float(np.linalg.norm(spot - me))
            if d > SETTLE_M:
                k = direction_index(*(spot - me))
                a["move"][i] = k if masks["move"][i][k] else 0
            if d > SPRINT_FROM_M and masks["speed"][i][1]:
                a["speed"][i] = 1
            if (press or active[i] == CODE["D2"] and d < PRESS_FROM_M) and masks["defend"][i][1]:
                a["defend"][i] = 1
        return a
