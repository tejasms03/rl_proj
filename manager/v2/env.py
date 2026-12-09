"""ManagerEnv: the v1 manager picks our team's style when something happens (brief §2.1, 2e03bd5).

Decision points: a goal (either side), a shot against, the ball changing team in open play in our
third or theirs (x < 35 m or > 70 m in our frame), each only if at least `min_gap` steps passed since
the last decision; otherwise after `max_gap` steps ("timeout"); the match end closes the last window
("end"). info["dt"] = steps in the window (discount gamma ** dt per step); info["trigger"] = event.

    env = ManagerEnv(seed=15001, theirs="dribbler", gap="equal")
    obs = env.reset()
    obs, reward, done, info = env.step(1)          # CHOICES[1] = "gegen"

Our side (left): game AI on slots 1-10 (and the built-in keeper), style from
`manager.style_registry.apply_style` (always clears first). Their side: game AI with one on-ball
habit on slots 1-10. Strength gap = (ours, theirs) difficulty, both set in config and asserted after
reset. Reward 0 until full time, then match points (3 / 1 / 0) from the goal difference.

Observation (OBS_NAMES): only what a coach could see. The habit name, the gap, the seed and the
difficulty values never reach `_obs` (they are used in `reset` only).
"""
from __future__ import annotations

import numpy as np

from manager.style_registry import STYLES, apply_style

CHOICES = ("default", "gegen2", "lowblock_cp")  # v2: gegen + second balls (agreed 2026-12-09); lowblock_cp -> lb_trap if screen C passes
HABITS = ("short_passer", "long_baller", "dribbler", "quick_counter", "through_ball", "crosser")  # v2: + crosser (v4 engine)
GAPS = {"weaker": (0.5, 0.95), "equal": (0.95, 0.95), "stronger": (0.95, 0.5), "random": None}
# v2 "random" (training only, proposal): per match from the seed, ours and theirs each U[0.4, 1.0] (covers all 3 eval gaps);
# half of those matches one of their outfield players gets every base stat set to one value U[0.3, 1.0]
# (stands in for the human-controlled player). Nothing drawn reaches the observation.


def draw_random(seed):
    r = np.random.default_rng([seed, 2])
    ours, theirs = float(r.uniform(0.4, 1.0)), float(r.uniform(0.4, 1.0))
    star = (int(r.integers(1, 11)), float(r.uniform(0.3, 1.0))) if r.random() < 0.5 else None
    return ours, theirs, star
MATCH_STEPS = 3000
WINDOW = 1000           # opponent signals over the last 1000 steps
OBS_NAMES = (["goal_diff", "time_frac"] + [f"style_{c}" for c in CHOICES]
             + ["their_carry_per_spell", "their_passes_per_spell", "their_quick_fwd_share",
                "their_through_passes", "possession_ours", "possession_theirs",
                "shots_ours", "shots_theirs",
                "their_pass_len_m", "their_crosses"])  # v2 (2026-12-09): long ball / short passer / crosser were invisible
OBS_SIZE = len(OBS_NAMES)
TRIGGERS = ("goal_for", "goal_against", "shot_against", "won_their3", "won_our3", "lost_their3",
            "lost_our3", "timeout", "end")
KEYS = ("ball", "owned_team", "owned_player", "mem_team", "left", "right", "game_mode", "score")

assert all(c in STYLES for c in CHOICES)


def points(goal_diff: int) -> float:
    return 3.0 if goal_diff > 0 else 1.0 if goal_diff == 0 else 0.0


class ManagerEnv:
    def __init__(self, seed: int, theirs: str, gap: str, min_gap: int = 50, max_gap: int = 300):
        assert theirs in HABITS, theirs
        assert gap in GAPS, gap
        self.seed, self.theirs, self.gap = seed, theirs, gap
        self.min_gap, self.max_gap = min_gap, max_gap
        self.env = None

    # --- setup (the only place that uses seed / habit / gap) ------------------------------------
    def reset(self) -> np.ndarray:
        from outfield.env import OutfieldEnv
        star = None
        if self.gap == "random":
            ours, theirs, star = draw_random(self.seed)
        else:
            ours, theirs = GAPS[self.gap]
        cfg = {"left_team_difficulty": ours, "right_team_difficulty": theirs}
        self.env = OutfieldEnv("11_vs_11_stochastic", seed=self.seed, sampler=None,
                               ai_slots=range(1, 11), config=cfg)
        self.obs_raw = self.env.reset(seed=self.seed)
        self.core = self.env._env.unwrapped
        c = self.core._config
        assert (abs(c["left_team_difficulty"] - ours) < 1e-9
                and abs(c["right_team_difficulty"] - theirs) < 1e-9), "difficulty not applied"
        for p in range(1, 11):
            self.core.set_on_ball_style("right", p, self.theirs)
        if star is not None:
            from gfootball.env import scenario_builder
            self.core.set_player_stats("right", star[0], {n: star[1] for n in scenario_builder.PLAYER_STATS})
        apply_style(self.core, "default")
        self._applied = "default"
        self.style = 0
        self.steps = 0
        self.rec = {k: [] for k in KEYS}
        self.shots = [0, 0]
        self._owner, self._shot_open = None, False
        self._last_ball = [None, None]
        self.shot_list = []          # (step, owner, raw x, raw y) as engine_styles.play
        self.styles = []
        self._last_team = -1          # last team that held the ball (loose ball skipped)
        self.triggers = {}
        return self._obs()

    # --- play -----------------------------------------------------------------------------------
    def step(self, choice: int, style_name: str | None = None):
        """style_name (2026-12-09, hand-rule screens only): play a registry style outside CHOICES; the
        observation still shows `choice`."""
        from grf_tools.matchstats import _is_shot
        choice = int(choice)
        want = style_name or CHOICES[choice]
        if want != getattr(self, "_applied", CHOICES[self.style]):
            apply_style(self.core, want)
            self._applied = want
            self.style = choice
        self.styles.append(choice)
        from manager.probe_report import frame
        done, dt, trigger = False, 0, None
        while True:
            score0 = self.score
            shots0 = self.shots[1]
            a = {h: np.zeros(11, int) for h in self.obs_raw["masks"]}
            a["power"] = np.zeros(11)
            self.obs_raw, _, term, trunc, _ = self.env.step(a)
            raw = self.env.raw_list[0]
            t = int(raw["ball_owned_team"])
            if t == -1:
                if (self._owner is not None and not self._shot_open and _is_shot(raw, self._owner)
                        and self._last_ball[self._owner] is not None):
                    self.shots[self._owner] += 1
                    self.shot_list.append((self.steps, self._owner, *self._last_ball[self._owner]))
                    self._shot_open = True
            else:
                self._shot_open, self._owner = False, t
                self._last_ball[t] = (float(raw["ball"][0]), float(raw["ball"][1]))
            self.rec["ball"].append(np.asarray(raw["ball"], np.float32))
            self.rec["owned_team"].append(t)
            self.rec["owned_player"].append(int(raw["ball_owned_player"]))
            pt = self.env.possession.team
            self.rec["mem_team"].append(int(pt) if pt is not None else -1)
            self.rec["left"].append(np.asarray(raw["left_team"], np.float32)[:, :2])
            self.rec["right"].append(np.asarray(raw["right_team"], np.float32)[:, :2])
            mode = int(raw["game_mode"])
            self.rec["game_mode"].append(mode)
            self.rec["score"].append([int(x) for x in raw["score"]])
            self.steps += 1
            dt += 1
            # --- events ---
            # possession change in open play (as habit_check: a restart resets the last holder)
            turnover = None
            if mode != 0:
                self._last_team = -1
            elif t in (0, 1):
                if self._last_team in (0, 1) and t != self._last_team:
                    x = float(frame(np.asarray(raw["ball"][:2], np.float64), 0)[0])
                    zone = "our3" if x < 35.0 else "their3" if x > 70.0 else None
                    if zone:
                        turnover = ("won_" if t == 0 else "lost_") + zone
                self._last_team = t
            sc = self.score
            event = ("goal_for" if sc[0] > score0[0] else "goal_against" if sc[1] > score0[1]
                     else "shot_against" if self.shots[1] > shots0 else turnover)
            if term or trunc:
                done, trigger = True, "end"
                break
            if event and dt >= self.min_gap:
                trigger = event
                break
            if dt >= self.max_gap:
                trigger = "timeout"
                break
        self.triggers[trigger] = self.triggers.get(trigger, 0) + 1
        reward = 0.0
        if done:
            self.env.close()
            reward = points(self.score[0] - self.score[1])
        info = {"style": CHOICES[self.style], "steps": self.steps, "score": self.score, "dt": dt,
                "trigger": trigger}
        return self._obs(), reward, done, info

    @property
    def score(self) -> tuple:
        s = self.rec["score"][-1] if self.rec["score"] else [0, 0]
        return int(s[0]), int(s[1])

    def xg(self) -> tuple:
        """(xG for, xG against) from the shots so far, as manager.high_line_check.measure."""
        from manager.oracle_env import XG_TABLE
        from value.xg import MX, MY, Table
        t = Table.load(XG_TABLE)
        out = [0.0, 0.0]
        for _, owner, x, y in self.shot_list:
            sign = 1.0 if owner == 0 else -1.0
            out[int(owner)] += float(t(sign * x * MX, sign * y * MY))
        return out[0], out[1]

    def trace(self) -> dict:
        return {k: np.asarray(v) for k, v in self.rec.items()}

    # --- what the manager sees ------------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        from manager.habit_check import habit_measures
        ours, theirs = self.score
        o = np.zeros(OBS_SIZE, np.float32)
        o[0] = np.clip(ours - theirs, -3, 3) / 3.0
        o[1] = min(self.steps, MATCH_STEPS) / MATCH_STEPS
        o[2 + self.style] = 1.0
        n = len(self.rec["ball"])
        if n >= 50:
            d = {k: np.asarray(v[-WINDOW:]) for k, v in self.rec.items()}
            m = habit_measures(d, side=1)
            q = m["quick_fwd_share"]
            o[5] = m["carry_per_spell_m"] / 30.0
            o[6] = m["passes_per_spell"] / 5.0
            o[7] = 0.0 if np.isnan(q) else q
            o[8] = m["through_passes"] / 5.0
            mem = np.asarray(self.rec["mem_team"])
            held = max(1, int((mem >= 0).sum()))
            o[9] = (mem == 0).sum() / held
            o[10] = (mem == 1).sum() / held
            o[13] = their_pass_len(d) / 30.0
            o[14] = their_cross_attempts(d) / 3.0
        o[11] = self.shots[0] / 10.0
        o[12] = self.shots[1] / 10.0
        return o


def their_pass_len(d, side=1):
    """Mean length (m) of the passes `side` completed in the window: same team, different player, ball in
    flight between (owned_team -1 frames allowed). Open play only."""
    from manager.probe_report import frame
    ball = frame(d["ball"][:, :2], side)
    ot, op, gm = d["owned_team"], d["owned_player"], d["game_mode"]
    lens, last = [], None
    for t in range(len(ot)):
        if gm[t] != 0:
            last = None
            continue
        if ot[t] == side:
            if last is not None and op[t] != last[0] and t - last[1] > 1:
                lens.append(float(np.linalg.norm(ball[t] - ball[last[1]])))
            last = (op[t], t)
        elif ot[t] >= 0:
            last = None
    return float(np.mean(lens)) if lens else 0.0



def their_cross_attempts(d, side=1):
    """Crosses attempted in the window, as manager.cross_measure.crosses_attempted (completed or not):
    `side` releases the ball wide (|y| > 14 m) in the final third and the next touch is in the box."""
    from manager.probe_report import frame
    ball = frame(d["ball"][:, :2], side)
    ot, gm = d["owned_team"], d["game_mode"]
    n, t, T = 0, 0, len(ot)
    while t < T - 1:
        if ot[t] == side and gm[t] == 0 and abs(ball[t, 1]) > 14 and ball[t, 0] > 73.8 and ot[t + 1] != side:
            hit = next((u for u in range(t + 1, min(T, t + 41)) if ot[u] >= 0), None)
            if hit is not None and ball[hit, 0] > 92.3 and abs(ball[hit, 1]) < 20:
                n += 1
            t = (hit or t) + 1
            continue
        t += 1
    return n
