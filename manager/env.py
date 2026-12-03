"""ManagerEnv: the manager's game (plan steps 7-12, written 2026-12-02).

    env = ManagerEnv("11_vs_11_stochastic", seed=1)
    obs = env.reset()
    obs, rewards, terminated, truncated, info = env.step({"tactic": np.array([2])})

One decision = pick one of the six preset tactics (`instructions.PRESETS`). The rule-based team
(`manager/scripted_team.py`, game's AI on the ball, ball_magnet on) then plays under that tactic
until the next decision: every WINDOW env steps (10 s), or earlier when a restart begins (game
mode leaves 0) at least MIN_GAP steps after the last decision. One manager per match, so the
interface is the PPO core's single-slot case (`ppo.envs.ToyUneven`):

  obs["actor"]   float32[1, OBS_SIZE]   (layout: OBS_NAMES)
  obs["present"] [True]
  obs["masks"]   {"tactic": bool[1, 6]}  (all allowed)
  rewards        {"score": float32[1]}  goals for - against in the window
                                        + SHOT_W * (shots for - against) - SWITCH_COST if changed
                                        + result (+1 / 0 / -1) at full time
  info["dt"]     float32[1]             env steps since the last decision (gamma ** dt in GAE)
  info["metrics"]                       share of each tactic chosen, for the training log

The tactic reaches the players through a sampler on OutfieldEnv (`SwitchPlan`): the same encoded
instruction block as passing `instructions=`, with the preset's targets recomputed from the
players' positions at each switch, as FixedPlan does at kick-off.

SHOT_W and SWITCH_COST are starting values, not measured. The opponent is fixed per env (one
engine per process); vary it across the vector of envs.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from grf_tools.matchstats import _is_shot
from manager.scripted_team import ScriptedTeam
from outfield.env import instructions as ins
from outfield.env.env import OutfieldEnv

WINDOW = 100        # env steps per decision (10 s of game time)
MIN_GAP = 20        # a restart triggers a decision only this many steps after the last one
SHOT_W = 0.1        # reward per shot difference (starting value)
SWITCH_COST = 0.05  # reward cost of changing tactic (starting value)
N_TACTICS = len(ins.PRESETS)
BACK = (1, 2, 3)    # GRF roles CB, LB, RB
_X_M = 54.4         # raw x (-1..1) to metres from the centre line

OBS_NAMES = (
    ["score_diff", "time_left"]
    + [f"tactic_{t}" for t in ins.PRESETS]
    + ["w_possession", "w_shots_for", "w_shots_against", "w_goals_for", "w_goals_against",
       "w_regains", "w_regain_x", "w_ball_x", "w_losses_own_half", "w_their_line_x",
       "m_shots_for", "m_shots_against"]
)
OBS_SIZE = len(OBS_NAMES)


class SwitchPlan:
    """OutfieldEnv sampler whose preset the manager sets; recomputed once after each switch."""

    def __init__(self):
        self.name, self.plan = ins.PRESETS[0], None

    def set(self, name: str):
        if name != self.name:
            self.name, self.plan = name, None

    def reset(self, seed=None):
        self.plan = None

    def __call__(self, step, roles, formation, us_pos, them_pos, present, them_present):
        if self.plan is None:
            self.plan = ins.preset(self.name, roles, formation, us_pos, them_pos, present, them_present)
        return self.plan


class _Window:
    """What happened since the last decision (all from the raw observation)."""

    def __init__(self):
        self.steps = self.owned_us = self.owned = 0
        self.shots, self.goals = [0, 0], [0, 0]
        self.regains, self.regain_x, self.ball_x, self.losses_own_half = 0, [], [], 0
        self.their_line = []


class ManagerEnv:
    def __init__(self, scenario: str = "11_vs_11_stochastic", seed: int = 0, *,
                 shot_w: float = SHOT_W, switch_cost: float = SWITCH_COST):
        self.seed, self.shot_w, self.switch_cost = seed, shot_w, switch_cost
        self.plan = SwitchPlan()
        self.env = OutfieldEnv(scenario, seed=seed, sampler=self.plan, config={"ball_magnet": True})
        self.team = ScriptedTeam()
        self.chosen = np.zeros(N_TACTICS)

    # --- gym-style interface ---------------------------------------------------------------

    def reset(self, seed: int | None = None) -> dict:
        self.obs = self.env.reset(seed=seed)
        self.info = None
        self.tactic = -1  # none chosen yet: the first choice is not a switch
        self.plan.name, self.plan.plan = ins.PRESETS[0], None
        self.match_shots = [0, 0]
        self.owner = self.last_team = None
        self.shot_open = False
        self.mode = 0
        self.raw = self.env.raw_list[0]
        self._score = tuple(int(x) for x in self.raw["score"])
        self.win = _Window()
        return self._obs()

    def step(self, actions: dict) -> tuple:
        new = int(np.asarray(actions["tactic"]).ravel()[0])
        changed = self.tactic >= 0 and new != self.tactic
        self.tactic = new
        self.plan.set(ins.PRESETS[new])
        self.chosen[new] += 1
        self.win = _Window()
        done = False
        while True:
            a = self.team.act(self.env, self.obs, self.info)
            self.obs, _, term, trunc, self.info = self.env.step(a)
            self._track(self.env.raw_list[0])
            done = term or trunc
            mode = int(self.raw["game_mode"])
            restart = self.mode == 0 and mode != 0
            self.mode = mode
            if done or self.win.steps >= WINDOW or (restart and self.win.steps >= MIN_GAP):
                break
        w = self.win
        r = (w.goals[0] - w.goals[1]) + self.shot_w * (w.shots[0] - w.shots[1])
        r -= self.switch_cost if changed else 0.0
        if done:
            s = self.raw["score"]
            r += float(np.sign(s[0] - s[1]))
        info = {"dt": np.array([w.steps], np.float32), "plan": self.info["plan"],
                "score": tuple(int(x) for x in self.raw["score"]),
                "metrics": {f"tactic_share/{t}": float(c / max(1, self.chosen.sum()))
                            for t, c in zip(ins.PRESETS, self.chosen)}}
        return (self._obs(), {"score": np.array([r], np.float32)},
                bool(term), bool(trunc and not term), info)

    def close(self):
        self.env.close()

    # --- bookkeeping -----------------------------------------------------------------------

    def _track(self, raw):
        self.raw, w = raw, self.win
        w.steps += 1
        bx = float(raw["ball"][0])
        w.ball_x.append(bx)
        team = int(raw["ball_owned_team"])
        if team == -1:
            if self.owner is not None and not self.shot_open and _is_shot(raw, self.owner):
                w.shots[self.owner] += 1
                self.match_shots[self.owner] += 1
                self.shot_open = True
        else:
            self.shot_open = False
            self.owner = team
            w.owned += 1
            w.owned_us += team == 0
            if self.last_team == 1 and team == 0:
                w.regains += 1
                w.regain_x.append(bx)
            if self.last_team == 0 and team == 1 and bx < 0:
                w.losses_own_half += 1
            self.last_team = team
        roles = np.asarray(raw["right_team_roles"])
        back = [i for i in range(len(roles)) if roles[i] in BACK]
        if back:  # their back line, in our x (they defend the right goal)
            w.their_line.append(float(np.asarray(raw["right_team"])[back, 0].mean()))
        s = tuple(int(x) for x in raw["score"])
        w.goals[0] += s[0] - self._score[0]
        w.goals[1] += s[1] - self._score[1]
        self._score = s

    def _obs(self) -> dict:
        raw, w = self.raw, self.win
        s = raw["score"]
        total = 3000.0
        one_hot = np.eye(N_TACTICS)[self.tactic] if self.tactic >= 0 else np.zeros(N_TACTICS)
        mean = lambda xs, d=0.0: float(np.mean(xs)) if xs else d
        x = np.concatenate([
            [np.clip((s[0] - s[1]) / 3.0, -1, 1), raw["steps_left"] / total], one_hot,
            [w.owned_us / w.owned if w.owned else 0.5,
             w.shots[0] / 3.0, w.shots[1] / 3.0, w.goals[0], w.goals[1],
             w.regains / 10.0, mean(w.regain_x), mean(w.ball_x),
             w.losses_own_half / 5.0, mean(w.their_line, 0.5),
             self.match_shots[0] / 10.0, self.match_shots[1] / 10.0],
        ]).astype(np.float32)
        assert x.shape == (OBS_SIZE,)
        return {"actor": x[None], "present": np.ones(1, bool),
                "masks": {"tactic": np.ones((1, N_TACTICS), bool)}}


def bench(seed: int = 1, scenario: str = "11_vs_11_stochastic"):
    """One match with a random tactic at each decision: seconds per match, decisions per match."""
    env = ManagerEnv(scenario, seed=seed)
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    t0, n, dts, ret = time.time(), 0, [], 0.0
    while True:
        _, r, term, trunc, info = env.step({"tactic": np.array([rng.integers(N_TACTICS)])})
        n += 1
        dts.append(float(info["dt"][0]))
        ret += float(r["score"][0])
        if term or trunc:
            break
    print(f"{time.time() - t0:.1f} s per match, {n} decisions, dt mean {np.mean(dts):.0f} "
          f"(min {min(dts):.0f}, max {max(dts):.0f}), env steps {sum(dts):.0f}, "
          f"return {ret:+.2f}, score {info['score']}")
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bench", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--scenario", default="11_vs_11_stochastic")
    args = p.parse_args()
    if args.bench:
        bench(args.seed, args.scenario)
