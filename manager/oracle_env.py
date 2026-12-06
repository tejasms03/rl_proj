"""Oracle test: is the scout the bottleneck? (2026-12-03)

    env = OracleManagerEnv(seed=1, oracle=True)    # told the opponent's current style
    env = OracleManagerEnv(seed=1, oracle=False)   # blind: the same inputs, style blanked

Like `ManagerEnv` (same decisions, same 20 match statistics), but:
  - the opponent is our rule-based team too (TwoTeamEnv, both sides `ScriptedTeam(dials=True)`,
    game's AI difficulty 0.6 on both sides), playing one of the six presets;
  - the opponent's style is drawn per match and changes N_SWITCH_MAX times at most, at random
    steps between SWITCH_FROM and SWITCH_TO (0, 1 or 2 changes, equally likely);
  - the observation adds the opponent's current style, one-hot (6 numbers), all zeros when blind;
  - reward per decision = xG for - xG against in the window (value/xg_table.json)
                          + LAMBDA * (goals for - against) - switch_cost if changed
                          + result (+1 / 0 / -1) at full time.

The opponent's schedule comes from its own generator seeded by the match seed, so in evaluation
every policy meets the same opponent schedule on the same seed. Training resets with seed=None
(next game), and the schedule generator then follows the env's own sequence.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from grf_tools.matchstats import _is_shot
from manager.env import MIN_GAP, N_TACTICS, OBS_SIZE as BASE_OBS_SIZE, SWITCH_COST, WINDOW, \
    SwitchPlan, ManagerEnv, _Window
from manager.scripted_team import ScriptedTeam
from outfield.env import instructions as ins
from outfield.env.two_team import TwoTeamEnv
from value.xg import MX, MY, Table

LAMBDA = 1.0          # weight on real goals next to xG (proposed, DECISIONS Open)
N_SWITCH_MAX = 2
SWITCH_FROM, SWITCH_TO = 300, 2700   # env steps (30 s .. 270 s)
OBS_SIZE = BASE_OBS_SIZE + N_TACTICS
OBS_NAMES_EXTRA = [f"their_{t}" for t in ins.PRESETS]
XG_TABLE = Path(__file__).resolve().parent.parent / "value" / "xg_table.json"


def schedule(seed: int) -> list[tuple[int, int]]:
    """[(from_step, style index), ...] for one match; the first entry starts at step 0."""
    rng = np.random.default_rng([seed, 7919])
    n = int(rng.integers(0, N_SWITCH_MAX + 1))
    steps = sorted(int(s) for s in rng.integers(SWITCH_FROM, SWITCH_TO, n))
    out = [(0, int(rng.integers(N_TACTICS)))]
    for s in steps:
        out.append((s, int((out[-1][1] + rng.integers(1, N_TACTICS)) % N_TACTICS)))  # a real change
    return out


class OracleManagerEnv(ManagerEnv):
    def __init__(self, scenario: str = "11_vs_11_stochastic", seed: int = 0, *, oracle: bool = True,
                 lam: float = LAMBDA, switch_cost: float = SWITCH_COST):
        self.seed, self.oracle, self.lam, self.switch_cost = seed, oracle, lam, switch_cost
        self.shot_w = 0.0
        self.plan, self.their_plan = SwitchPlan(), SwitchPlan()
        self.env = TwoTeamEnv(scenario, seed=seed, config={"ball_magnet": True},
                              left=dict(sampler=self.plan), right=dict(sampler=self.their_plan))
        self.teams = (ScriptedTeam(dials=True), ScriptedTeam(dials=True))
        self.xg = Table.load(XG_TABLE)
        self.chosen = np.zeros(N_TACTICS)
        self._seeds = np.random.default_rng([seed, 104729])

    def reset(self, seed: int | None = None) -> dict:
        match_seed = seed if seed is not None else int(self._seeds.integers(1, 2**31 - 1))
        self.sched = schedule(match_seed)
        self.their = self.sched[0][1]
        self.their_plan.name, self.their_plan.plan = ins.PRESETS[self.their], None
        self.plan.name, self.plan.plan = ins.PRESETS[0], None
        self.obs2 = self.env.reset(seed=seed)
        self.info2 = (None, None)
        self.tactic = -1
        self.match_shots = [0, 0]
        self.owner = self.last_team = None
        self.shot_open = False
        self.last_ball = [None, None]  # where each side last had the ball (left frame, raw)
        self.mode = 0
        self.raw = self.env.sides[0].raw_list[0]
        self._score = tuple(int(x) for x in self.raw["score"])
        self.win = _Window()
        self.win.xg = [0.0, 0.0]
        self.match_xg = [0.0, 0.0]
        return self._obs()

    def step(self, actions: dict) -> tuple:
        new = int(np.asarray(actions["tactic"]).ravel()[0])
        changed = self.tactic >= 0 and new != self.tactic
        self.tactic = new
        self.plan.set(ins.PRESETS[new])
        self.chosen[new] += 1
        self.win = _Window()
        self.win.xg = [0.0, 0.0]
        while True:
            steps = self.env.sides[0].steps
            due = [k for s, k in self.sched if s == steps and s > 0]
            if due:
                self.their = due[0]
                self.their_plan.set(ins.PRESETS[self.their])
            a = [self.teams[k].act(self.env.sides[k], self.obs2[k], self.info2[k]) for k in (0, 1)]
            self.obs2, _, term, trunc, self.info2 = self.env.step(*a)
            self._track(self.env.sides[0].raw_list[0])
            done = term or trunc
            mode = int(self.raw["game_mode"])
            restart = self.mode == 0 and mode != 0
            self.mode = mode
            if done or self.win.steps >= WINDOW or (restart and self.win.steps >= MIN_GAP):
                break
        w = self.win
        r = (w.xg[0] - w.xg[1]) + self.lam * (w.goals[0] - w.goals[1])
        r -= self.switch_cost if changed else 0.0
        if done:
            s = self.raw["score"]
            r += float(np.sign(s[0] - s[1]))
        info = {"dt": np.array([w.steps], np.float32), "plan": self.info2[0]["plan"],
                "score": tuple(int(x) for x in self.raw["score"]),
                "xg": tuple(round(x, 3) for x in self.match_xg),
                "metrics": {f"tactic_share/{t}": float(c / max(1, self.chosen.sum()))
                            for t, c in zip(ins.PRESETS, self.chosen)}}
        return (self._obs(), {"score": np.array([r], np.float32)},
                bool(term), bool(trunc and not term), info)

    def _track(self, raw):
        team = int(raw["ball_owned_team"])
        if team == -1 and self.owner is not None and not self.shot_open and _is_shot(raw, self.owner):
            b = self.last_ball[self.owner]
            if b is not None:  # value.xg.shots_of: the ball where the shooter's side last had it
                sign = 1.0 if self.owner == 0 else -1.0
                p = self.xg(sign * b[0] * MX, sign * b[1] * MY)
                self.win.xg[self.owner] += p
                self.match_xg[self.owner] += p
        if team != -1:
            self.last_ball[team] = (float(raw["ball"][0]), float(raw["ball"][1]))
        super()._track(raw)

    def _obs(self) -> dict:
        o = super()._obs()
        their = np.eye(N_TACTICS, dtype=np.float32)[self.their] if self.oracle \
            else np.zeros(N_TACTICS, np.float32)
        o["actor"] = np.concatenate([o["actor"], their[None]], axis=1)
        assert o["actor"].shape == (1, OBS_SIZE)
        return o

    def close(self):
        self.env.close()


def bench(seed: int = 1):
    env = OracleManagerEnv(seed=seed)
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    t0, n, ret, styles = time.time(), 0, 0.0, set()
    while True:
        _, r, term, trunc, info = env.step({"tactic": np.array([rng.integers(N_TACTICS)])})
        n += 1
        ret += float(r["score"][0])
        styles.add(env.their)
        if term or trunc:
            break
    print(f"{time.time() - t0:.1f} s, {n} decisions, return {ret:+.2f}, score {info['score']}, "
          f"xG {info['xg']}, schedule {env.sched}, styles seen {sorted(styles)}")
    env.close()


if __name__ == "__main__":
    bench()
