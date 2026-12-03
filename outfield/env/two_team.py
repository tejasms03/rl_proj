"""TwoTeamEnv: both teams played by our code, in one engine (2026-12-02).

    env = TwoTeamEnv("11_vs_11_stochastic", seed=1,
                     left=dict(sampler=FixedPlan("wing_play")),
                     right=dict(sampler=FixedPlan("low_block")))
    (obs_l, obs_r) = env.reset()
    (obs_l, obs_r), (rew_l, rew_r), terminated, truncated, (info_l, info_r) = env.step(a_l, a_r)

Each side is an `OutfieldEnv` view of the same match, with its own possession memory, duty checks,
instruction sampler and action adapter. GRF mirrors the right team's observations (and flips its
actions back), so the right side's code sees itself as the left team attacking to the right,
exactly like `OutfieldEnv`: any team code written for the left (e.g. `manager.ScriptedTeam`) plays
on the right unchanged. `env.sides[k]` stands in for `env` where team code reads env state.

The engine's own AI still plays whatever a side hands to it (its keeper, and the carrier when
ai_on_ball), at the scenario's difficulty for that team.

OutfieldEnv itself is not changed; reset/step below follow its code line by line, split so that
both sides' commands go into one engine step.
"""

from __future__ import annotations

import numpy as np

import gfootball.env as football_env

from outfield.env import instructions as ins
from outfield.env import observation as ob
from outfield.env.env import N, OutfieldEnv, _outcome
from outfield.env.scenarios import counts, is_full_match


class _Side(OutfieldEnv):
    """One team's view; the engine belongs to TwoTeamEnv."""

    def __init__(self, scenario, seed, n_players, **kwargs):
        super().__init__(scenario, seed, **kwargs)
        self.n_left = n_players  # "left" = this side, as GRF presents it
        self.present = np.zeros(N, bool)
        self.present[:n_players] = True

    def begin(self, raw_list, seed):
        actives = [int(o["active"]) for o in raw_list]
        assert actives == list(range(self.n_left)), f"agent i must control player i, got {actives}"
        self.raw_list = raw_list
        self.steps = 0
        self.score = tuple(raw_list[0]["score"])
        self.possession.reset()
        self.possession(raw_list[0])
        self.memory.reset()
        self.adapter.reset()
        self.duties.reset()
        if self.sampler is not None:
            self.sampler.reset(seed)
        us = np.zeros((N, 2), np.float32)
        us[:self.n_left] = np.asarray(raw_list[0]["left_team"])[:, :2] * ob.METRES
        self.formation = us
        self.manager_part = np.zeros((N, ins.MANAGER_SIZE), np.float32)
        self.plan_name = None
        return self._observe(pressed=[None] * N, instructions=None)

    def commands(self, actions):
        return self.adapter.commands(self.raw_list, actions, self.masks, self.present, self.steps)

    def finish(self, raw_list, done, overridden, pressed, kicks, instructions=None):
        self.raw_list = raw_list
        self.steps += 1
        raw = raw_list[0]
        self.possession(raw)
        obs = self._observe(pressed, instructions)
        score = tuple(raw["score"])
        delta = (score[0] - self.score[0]) - (score[1] - self.score[1])
        self.score = score
        rewards = {"score": np.where(self.present, float(delta), 0.0).astype(np.float32)}
        timed_out = raw["steps_left"] <= 0
        terminated = bool(done and (not timed_out or is_full_match(self.scenario)))
        truncated = bool(done and not terminated)
        view = dict(raw, ball_owned_team=self.possession.owner[0],
                    ball_owned_player=self.possession.owner[1])
        duty_ok, duty_strict, duty_active, duty_target = self.duties(
            view, self.manager_part, self.present, self.formation)
        info = {"overridden": overridden, "duty_ok": duty_ok, "duty_strict": duty_strict,
                "duty_active": duty_active, "duty_target": duty_target, "kicks": kicks,
                "outcome": _outcome(raw, delta, self.possession.team) if done else None,
                "plan": self.plan_name, "raw": raw_list}
        return obs, rewards, terminated, truncated, info

    def close(self):
        pass


class TwoTeamEnv:
    def __init__(self, scenario: str = "11_vs_11_stochastic", seed: int = 0, *,
                 left: dict | None = None, right: dict | None = None, config: dict | None = None,
                 ai_difficulty: float = 0.6):
        """ai_difficulty: strength of the game's AI for the parts each side hands to it (keeper,
        carrier), the same for both sides. GRF's default is 1.0 for the left team and the
        scenario's value (0.6 at normal) for the right, which gave the left side about +0.9 goals
        per match in the first two-team run (2026-12-02)."""
        self.scenario, self.seed = scenario, seed
        config = {**(config or {}), "left_team_difficulty": ai_difficulty,
                  "right_team_difficulty": ai_difficulty}
        n_l, n_r = counts(scenario)
        self.sides = (_Side(scenario, seed, n_l, config=config, **(left or {})),
                      _Side(scenario, seed, n_r, config=config, **(right or {})))
        self.config = self.sides[0].config
        self.n = (n_l, n_r)
        self._env = None
        self._seed_rng = None

    def _make(self, seed):
        if self._env is not None:
            self._env.close()
        self._env = football_env.create_environment(
            self.scenario, representation="raw",
            number_of_left_players_agent_controls=self.n[0],
            number_of_right_players_agent_controls=self.n[1],
            other_config_options={**self.config, "game_engine_random_seed": seed})
        self._env_seed = seed

    def _split(self, raw_list):
        return raw_list[:self.n[0]], raw_list[self.n[0]:]

    def reset(self, seed: int | None = None):
        """Same seeding as OutfieldEnv.reset: a seed replays that game; None = the next game."""
        if self._env is None or seed is not None:
            self._make(self.seed if seed is None else seed)
            self._seed_rng = np.random.default_rng(self._env_seed)
        else:
            next_seed = int(self._seed_rng.integers(1, 2**31 - 1))
            cfg = self._env.unwrapped._config
            cfg["game_engine_random_seed"] = next_seed
            cfg["reverse_team_processing"] = bool(next_seed % 2)
        raw_l, raw_r = self._split(self._env.reset())
        return (self.sides[0].begin(raw_l, seed), self.sides[1].begin(raw_r, seed))

    def step(self, actions_left, actions_right, instructions=(None, None)):
        out = [side.commands(a) for side, a in zip(self.sides, (actions_left, actions_right))]
        raw_list, _, done, _ = self._env.step(list(out[0][0]) + list(out[1][0]))
        halves = self._split(raw_list)
        res = [side.finish(h, done, *o[1:], instructions=ins_)
               for side, h, o, ins_ in zip(self.sides, halves, out, instructions)]
        obs, rew, term, trunc, info = zip(*res)
        return obs, rew, term[0], trunc[0], info

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None
