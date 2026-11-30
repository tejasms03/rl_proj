"""A tiny stand-in for VecEnv with the same interface and a learnable task
(docs/mappo_plan.md §8 M1). No engine: thousands of steps per second.

Task: each step every agent sees a target direction (one of 16) and a target
speed (walk / sprint) in its own row. The team reward "mock" is the mean over
agents of [move == target] + 0.5 [speed == target, when executed]. Best mean
return per episode is 1.5 x `length`.

Exercised on purpose:
- slot 0 is always overridden (as the game's AI keeper);
- other agents are overridden with probability p_override (their choice then
  doesn't count, as with ai_on_ball / kick wind-up);
- the speed choice is deferred (executed False) with probability p_defer;
- the ball head mask allows choice 1 only sometimes (legality checks);
- episodes truncate at `length` and terminate early with probability p_term per step;
- finished games reset by themselves and put the last obs in infos[k]["final_obs"].
"""

from __future__ import annotations

import numpy as np

from outfield.env import instructions as ins
from outfield.env import observation as ob

N = 11
ROW = ob.ACTOR_SIZE + ins.SIZE
_, STATE = ob.state_layout(ins.SIZE)
SELF0 = ob.ACTOR_LAYOUT["self"].start
TARGET_COLS = slice(SELF0 + ob.SELF["attributes"].start, SELF0 + ob.SELF["attributes"].start + 16)
SPEED_COL = SELF0 + ob.SELF["attributes"].start + 16
ACTIVE_COL = SELF0 + ob.SELF["active"].start
HEADS = {"move": 17, "speed": 3, "ball": 8, "defend": 5}


class MockVecEnv:
    def __init__(self, n: int, n_agents: int = 3, seeds=None, length: int = 20,
                 p_override: float = 0.05, p_defer: float = 0.1, p_term: float = 0.0):
        self.n, self.n_agents, self.length = n, n_agents, length
        self.p_override, self.p_defer, self.p_term = p_override, p_defer, p_term
        seeds = list(range(n)) if seeds is None else list(seeds)
        self.rngs = [np.random.default_rng(s) for s in seeds]
        self.present = np.zeros(N, bool)
        self.present[:n_agents + 1] = True            # keeper + n_agents outfield players
        self.steps = np.zeros(n, int)
        self.target = np.zeros((n, N), int)
        self.speed = np.zeros((n, N), int)
        self.ball_ok = np.zeros((n, N), bool)
        self.episode_return = np.zeros(n)

    # --- interface ----------------------------------------------------------------------

    def reset(self, seeds=None) -> dict:
        if seeds is not None:
            self.rngs = [np.random.default_rng(s) for s in seeds]
        for k in range(self.n):
            self._new_episode(k)
        return self._obs_all()

    def step(self, actions: dict, instructions=None):
        rewards = np.zeros((self.n, N), np.float32)
        term = np.zeros(self.n, bool)
        trunc = np.zeros(self.n, bool)
        infos = []
        for k in range(self.n):
            rng = self.rngs[k]
            overridden = np.zeros(N, bool)
            overridden[0] = True
            overridden[1:] = rng.random(N - 1) < self.p_override
            overridden &= self.present
            executed = {h: self.present & ~overridden for h in (*HEADS, "power")}
            executed["speed"] = executed["speed"] & (rng.random(N) >= self.p_defer)
            executed["power"] = executed["power"] & (np.asarray(actions["ball"][k]) > 0)
            agents = [i for i in range(1, self.n_agents + 1)]
            score = 0.0
            for i in agents:
                if overridden[i]:
                    continue
                score += float(int(actions["move"][k][i]) == self.target[k, i])
                if executed["speed"][i]:
                    score += 0.5 * float(int(actions["speed"][k][i]) == self.speed[k, i])
            r = score / len(agents)
            rewards[k, self.present] = r
            self.episode_return[k] += r
            self.steps[k] += 1
            info = {"overridden": overridden, "executed": executed, "kicks": [],
                    "duty_ok": np.full(N, np.nan, np.float32), "duty_strict": np.full(N, np.nan, np.float32),
                    "duty_active": np.full(N, -1), "duty_target": np.full((N, 2), np.nan, np.float32),
                    "plan": None, "outcome": None}
            if rng.random() < self.p_term:
                term[k] = True
            elif self.steps[k] >= self.length:
                trunc[k] = True
            self._draw(k)
            if term[k] or trunc[k]:
                info["outcome"] = "other" if term[k] else "time"
                info["final_obs"] = self._obs(k)
                info["episode_return"] = float(self.episode_return[k])
                self._new_episode(k)
            infos.append(info)
        return self._obs_all(), {"mock": rewards}, term, trunc, infos

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- internals ------------------------------------------------------------------------

    def _new_episode(self, k):
        self.steps[k] = 0
        self.episode_return[k] = 0.0
        self._draw(k)

    def _draw(self, k):
        rng = self.rngs[k]
        self.target[k] = rng.integers(1, 17, N)
        self.speed[k] = rng.integers(0, 2, N)
        self.ball_ok[k] = rng.random(N) < 0.5

    def _obs(self, k) -> dict:
        rng = self.rngs[k]
        actor = np.zeros((N, ROW), np.float32)
        for i in np.nonzero(self.present)[0]:
            actor[i, ACTIVE_COL] = 1.0
            actor[i, TARGET_COLS.start + self.target[k, i] - 1] = 1.0
            actor[i, SPEED_COL] = float(self.speed[k, i])
            # teammate rows: the other present slots, active, with noise
            for r, j in enumerate([j for j in range(N) if j != i]):
                if self.present[j]:
                    base = ob.ACTOR_LAYOUT["teammates"].start + r * ob.MATE_SIZE
                    actor[i, base:base + ob.MATE_SIZE] = rng.normal(0, 0.3, ob.MATE_SIZE)
                    actor[i, base + ob.MATE["active"].start] = 1.0
            for j in range(self.n_agents + 1):
                base = ob.ACTOR_LAYOUT["opponents"].start + j * ob.OPP_SIZE
                actor[i, base:base + ob.OPP_SIZE] = rng.normal(0, 0.3, ob.OPP_SIZE)
                actor[i, base + ob.OPP["active"].start] = 1.0
        state = np.zeros(STATE, np.float32)
        state[:ob.STATE_GLOBAL_SIZE] = rng.normal(0, 0.3, ob.STATE_GLOBAL_SIZE)
        lay, _ = ob.state_layout(ins.SIZE)
        ours = state[lay["ours"]].reshape(N, ob.STATE_PLAYER_SIZE)
        ours[self.present, ob.STATE_PLAYER["present"].start] = 1.0
        ours[self.present, ob.STATE_PLAYER["active"].start] = 1.0
        state[lay["ours"]] = ours.ravel()
        state[lay["global"].start] = self.steps[k] / self.length  # the clock, for the critic
        masks = {h: np.zeros((N, n), bool) for h, n in HEADS.items()}
        for h in masks:
            masks[h][:, 0] = True
        for h in ("move", "speed"):
            masks[h][self.present] = True
        masks["speed"][:, 2] = False
        masks["ball"][self.present & self.ball_ok[k], 1] = True
        masks["move"][0, 1:] = masks["speed"][0, 1:] = False  # keeper left to "the AI"
        return {"actor": actor, "state": state, "present": self.present.copy(), "masks": masks}

    def _obs_all(self) -> dict:
        items = [self._obs(k) for k in range(self.n)]
        return {"actor": np.stack([o["actor"] for o in items]), "state": np.stack([o["state"] for o in items]),
                "present": np.stack([o["present"] for o in items]),
                "masks": {h: np.stack([o["masks"][h] for o in items]) for h in HEADS}}
