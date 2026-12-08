"""AIManagerEnv: the manager coaches the game AI team (frozen 3-day plan, 2026-12-07).

    env = AIManagerEnv(seed=1)
    obs = env.reset()
    obs, rewards, terminated, truncated, info = env.step({"tactic": np.array([2])})

Our side (left): the game's AI plays outfield slots 1-10 at difficulty 0.95; the keeper is the
keeper of record (`models/keeper_v3.pt`, KeeperNet, sampled as in `ppo.examples.eval_keeper`).
The opponent (right): the game's AI at 0.95, one style per match from STYLES, drawn from the
match seed (so every policy meets the same opponent on the same seed).

One decision = one of the 7 styles of `manager.style_counter.STYLES`, applied at once to the AI
team through the engine's team tactics (`set_team_tactics`: overrides cleared, then set), every
WINDOW env steps (10 s) or earlier at a restart (as `ManagerEnv`).

  obs["actor"]   float32[1, OBS_SIZE]   (layout: OBS_NAMES; no opponent style label)
  obs["masks"]   {"tactic": bool[1, 7]}
  rewards        {"score": float32[1]}  xG for - xG against in the window (value/xg_table.json)
                                        + LAMBDA * (goals for - against) - SWITCH_COST if changed
                                        + result (+1 / 0 / -1) at full time
  info["dt"]                            env steps in the window (gamma ** dt in GAE)

Frozen matches (2026-12-08): the engine can lock up with a player standing on the ball and the
defender marking him waiting goal-side (runs/stall). With end_stalls (default), a match ends
at once when the ball's path over STALL_STEPS consecutive open-play steps is under STALL_M:
terminated, the score so far is the result, info["stalled"] = True.

`fixed=` plays a policy-free match for tests: a style name, or a callable(env) -> style index.
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np

from grf_tools.matchstats import _is_shot
from manager.env import MIN_GAP, SWITCH_COST, WINDOW, ManagerEnv, _Window
from manager.oracle_env import LAMBDA, XG_TABLE
from manager.style_counter import STYLES
from value.xg import MX, MY, Table

NAMES = list(STYLES)                       # default, deep_block, compact, narrow, wide, press_low, press_high
N_STYLES = len(NAMES)
CFG = {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}
KEEPER = Path(__file__).resolve().parent.parent / "models" / "keeper_v3.pt"

OBS_NAMES = (
    ["score_diff", "time_left"]
    + [f"style_{t}" for t in NAMES]
    + ["w_possession", "w_shots_for", "w_shots_against", "w_goals_for", "w_goals_against",
       "w_regains", "w_regain_x", "w_ball_x", "w_losses_own_half", "w_their_line_x",
       "m_shots_for", "m_shots_against", "w_xg_for", "w_xg_against", "m_xg_for", "m_xg_against"]
)
OBS_SIZE = len(OBS_NAMES)
STALL_STEPS, STALL_M = 300, 3.0           # 30 s of open play, ball path under 3 m


def opponent_style(match_seed: int) -> int:
    return int(np.random.default_rng([match_seed, 6007]).integers(N_STYLES))


class AIManagerEnv(ManagerEnv):
    def __init__(self, scenario: str = "11_vs_11_stochastic", seed: int = 0, *,
                 lam: float = LAMBDA, switch_cost: float = SWITCH_COST, keeper: str | Path = KEEPER,
                 opponent: str | None = None, magnet: bool = False, end_stalls: bool = True,
                 stall_breaker: bool = False, our_difficulty: float = 0.95,
                 their_difficulty: float = 0.95):
        import torch

        from grf_tools.keeper import KeeperNet, check_shot_position
        from outfield.env import OutfieldEnv
        from ppo import TupleNet

        self.seed, self.lam, self.switch_cost, self.shot_w = seed, lam, switch_cost, 0.0
        self.opponent = opponent              # None: drawn per match from the seed
        self.end_stalls = end_stalls
        self.our_d, self.their_d = float(our_difficulty), float(their_difficulty)
        self.env = OutfieldEnv(scenario, seed=seed, keeper="agent", ai_slots=range(1, 11),
                               sampler=None, keeper_check=check_shot_position,
                               config={**CFG, "ball_magnet": bool(magnet),
                                       # same names as on ppo (2026-12-08); both always set
                                       "left_team_difficulty": float(our_difficulty),
                                       "right_team_difficulty": float(their_difficulty),
                                       # only when on: older engines lack the option
                                       **({"stall_breaker": True} if stall_breaker else {})})
        net = KeeperNet()
        net.load_state_dict(torch.load(keeper, map_location="cpu"))
        self.keeper = TupleNet(net)
        torch.manual_seed(seed)
        self.xg = Table.load(XG_TABLE)
        self.chosen = np.zeros(N_STYLES)
        self._seeds = np.random.default_rng([seed, 104729])

    # --- tactics ---------------------------------------------------------------------------

    def _apply(self, side: str, style: int):
        u = self.env._env.unwrapped
        u.set_team_tactics(side, {})
        if STYLES[NAMES[style]]:
            u.set_team_tactics(side, STYLES[NAMES[style]])

    # --- gym-style interface -----------------------------------------------------------------

    def reset(self, seed: int | None = None) -> dict:
        self.match_seed = seed if seed is not None else int(self._seeds.integers(1, 2**31 - 1))
        self.obs = self.env.reset(seed=self.match_seed)
        cfg = self.env._env.unwrapped._config
        assert abs(cfg["left_team_difficulty"] - self.our_d) < 1e-9 and \
            abs(cfg["right_team_difficulty"] - self.their_d) < 1e-9, "team levels not applied"
        self.their = NAMES.index(self.opponent) if self.opponent else opponent_style(self.match_seed)
        self._apply("right", self.their)
        self._apply("left", 0)                 # default until the first decision
        self.tactic = -1
        self.match_shots = [0, 0]
        self.owner = self.last_team = None
        self.shot_open = False
        self.last_ball = [None, None]
        self.mode = 0
        self.raw = self.env.raw_list[0]
        self._score = tuple(int(x) for x in self.raw["score"])
        self.win = _Window()
        self.win.xg = [0.0, 0.0]
        self.match_xg = [0.0, 0.0]
        self.shots_against, self.unmatched_goals_against = [], 0
        self._stall_path, self._stall_prev, self.stalled = deque(), None, False
        return self._obs()

    def _keeper_actions(self) -> dict:
        from ppo import act
        o = self.obs
        a = {h: np.zeros(11, int) for h in o["masks"]}
        a["power"] = np.zeros(11)
        k, _, _ = act(self.keeper, o["actor"][:1], None, {h: m[:1] for h, m in o["masks"].items()})
        for h in k:
            a[h][0] = k[h][0]
        return a

    def step(self, actions: dict) -> tuple:
        new = int(np.asarray(actions["tactic"]).ravel()[0])
        changed = self.tactic >= 0 and new != self.tactic
        if new != self.tactic:
            self._apply("left", new)
        self.tactic = new
        self.chosen[new] += 1
        self.win = _Window()
        self.win.xg = [0.0, 0.0]
        done = False
        while True:
            self.obs, _, term, trunc, _ = self.env.step(self._keeper_actions())
            self._track(self.env.raw_list[0])
            if self.end_stalls and self.stalled:
                term = True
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
        info = {"dt": np.array([w.steps], np.float32),
                "score": tuple(int(x) for x in self.raw["score"]),
                "xg": tuple(round(x, 3) for x in self.match_xg),
                "opponent": NAMES[self.their], "stalled": self.stalled,
                "metrics": {**{f"style_share/{t}": float(c / max(1, self.chosen.sum()))
                               for t, c in zip(NAMES, self.chosen)},
                            **({"stalled": float(self.stalled)} if done else {})}}
        return (self._obs(), {"score": np.array([r], np.float32)},
                bool(term), bool(trunc and not term), info)

    # --- bookkeeping -----------------------------------------------------------------------

    def _stall_check(self, raw):
        if int(raw["game_mode"]) != 0:
            self._stall_path.clear()
            self._stall_prev = None
            return
        b = np.asarray(raw["ball"][:2], float) * (MX, MY)
        if self._stall_prev is not None:
            self._stall_path.append(float(np.hypot(*(b - self._stall_prev))))
            if len(self._stall_path) > STALL_STEPS:
                self._stall_path.popleft()
            if len(self._stall_path) == STALL_STEPS and sum(self._stall_path) < STALL_M:
                self.stalled = True
        self._stall_prev = b

    def _track(self, raw):
        self._stall_check(raw)
        team = int(raw["ball_owned_team"])
        if team == -1 and self.owner is not None and not self.shot_open and _is_shot(raw, self.owner):
            b = self.last_ball[self.owner]
            if b is not None:
                sign = 1.0 if self.owner == 0 else -1.0
                p = self.xg(sign * b[0] * MX, sign * b[1] * MY)
                self.win.xg[self.owner] += p
                self.match_xg[self.owner] += p
                if self.owner == 1:            # behind-the-line check (manager.behind_check)
                    us = np.asarray(raw["left_team"])[:, :2]
                    bx = float(b[0])           # where the shooter had the ball, not the ball in flight
                    self.shots_against.append({
                        "step": self.env.steps, "style": NAMES[max(self.tactic, 0)],
                        "goal_side": int((us[1:, 0] < bx).sum()),
                        "keeper_m": round(float((us[0, 0] + 1.0) * MX), 2),
                        "xg": round(float(p), 4), "goal": False})
        if team != -1:
            self.last_ball[team] = (float(raw["ball"][0]), float(raw["ball"][1]))
        against = int(raw["score"][1]) - self._score[1]
        super()._track(raw)
        if against > 0:
            if self.shots_against and not self.shots_against[-1]["goal"]:
                self.shots_against[-1]["goal"] = True
            else:                              # a goal with no recorded shot (own goal, deflection)
                self.unmatched_goals_against += 1

    def _obs(self) -> dict:
        raw, w = self.raw, self.win
        s = raw["score"]
        one_hot = np.eye(N_STYLES)[self.tactic] if self.tactic >= 0 else np.zeros(N_STYLES)
        mean = lambda xs, d=0.0: float(np.mean(xs)) if xs else d
        x = np.concatenate([
            [np.clip((s[0] - s[1]) / 3.0, -1, 1), raw["steps_left"] / 3000.0], one_hot,
            [w.owned_us / w.owned if w.owned else 0.5,
             w.shots[0] / 3.0, w.shots[1] / 3.0, w.goals[0], w.goals[1],
             w.regains / 10.0, mean(w.regain_x), mean(w.ball_x),
             w.losses_own_half / 5.0, mean(w.their_line, 0.5),
             self.match_shots[0] / 10.0, self.match_shots[1] / 10.0,
             w.xg[0], w.xg[1], self.match_xg[0] / 3.0, self.match_xg[1] / 3.0],
        ]).astype(np.float32)
        assert x.shape == (OBS_SIZE,)
        return {"actor": x[None], "present": np.ones(1, bool),
                "masks": {"tactic": np.ones((1, N_STYLES), bool)}}


def play_fixed(seed: int, policy, opponent: str | None = None, magnet: bool = False,
               end_stalls: bool = True, stall_breaker: bool = False) -> dict:
    """One whole match with a policy-free manager: policy = style name or callable(env) -> index.
    Returns the score, xG, opponent style and the styles used."""
    env = AIManagerEnv(seed=seed, opponent=opponent, magnet=magnet, end_stalls=end_stalls,
                      stall_breaker=stall_breaker)
    env.reset(seed=seed)
    used = []
    while True:
        k = NAMES.index(policy) if isinstance(policy, str) else int(policy(env))
        used.append(k)
        _, _, term, trunc, info = env.step({"tactic": np.array([k])})
        if term or trunc:
            break
    env.close()
    return {"seed": seed, "score": info["score"], "gd": info["score"][0] - info["score"][1],
            "xg": info["xg"], "opponent": info["opponent"], "styles": used,
            "stalled": info["stalled"],
            "shots_against": env.shots_against, "unmatched_goals_against": env.unmatched_goals_against}


def bench(seed: int = 1):
    """One match with a random style at each decision: seconds per match, decisions."""
    rng = np.random.default_rng(seed)
    t0 = time.time()
    r = play_fixed(seed, lambda env: rng.integers(N_STYLES))
    print(f"{time.time() - t0:.1f} s per match, {len(r['styles'])} decisions, score {r['score']}, "
          f"xG {r['xg']}, opponent {r['opponent']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bench", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    if a.bench:
        bench(a.seed)
