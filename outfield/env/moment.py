"""MomentEnv: training episodes that start from real match moments (docs/policies/CONTRACT.md).

    env = MomentEnv(seed=1, moment={"pool": "runs/pools/deep_regain_lowblock_train.pkl", "task": "carrier"})
    obs = env.reset()
    obs, rewards, terminated, truncated, info = env.step(actions)   # actions may carry "defer"

An 11 v 11 OutfieldEnv (the game's hard AI on both sides) whose every episode is one moment from a
snapshot pool (`manager/moment_pool.py`): reset loads a snapshot (`OutfieldEnv.set_state`),
re-applies that match's levers (our style, their habit) and hands the moment's slots to the policy
(`set_policy_slots`). Only those slots allow `defer` (obs["masks"]["defer"], [11, 2]); the trainer
reads them from there (mappo.runner: trained rows).

A task decides when the policy's window ends and what it is paid. When the window ends, the env
hands the slots back and plays the game's AI on to the task's horizon inside that same step, then
pays the outcome there and terminates: the policy is paid for what happens after it hands back,
and no AI-only steps reach the trainer. Rewards (one float32[11] per task key, the same value on
every row; only the policy's rows are trained) also include "score" (0) for the mixer's bookkeeping.

Tasks: TASKS below. Pool snapshots are dicts {state, slots, theirs, seed, step}; the pool's
meta has {trigger, ours, scenario, config}.
"""
from __future__ import annotations

import pickle
import zlib

import numpy as np

from outfield.env.env import N, OutfieldEnv

MX, MY = 54.4, 83.6
THIRD_X = 1.0 / 3.0


def load_pool(path: str) -> dict:
    with open(path, "rb") as f:
        pool = pickle.load(f)
    return pool


def snapshot_state(snap: dict) -> dict:
    s = snap["state"]
    return pickle.loads(zlib.decompress(s)) if isinstance(s, (bytes, bytearray)) else s


class ShotTracker:
    """Our shots and their xG (project table), as manager/carrier_test.py and engine_styles.play
    detect them: the ball loose, moving fast at a goal, after a team had it."""

    def __init__(self):
        from manager.oracle_env import XG_TABLE
        from value.xg import Table
        self.table = Table.load(XG_TABLE)
        self.reset()

    def reset(self):
        self.owner, self.shot_open, self.last_ball = None, False, [None, None]
        self.xg, self.shots = [0.0, 0.0], [0, 0]

    def __call__(self, raw):
        from grf_tools.matchstats import _is_shot
        t = int(raw["ball_owned_team"])
        if t == -1:
            o = self.owner
            if o is not None and not self.shot_open and self.last_ball[o] is not None and _is_shot(raw, o):
                sign = 1.0 if o == 0 else -1.0
                x, y = self.last_ball[o]
                self.xg[o] += float(self.table(sign * x * MX, sign * y * MY))
                self.shots[o] += 1
                self.shot_open = True
        else:
            self.shot_open, self.owner = False, t
            self.last_ball[t] = (float(raw["ball"][0]), float(raw["ball"][1]))


class CarrierTask:
    """C2: our carrier right after a deep regain (manager/carrier_test.py DeepRegain; pool trigger
    "deep_regain"). Window: until he loses it, a team-mate has it, the ball is loose more than
    release_m from him, play stops, or window_steps. Outcome over `horizon` steps from the regain
    (the AI plays on after the window): final_third (one of ours on the ball at raw x > 1/3),
    lost (theirs on it), xg (our shots). Per policy step: overrule (he didn't defer)."""
    name = "carrier"
    keys = ("final_third", "lost", "xg", "overrule")
    ENDS = ("lost", "teammate", "released", "play_stopped", "time", "match_end")

    def __init__(self, window_steps: int = 50, horizon: int = 100, release_m: float = 5.0):
        self.window_steps, self.horizon, self.release_m = int(window_steps), int(horizon), float(release_m)

    def reset(self, env, snap):
        self.slot = int(snap["slots"][0])
        self.reached = self.lost = False
        self.shots = ShotTracker()
        self.end = None

    def observe(self, raw):
        team, x = int(raw["ball_owned_team"]), float(raw["ball"][0])
        self.reached |= team == 0 and x > THIRD_X
        self.lost |= team == 1
        self.shots(raw)

    def window_end(self, raw, k: int):
        team, player, mode = int(raw["ball_owned_team"]), int(raw["ball_owned_player"]), int(raw["game_mode"])
        if mode != 0:
            return "play_stopped"
        if team == 1:
            return "lost"
        if team == 0 and player != self.slot:
            return "teammate"
        if team == -1:
            d = (np.asarray(raw["ball"][:2]) - np.asarray(raw["left_team"][self.slot][:2])) * (MX, MY)
            if np.hypot(*d) > self.release_m:
                return "released"
        if k >= self.window_steps:
            return "time"
        return None

    def outcome(self) -> tuple[dict, str]:
        r = {"final_third": float(self.reached), "lost": float(self.lost), "xg": float(self.shots.xg[0])}
        name = "final_third" if self.reached else "lost" if self.lost else "kept"
        return r, name


class HunterTask:
    """B: our 3 hunters right after we lose the ball (pool trigger "lost_ball", slots as
    manager.policy_runner.CounterPress). Window: until one of ours has the ball, a free kick or
    penalty is given, play stops, or window_steps (10 s); nothing is played on after it
    (horizon 0). Ends as CounterPress.end, with two splits the reward needs: our keeper on the
    ball is "keeper" (not a regain), and a foul is ours or theirs by the taker (the player of
    either team nearest the ball at the whistle; REPORT.md, D1). Outcome: won_back (one of our
    outfield players on the ball), foul_ours, our_third (theirs on the ball at raw x < -1/3 in the
    window, counted only when the moment started outside our third). Per policy step: overrule.
    paired: every outcome term is paid minus what the game's AI got on this same moment
    (snap["engine"], written by manager/hunter_pool_check.py --write). The engine is deterministic
    from a snapshot, so a moment where the policy changes nothing pays exactly 0 and only the
    moments it turns (either way) carry a reward. The ending's name stays the real ending."""
    name = "hunter"
    keys = ("won_back", "foul_ours", "our_third", "overrule")
    ENDS = ("won_back", "keeper", "foul_ours", "foul_theirs", "play_stopped", "time", "match_end")
    FOUL_MODES = (3, 6)

    def __init__(self, window_steps: int = 100, paired: bool = False):
        self.window_steps, self.horizon, self.paired = int(window_steps), 0, bool(paired)

    def reset(self, env, snap):
        self.slots = tuple(int(s) for s in snap["slots"])
        self.start_x, self.entered, self.end = None, False, None
        self.base = snap.get("engine") if self.paired else None
        assert not self.paired or self.base is not None, \
            "paired hunter task: the pool has no engine outcomes (manager.hunter_pool_check --write)"

    def observe(self, raw):
        team, x = int(raw["ball_owned_team"]), float(raw["ball"][0])
        if self.start_x is None:
            self.start_x = x
        if self.end is None and team == 1 and x < -THIRD_X and self.start_x >= -THIRD_X:
            self.entered = True

    def window_end(self, raw, k: int):
        team, player, mode = int(raw["ball_owned_team"]), int(raw["ball_owned_player"]), int(raw["game_mode"])
        end = None
        if mode in self.FOUL_MODES:
            b = np.asarray(raw["ball"][:2])
            d_ours = np.hypot(*((np.asarray(raw["left_team"])[:, :2] - b) * (MX, MY)).T).min()
            d_theirs = np.hypot(*((np.asarray(raw["right_team"])[:, :2] - b) * (MX, MY)).T).min()
            end = "foul_ours" if d_theirs < d_ours else "foul_theirs"
        elif team == 0:
            end = "keeper" if player == 0 else "won_back"
        elif mode != 0:
            end = "play_stopped"
        elif k >= self.window_steps:
            end = "time"
        self.end = end
        return end

    def outcome(self) -> tuple[dict, str]:
        end = self.end or "match_end"
        r = {"won_back": float(end == "won_back"), "foul_ours": float(end == "foul_ours"),
             "our_third": float(self.entered)}
        if self.base is not None:
            r = {k: v - float(self.base[k]) for k, v in r.items()}
        return r, end


TASKS = {"carrier": CarrierTask, "hunter": HunterTask}


class MomentEnv(OutfieldEnv):
    def __init__(self, scenario: str | None = None, seed: int = 0, *, moment: dict, config: dict | None = None,
                 sampler=None, **ignored):
        from manager.policy_runner import match_config
        self.pool = load_pool(moment["pool"])
        meta = self.pool["meta"]
        self.snaps = self.pool["snaps"]
        assert self.snaps, f"empty pool {moment['pool']}"
        self.ours = meta["ours"]
        opts = {k: v for k, v in moment.items() if k not in ("pool", "eval_pool", "task", "eval")}
        self.task = TASKS[moment.get("task", "carrier")](**opts)
        cfg = {**match_config(self.ours, shadow=False), **meta.get("config", {}), **(config or {})}
        super().__init__(meta.get("scenario", "11_vs_11_stochastic"), seed, ai_on_ball=False,
                         sampler=None, config=cfg, ai_slots=range(1, N))
        self.eval = bool(moment.get("eval"))
        self._rng = np.random.default_rng([seed, 777])
        self._count = 0
        self.snap = None

    # --- episodes -------------------------------------------------------------------------------

    def _levers(self, theirs: str):
        from manager.policy_runner import setup_ours, setup_theirs
        u = self._env.unwrapped
        setup_ours(u, self.ours)
        setup_theirs(u, theirs)

    def _with_defer(self, obs):
        d = np.zeros((N, 2), bool)
        d[:, 0] = True
        for s in self.policy_slots:
            d[s, 1] = bool(self.present[s])
        obs["masks"]["defer"] = d
        return obs

    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self._rng = np.random.default_rng([seed, 777])
        if self._env is None:
            super().reset(seed=self.seed)
        i = int(self._rng.integers(len(self.snaps)))
        self.snap = self.snaps[i]
        self._count += 1
        obs = self.set_state(snapshot_state(self.snap))
        self._levers(self.snap["theirs"])
        obs["masks"] = self.set_policy_slots(self.snap["slots"])
        self.task.reset(self, self.snap)
        self.k = 0
        return self._with_defer(obs)

    def step(self, actions, instructions=None):
        policy = np.isin(np.arange(N), self.policy_slots)
        obs, _, term, trunc, info = super().step(actions, instructions)
        raw = self.raw_list[0]
        self.k += 1
        self.task.observe(raw)
        rows = policy & self.present
        overrule = (rows & ~info["deferred"] & ~info["overridden"]).astype(np.float32)
        why = "match_end" if (term or trunc) else self.task.window_end(raw, self.k)
        rewards = {"score": np.zeros(N, np.float32), "overrule": overrule}
        for key in self.task.keys:
            rewards.setdefault(key, np.zeros(N, np.float32))
        if why is None:
            return self._with_defer(obs), rewards, False, False, dict(info, outcome=None)
        # The window is over: hand back, let the AI play on to the horizon, pay the outcome.
        k_end = self.k
        self.set_policy_slots(())
        idle = {h: np.zeros(N, int) for h in obs["masks"] if h != "defer"}
        idle["power"] = np.zeros(N)
        done = term or trunc
        while not done and self.k < self.task.horizon:
            obs, _, t2, tr2, _ = super().step(idle)
            self.k += 1
            self.task.observe(self.raw_list[0])
            done = t2 or tr2
        out, name = self.task.outcome()
        for key, v in out.items():
            rewards[key] = np.where(self.present, v, 0.0).astype(np.float32)
        info = dict(info, outcome=name, moment={"window_end": why, "window_steps": k_end, **out,
                                                "snap_seed": self.snap.get("seed"), "snap_step": self.snap.get("step")})
        return self._with_defer(obs), rewards, True, False, info
