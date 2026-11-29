"""Many games at once, for any env with the OutfieldEnv-style interface:

    obs = env.reset(seed=None)           dict: "actor" [P, D], optional "state" [S], "present" [P],
                                         "masks" {head: bool[P, n]}
    obs, rewards, terminated, truncated, info = env.step(actions)
                                         rewards: dict of float32[P]; actions: {head: [P], "power": [P]}

SubprocVecEnv runs each game in its own process (the football engine: one game
per core, one engine setting per process). SyncVecEnv runs them in this process
(gym tests). Both reset a finished game by themselves; its last observation is
in infos[k]["final_obs"].

Extra reward terms that need the raw game data run inside the worker, next to
the game, with RewardHook. O2's VecEnv drops info["raw"] before sending, so
this is where e.g. Bernard's keeper_reward has to run:

    make = partial(make_outfield, "11_vs_11_easy_stochastic", keeper="agent",
                   hooks=[KeeperRewardHook()])
    venv = SubprocVecEnv([partial(make, seed=s) for s in range(8)])

Everything passed to SubprocVecEnv must be picklable: top-level functions,
functools.partial, plain classes.
"""

from __future__ import annotations

import multiprocessing as mp
import traceback
from typing import Callable

import numpy as np


def _stack(items):
    first = items[0]
    if isinstance(first, dict):
        return {k: _stack([it[k] for it in items]) for k in first}
    return np.stack(items)


def _slice(actions: dict, k: int) -> dict:
    return {head: np.asarray(v)[k] for head, v in actions.items()}


class _AutoReset:
    """Steps one env; resets it when an episode ends; strips bulky info."""

    def __init__(self, env):
        self.env = env

    def reset(self, seed=None):
        return self.env.reset(seed=seed)

    def step(self, actions):
        obs, rewards, terminated, truncated, info = self.env.step(actions)
        info = {k: v for k, v in info.items() if k != "raw"}
        if terminated or truncated:
            info["final_obs"] = obs
            obs = self.env.reset()
        return obs, rewards, bool(terminated), bool(truncated), info

    def close(self):
        self.env.close()


def _worker(conn, env_fn):
    import warnings
    warnings.filterwarnings("ignore")
    env = None
    try:
        env = _AutoReset(env_fn())
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                conn.send(("ok", env.reset(seed=data)))
            elif cmd == "step":
                conn.send(("ok", env.step(data)))
            elif cmd == "close":
                break
    except Exception:  # noqa: BLE001  report, don't hang the parent
        conn.send(("error", traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
        conn.close()


class SubprocVecEnv:
    def __init__(self, env_fns: list[Callable]):
        ctx = mp.get_context("spawn")
        self.n = len(env_fns)
        self.conns, self.procs = [], []
        for fn in env_fns:
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, fn), daemon=True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)

    def _gather(self):
        out = []
        for conn in self.conns:
            status, payload = conn.recv()
            if status == "error":
                self.close()
                raise RuntimeError(f"env worker failed:\n{payload}")
            out.append(payload)
        return out

    def reset(self, seeds=None) -> dict:
        seeds = [None] * self.n if seeds is None else list(seeds)
        for conn, seed in zip(self.conns, seeds):
            conn.send(("reset", seed))
        return _stack(self._gather())

    def step(self, actions: dict[str, np.ndarray]):
        for k, conn in enumerate(self.conns):
            conn.send(("step", _slice(actions, k)))
        return _pack(self._gather())

    def close(self):
        for conn in self.conns:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for proc in self.procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
        self.conns, self.procs = [], []


class SyncVecEnv:
    def __init__(self, env_fns: list[Callable]):
        self.envs = [_AutoReset(fn()) for fn in env_fns]
        self.n = len(self.envs)

    def reset(self, seeds=None) -> dict:
        seeds = [None] * self.n if seeds is None else list(seeds)
        return _stack([e.reset(seed=s) for e, s in zip(self.envs, seeds)])

    def step(self, actions):
        return _pack([e.step(_slice(actions, k)) for k, e in enumerate(self.envs)])

    def close(self):
        for e in self.envs:
            e.close()


def _pack(results):
    obs = _stack([r[0] for r in results])
    rewards = _stack([r[1] for r in results])
    terminated = np.array([r[2] for r in results])
    truncated = np.array([r[3] for r in results])
    infos = [r[4] for r in results]
    return obs, rewards, terminated, truncated, infos


# --- football -----------------------------------------------------------------------------------


class RewardHook:
    """Adds one reward term computed from the raw game data, inside the worker.
    Subclass and implement __call__(env, prev_raw_list, obs, info) -> float32[11]."""

    name = "hook"

    def reset(self, env):
        pass

    def __call__(self, env, prev_raw, obs, info) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class HookedEnv:
    """OutfieldEnv plus reward hooks: rewards[hook.name] is added every step."""

    def __init__(self, env, hooks=()):
        self.env, self.hooks = env, list(hooks)

    def reset(self, seed=None):
        obs = self.env.reset(seed=seed)
        for h in self.hooks:
            h.reset(self.env)
        return obs

    def step(self, actions):
        prev_raw = self.env.raw_list
        obs, rewards, terminated, truncated, info = self.env.step(actions)
        for h in self.hooks:
            rewards[h.name] = np.asarray(h(self.env, prev_raw, obs, info), np.float32)
        return obs, rewards, terminated, truncated, info

    def close(self):
        self.env.close()


def make_outfield(scenario: str, seed: int = 0, hooks=(), **kwargs):
    """Factory for SubprocVecEnv: an OutfieldEnv (with optional reward hooks)."""
    from outfield.env import OutfieldEnv
    env = OutfieldEnv(scenario, seed=seed, **kwargs)
    return HookedEnv(env, hooks) if hooks else env
