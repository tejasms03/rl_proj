"""Many OutfieldEnv games at once, one per process.

    venv = VecEnv(8, scenario="11_vs_11_easy_stochastic", seeds=range(8))
    obs = venv.reset()                       # dict of arrays with a leading [8] axis
    obs, rewards, terminated, truncated, infos = venv.step(actions)   # actions: [8, 11] per head
    venv.close()

Each game runs in its own spawned process: the engine is CPU-only, one game
per core, and one engine setting per process (docs/CONTEXT.md §7.7). A
finished game resets by itself; its last observation is in
infos[k]["final_obs"] and the returned obs is the new game's first.
`instructions` (optional) is [n, 11, 85]; None leaves each game's sampler on.

Several scenes in one VecEnv: pass `scenario` as a list, one scene per worker (a worker keeps
its scene for life: one engine per process), and optionally `scene_config={scene: {options}}`
on top of `config`. All scenes must share physics_steps_per_frame. `assign_scenes` spreads a
{scene: weight} mix over n workers; `venv.scenarios` lists each worker's scene.

Threads: every worker runs single-threaded (OMP_NUM_THREADS = MKL_NUM_THREADS = 1 in its
environment from the moment it is spawned, torch threads 1 if torch gets loaded there): the
engine is one game per core, and n workers each opening a thread pool of their own would
fight the learner for the same cores. `venv.threads()` reports what a worker sees.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback

import numpy as np

WORKER_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")


def assign_scenes(mix: dict, n: int) -> list[str]:
    """Scene of each of n workers for a {scene: weight} mix: smooth weighted round-robin, so
    every prefix of the list is as close to the weights as whole workers allow and the scenes
    are interleaved. Deterministic; ties go to the scene listed first."""
    names = [k for k, w in mix.items() if float(w) > 0]
    if not names:
        raise ValueError(f"scenario_mix needs at least one positive weight, got {mix}")
    weights = [float(mix[k]) for k in names]
    total, current, out = sum(weights), [0.0] * len(names), []
    for _ in range(n):
        current = [c + w for c, w in zip(current, weights)]
        j = max(range(len(names)), key=lambda i: (current[i], -i))
        current[j] -= total
        out.append(names[j])
    return out


def _worker(conn, kwargs):
    import sys
    import warnings
    warnings.filterwarnings("ignore")
    for var in WORKER_THREAD_VARS:   # already set by the parent at spawn; kept here for other launchers
        os.environ[var] = "1"
    from outfield.env.env import OutfieldEnv
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(1)
    env = None
    try:
        if kwargs.get("moment"):
            from outfield.env.moment import MomentEnv
            env = MomentEnv(**kwargs)
        else:
            kwargs.pop("moment", None)
            env = OutfieldEnv(**kwargs)
        while True:
            cmd, data = conn.recv()
            if cmd == "threads":
                torch = sys.modules.get("torch")
                conn.send(("ok", {**{var: os.environ.get(var) for var in WORKER_THREAD_VARS},
                                  "torch": torch.get_num_threads() if torch is not None else None}))
            elif cmd == "reset":
                conn.send(("ok", env.reset(seed=data)))
            elif cmd == "step":
                actions, instructions = data
                obs, rewards, terminated, truncated, info = env.step(actions, instructions)
                info = {k: v for k, v in info.items() if k != "raw"}  # raw obs stay in the worker
                if terminated or truncated:
                    info["final_obs"] = obs
                    obs = env.reset()
                conn.send(("ok", (obs, rewards, terminated, truncated, info)))
            elif cmd == "close":
                break
    except Exception:  # noqa: BLE001  report, don't hang the parent
        conn.send(("error", traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
        conn.close()


def _stack(items):
    first = items[0]
    if isinstance(first, dict):
        return {k: _stack([it[k] for it in items]) for k in first}
    return np.stack(items)


class VecEnv:
    def __init__(self, n: int, scenario="11_vs_11_easy_stochastic", seeds=None, scene_config: dict | None = None,
                 **env_kwargs):
        """scenario: one scene, or a list with each worker's scene. scene_config: {scene:
        {options}} merged over env_kwargs["config"] for the workers playing that scene."""
        seeds = list(range(n)) if seeds is None else list(seeds)
        assert len(seeds) == n
        self.scenarios = [scenario] * n if isinstance(scenario, str) else list(scenario)
        assert len(self.scenarios) == n, f"{n} workers need {n} scenes, got {len(self.scenarios)}"
        ctx = mp.get_context("spawn")
        self.n = n
        self.conns, self.procs = [], []
        base = env_kwargs.pop("config", None) or {}
        before = {var: os.environ.get(var) for var in WORKER_THREAD_VARS}
        os.environ.update({var: "1" for var in WORKER_THREAD_VARS})   # a spawned child starts with these
        try:
            for k in range(n):
                scene = self.scenarios[k]
                config = {**base, **((scene_config or {}).get(scene) or {})}
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=_worker, daemon=True,
                                   args=(child, dict(scenario=scene, seed=seeds[k], config=config, **env_kwargs)))
                proc.start()
                child.close()
                self.conns.append(parent)
                self.procs.append(proc)
        finally:
            for var, value in before.items():   # the parent (the learner) keeps its own setting
                if value is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = value

    def threads(self) -> dict:
        """What worker 0 runs with: {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "torch" (None: not loaded)}."""
        self.conns[0].send(("threads", None))
        status, payload = self.conns[0].recv()
        if status == "error":
            self.close()
            raise RuntimeError(f"env worker failed:\n{payload}")
        return payload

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

    def step(self, actions: dict[str, np.ndarray], instructions: np.ndarray | None = None):
        for k, conn in enumerate(self.conns):
            per_env = {head: np.asarray(v)[k] for head, v in actions.items()}
            conn.send(("step", (per_env, None if instructions is None else instructions[k])))
        results = self._gather()
        obs = _stack([r[0] for r in results])
        rewards = _stack([r[1] for r in results])
        terminated = np.array([r[2] for r in results])
        truncated = np.array([r[3] for r in results])
        infos = [r[4] for r in results]
        return obs, rewards, terminated, truncated, infos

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

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
