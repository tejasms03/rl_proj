"""The training loop: rollouts over VecEnv, GAE, PPO updates, logging,
evaluation and checkpoints (docs/mappo_plan.md §5.4, §5.7).

All games run in VecEnv workers; the trainer process never creates an engine
(one engine setting per process, CONTEXT §7.7; bug F1). Training game k uses
seed env.seed * 1000 + k; evaluation seeds start at run.eval_seed (bug F2).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch

from mappo import config as C
from mappo.buffer import Buffer
from mappo.distributions import HEADS, SIZES, ActionDist
from mappo.model import ROW, SELF_ACTIVE, STATE_SIZE, Actor, Critic, load_actor_state
from mappo.ppo import PPO
from mappo.rewards_mix import scene_mixers
from mappo.valuenorm import Identity, ValueNorm

N = 11
HEAD_NAMES = HEADS + ("power",)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def cpu_cores() -> int:
    """Cores this process may use (a Slurm job's allocation, where the OS reports it)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:   # macOS
        return os.cpu_count() or 1


def learner_threads(cfg: C.Config) -> int:
    """run.torch_threads, or its default min(8, cores // 6), at least 1."""
    return int(cfg.run.torch_threads) if cfg.run.torch_threads > 0 else max(1, min(8, cpu_cores() // 6))


def scene_names(cfg: C.Config) -> list[str]:
    """The run's scenes: the mix's (positive weights), or the one scenario."""
    names = [k for k, w in cfg.env.scenario_mix.items() if float(w) > 0]
    return names or [cfg.env.scenario]


def make_envs(cfg: C.Config, n: int, seeds: list[int], scenes: list[str] | None = None):
    """n games. scenes: each worker's scene; default the run's scenario, or its scenario_mix
    spread over the workers by weighted round-robin (outfield.env.vec.assign_scenes)."""
    if cfg.env.mock:
        from mappo.mock_env import MockVecEnv
        return MockVecEnv(n, cfg.env.mock_agents, seeds=seeds)
    from outfield.env.vec import VecEnv, assign_scenes
    if scenes is None:
        scenes = assign_scenes(cfg.env.scenario_mix, n) if cfg.env.scenario_mix else [cfg.env.scenario] * n
    per_scene = {}
    for scene in dict.fromkeys(scenes):
        options = dict(cfg.env.scene_config.get(scene) or {})
        if scene.startswith("ss_") and "ss_difficulty" not in cfg.env.config:
            options.setdefault("ss_difficulty", cfg.env.difficulty)
        per_scene[scene] = options
    if cfg.env.moment:
        # Moment-policy episodes: every worker plays 11 v 11 from a snapshot pool (moment.py).
        return VecEnv(n, scenario=scenes, seeds=seeds, moment=dict(cfg.env.moment),
                      sampler="default" if cfg.env.sampler else None, config={**cfg.env.config})
    return VecEnv(n, scenario=scenes, seeds=seeds, ai_on_ball=cfg.env.ai_on_ball,
                  fetch_first_touch=cfg.env.fetch_first_touch, no_dribble=cfg.env.no_dribble,
                  keeper=cfg.env.keeper, sampler="default" if cfg.env.sampler else None,
                  config={**cfg.env.config}, scene_config=per_scene)


def make_eval_envs(cfg: C.Config):
    """Evaluation games on the held-out seeds: run.eval_envs of them, and at least one per
    scene of a mix (scenes in turn, so every scene is evaluated whatever its training weight)."""
    names = scene_names(cfg)
    n = max(1, cfg.run.eval_envs, len(names))
    if cfg.env.moment and cfg.env.moment.get("eval_pool"):
        # Held-out moments (other match seeds than the training pool).
        c = C.from_dict(C.to_dict(cfg))
        c.env.moment = {**cfg.env.moment, "pool": cfg.env.moment["eval_pool"], "eval": True}
        return make_envs(c, n, [cfg.run.eval_seed + k for k in range(n)])
    return make_envs(cfg, n, [cfg.run.eval_seed + k for k in range(n)], scenes=[names[k % len(names)] for k in range(n)])


def stack_infos(infos: list[dict], key: str, default) -> np.ndarray:
    return np.stack([np.asarray(i.get(key, default)) for i in infos])


def executed_array(infos: list[dict], names: tuple = HEAD_NAMES) -> np.ndarray:
    """[E, 11, len(names)] bool from infos[k]["executed"] ({head: bool[11]}); ones if absent
    (the defer head is never in the env's flags: its choice always counts)."""
    out = np.ones((len(infos), N, len(names)), bool)
    for k, info in enumerate(infos):
        ex = info.get("executed")
        if ex is not None:
            for j, h in enumerate(names):
                if h in ex:
                    out[k, :, j] = ex[h]
    return out


def ensure_defer(obs: dict) -> dict:
    """Give obs["masks"] a "defer" mask when the env has none (every drill): defer never
    allowed, so a defer head has one legal choice (log-probability 0, entropy 0)."""
    m = obs["masks"]
    if "defer" not in m:
        shape = m["move"].shape[:-1] + (2,)
        d = np.zeros(shape, bool)
        d[..., 0] = True
        m["defer"] = d
    return obs





def alive_of(actor_rows: np.ndarray, present: np.ndarray) -> np.ndarray:
    """On the pitch: present and the row's own "active" column set (red card = 0)."""
    return present & (actor_rows[..., SELF_ACTIVE] > 0.5)


class FrameStack:
    """The last k actor rows per game, oldest first; cleared at every episode start."""

    def __init__(self, k: int, rows: np.ndarray):
        self.k = k
        self.buf = np.repeat(rows[:, None], k, axis=1)            # [E, k, 11, 960]

    def view(self) -> np.ndarray:
        e = self.buf.shape[0]
        return self.buf.transpose(0, 2, 1, 3).reshape(e, N, self.k * ROW)

    def with_last(self, k_env: int, row: np.ndarray) -> np.ndarray:
        """The stack of game k_env if `row` were pushed: [11, k * 960]."""
        frames = np.concatenate([self.buf[k_env, 1:], row[None]], axis=0)
        return frames.transpose(1, 0, 2).reshape(N, self.k * ROW)

    def push(self, rows: np.ndarray, reset: np.ndarray) -> None:
        self.buf = np.concatenate([self.buf[:, 1:], rows[:, None]], axis=1)
        for k in np.nonzero(reset)[0]:
            self.buf[k] = rows[k][None]


class Policy:
    """Acting with the actor and critic; numpy in, numpy out."""

    def __init__(self, actor, critic, vn, device, compact: bool = False, debug: bool = False):
        self.actor, self.critic, self.vn, self.device = actor, critic, vn, device
        self.compact, self.debug = compact, debug

    @torch.no_grad()
    def act(self, x, state, masks, present, alive, greedy=False):
        """x [E, 11, D], state [E, S] -> actions {head: [E, 11]}, logp [E, 11, 5],
        values [E, 11] (denormalised)."""
        e = x.shape[0]
        rows = present.reshape(-1) if self.compact else np.ones(e * N, bool)
        idx = np.nonzero(rows)[0]
        d = self.device
        heads = tuple(self.actor.heads.keys())              # HEADS, plus "defer" with the defer head
        if "defer" in heads:
            masks = ensure_defer({"masks": dict(masks)})["masks"]
        xt = torch.from_numpy(x.reshape(e * N, -1)[idx]).to(d)
        mt = {h: torch.from_numpy(masks[h].reshape(e * N, -1)[idx]).to(d) for h in heads}
        logits, a, b = self.actor(xt)
        dist = ActionDist(logits, mt, a, b)
        acts = dist.mode() if greedy else dist.sample()
        logp = dist.head_log_probs(acts)
        self._keep_last(e, idx, dist)
        st = torch.from_numpy(np.repeat(state, N, axis=0)[idx]).to(d)
        slot = torch.from_numpy(np.tile(np.arange(N), e)[idx]).to(d)
        al = torch.from_numpy(alive.reshape(-1)[idx]).to(d)
        v = self.vn.denormalize(self.critic(st, xt[:, -ROW:], slot, al))
        if self.debug:
            for h in heads:
                legal = mt[h].gather(-1, acts[h].unsqueeze(-1)).squeeze(-1)
                assert bool(legal.all()), f"illegal {h} choice sampled (bug A3)"
            assert torch.isfinite(logp).all() and torch.isfinite(v).all(), "non-finite network output"
        out = {}
        for h in heads + ("power",):
            full = np.zeros(e * N, np.float32 if h == "power" else np.int64)
            full[idx] = acts[h].cpu().numpy()
            out[h] = full.reshape(e, N)
        nc = len(heads) + 1
        lp = np.zeros((e * N, nc), np.float32)
        lp[idx] = logp.cpu().numpy()
        vals = np.zeros(e * N, np.float32)
        vals[idx] = v.cpu().numpy()
        return out, lp.reshape(e, N, nc), vals.reshape(e, N)

    def _keep_last(self, e, idx, dist) -> None:
        """For evaluation: the last step's Beta mean per kick type [E, 11, P] (P = 7 per kick,
        1 shared) and ball-head entropy [E, 11]."""
        pm = dist.power_means().cpu().numpy()
        means = np.zeros((e * N, pm.shape[-1]), np.float32)
        means[idx] = pm
        ent = np.zeros(e * N, np.float32)
        ent[idx] = dist.head_entropies()[..., 2].cpu().numpy()
        self.last = {"power_means": means.reshape(e, N, -1), "ball_entropy": ent.reshape(e, N)}

    @torch.no_grad()
    def value(self, x, state, alive):
        """x [B, 11, D], state [B, S] -> [B, 11] denormalised values."""
        e = x.shape[0]
        d = self.device
        xt = torch.from_numpy(x.reshape(e * N, -1)[:, -ROW:]).to(d)
        st = torch.from_numpy(np.repeat(state, N, axis=0)).to(d)
        slot = torch.from_numpy(np.tile(np.arange(N), e)).to(d)
        al = torch.from_numpy(alive.reshape(-1)).to(d)
        return self.vn.denormalize(self.critic(st, xt, slot, al)).cpu().numpy().reshape(e, N)


class Logger:
    def __init__(self, folder: Path, tensorboard: bool):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.file = open(folder / "metrics.jsonl", "a")
        self.tb = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(str(folder))
            except Exception:  # noqa: BLE001  tensorboard is optional
                self.tb = None

    def log(self, row: dict, step: int) -> None:
        self.file.write(json.dumps(row, default=float) + "\n")
        self.file.flush()
        if self.tb is not None:
            for k, v in _flatten(row).items():
                if isinstance(v, (int, float)) and np.isfinite(v):
                    self.tb.add_scalar(k, v, step)

    def close(self):
        self.file.close()
        if self.tb is not None:
            self.tb.close()


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "/"))
        else:
            out[key] = v
    return out


class Runner:
    def __init__(self, cfg: C.Config, folder: Path | None = None):
        self.cfg = cfg
        seed = cfg.env.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.device = pick_device(cfg.run.device)
        self.threads = {"learner": learner_threads(cfg), "cores": cpu_cores()}
        torch.set_num_threads(self.threads["learner"])
        self.actor = Actor(cfg.model).to(self.device)
        self.critic = Critic(cfg.model).to(self.device)
        self.vn = (ValueNorm() if cfg.ppo.value_norm else Identity()).to(self.device)
        self.ppo = PPO(self.actor, self.critic, self.vn, cfg.ppo, self.device)
        self.policy = Policy(self.actor, self.critic, self.vn, self.device, cfg.model.compact, cfg.run.debug)
        self.mixers = scene_mixers(cfg.reward, scene_names(cfg))   # one reward set per scene
        self.mixer = next(iter(self.mixers.values()))
        self.init_log: list[str] = []
        if cfg.run.init_from:
            self.init_weights(Path(cfg.run.init_from))
        self._ball_head_before = None
        if cfg.run.reinit:
            if {"ball_head", "ball_head_none"} & set(cfg.run.reinit):   # kept to log the entropy before / after
                self._ball_head_before = {k: v.detach().clone() for k, v in self.actor.heads["ball"].state_dict().items()}
            self.init_log += self.actor.reinit(cfg.run.reinit)
        for line in self.init_log:
            print(f"init: {line}", flush=True)
        if cfg.env.keeper != "agent" and cfg.ppo.train_keeper:
            raise ValueError("ppo.train_keeper needs env.keeper='agent'")
        self.update_i, self.env_steps = 0, 0
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.folder = folder or Path(cfg.run.out_dir) / cfg.preset / (cfg.run.name or f"{stamp}_s{seed}")
        self.envs = None
        self.eval_envs = None
        self.logger = None

    # --- setup -------------------------------------------------------------------------------

    def start(self):
        cfg = self.cfg
        E = cfg.env.n_envs
        self.envs = make_envs(cfg, E, [cfg.env.seed * 1000 + k for k in range(E)])
        self.scenes = list(getattr(self.envs, "scenarios", None) or [cfg.env.scenario] * E)   # worker k's scene
        counts = {scene: self.scenes.count(scene) for scene in scene_names(cfg)}
        if hasattr(self.envs, "threads"):
            self.threads["worker"] = self.envs.threads()
        print(f"threads: learner {self.threads['learner']} torch threads ({self.threads['cores']} cores); "
              f"each of {E} env workers: {self.threads.get('worker', 'in-process (mock)')}", flush=True)
        if len(counts) > 1:
            print("scenes: " + ", ".join(f"{scene} x{c}" for scene, c in counts.items()), flush=True)
            empty = [scene for scene, c in counts.items() if c == 0]
            if empty:
                print(f"WARNING: {E} workers are too few for the mix; no training games in {empty} "
                      f"(they are still evaluated). Raise env.n_envs.", flush=True)
        self.obs = self.envs.reset()
        self.defer = bool(cfg.model.defer_head)
        if self.defer:
            ensure_defer(self.obs)
        self.stack = FrameStack(max(1, cfg.model.stack_frames), self.obs["actor"])
        mask_sizes = {h: SIZES[h] for h in (HEADS + ("defer",) if self.defer else HEADS)}
        self.buf = Buffer(cfg.ppo.rollout, E, ROW * self.stack.k, STATE_SIZE, mask_sizes)
        self.trained_slots = np.zeros(N, bool)
        self.trained_slots[1:] = True
        self.trained_slots[0] = cfg.ppo.train_keeper
        # Rows handed to the policy for the step about to be played; a moment env reports them in
        # info["policy_rows"] (outfield/env/moment.py) and in obs["masks"]["defer"] at reset.
        self._policy_rows = self._rows_of(self.obs)
        self.ep_return = np.zeros(E)
        self.ep_parts = [dict() for _ in range(E)]
        self.ep_len = np.zeros(E, int)
        self.episodes: list[dict] = []
        self.logger = Logger(self.folder, cfg.run.tensorboard)
        (self.folder / "config.json").write_text(json.dumps(C.to_dict(cfg), indent=2))
        self.last_ckpt = time.time()

    def close(self):
        for envs in (self.envs, self.eval_envs):
            if envs is not None:
                envs.close()
        self.envs = self.eval_envs = None
        if self.logger is not None:
            self.logger.close()
            self.logger = None

    def _rows_of(self, obs) -> np.ndarray:
        """[E, 11]: the rows the policy plays from this observation. A moment env (env.moment)
        allows defer exactly on the slots it handed over, and a new moment (auto-reset) brings
        new slots; ordinary drills: every row."""
        if self.cfg.env.moment:
            return obs["masks"]["defer"][..., 1].copy()
        return np.ones(obs["present"].shape, bool)

    # --- rollout -------------------------------------------------------------------------------

    def collect(self) -> dict:
        cfg, buf = self.cfg, self.buf
        buf.reset()
        t0 = time.time()
        obs = self.obs
        for _ in range(cfg.ppo.rollout):
            x = self.stack.view()
            present = obs["present"]
            alive = alive_of(obs["actor"], present)
            acts, logp, values = self.policy.act(x, obs["state"], obs["masks"], present, alive)
            nxt, rewards, term, trunc, infos = self.envs.step(acts)
            if self.defer:
                ensure_defer(nxt)
            mixed, parts = self._mix(rewards)
            mixed = mixed * present
            boot = np.zeros((len(infos), N), np.float32)
            for k in np.nonzero(trunc)[0]:
                final = infos[k]["final_obs"]
                xf = self.stack.with_last(k, final["actor"])[None]
                af = alive_of(final["actor"][None], final["present"][None])
                boot[k] = self.policy.value(xf, final["state"][None], af)[0]
            buf.add(actor=x, state=obs["state"], masks=obs["masks"], actions=acts, logp=logp,
                    values=values, rewards=mixed, present=present,
                    trained=present & self.trained_slots[None] & self._policy_rows, alive=alive,
                    overridden=stack_infos(infos, "overridden", np.zeros(N, bool)),
                    executed=executed_array(infos, buf.head_names), terminated=term, truncated=trunc, boot=boot)
            self._policy_rows = self._rows_of(nxt)
            self._track(mixed, parts, rewards, term, trunc, infos, present)
            done = term | trunc
            self.stack.push(nxt["actor"], done)
            obs = nxt
            self.env_steps += len(infos)
        self.obs = obs
        alive = alive_of(obs["actor"], obs["present"])
        buf.last_values = self.policy.value(self.stack.view(), obs["state"], alive)
        return {"rollout_s": time.time() - t0, "steps_per_s": cfg.ppo.rollout * len(term) / (time.time() - t0)}

    def _mix(self, rewards: dict) -> tuple[np.ndarray, dict]:
        """Each game's reward keys through its scene's mixer: ([E, 11] combined, {key: part})."""
        if len(self.mixers) == 1:
            return self.mixer(rewards, self.env_steps)
        mixed = np.zeros((len(self.scenes), N), np.float32)
        parts: dict[str, np.ndarray] = {}
        for scene, mixer in self.mixers.items():
            idx = [k for k, s in enumerate(self.scenes) if s == scene]
            if not idx:
                continue
            total, part = mixer({key: v[idx] for key, v in rewards.items()}, self.env_steps)
            mixed[idx] = total
            for key, v in part.items():
                parts.setdefault(key, np.zeros((len(self.scenes), N), np.float32))[idx] = v
        return mixed, parts

    def _track(self, mixed, parts, raw, term, trunc, infos, present):
        slot = np.argmax(present & self.trained_slots[None], axis=1)  # a trained player's view of team terms
        for k in range(len(infos)):
            self.ep_return[k] += mixed[k, slot[k]]
            p = self.ep_parts[k]
            for key, v in raw.items():
                p[key] = p.get(key, 0.0) + float(v[k, slot[k]])
            if "goal" in raw:
                g = float(raw["goal"][k, slot[k]])
                p["goals_for"] = p.get("goals_for", 0.0) + max(g, 0.0)
                p["goals_against"] = p.get("goals_against", 0.0) + max(-g, 0.0)
            self.ep_len[k] += 1
            if term[k] or trunc[k]:
                self.episodes.append({"return": float(self.ep_return[k]), "length": int(self.ep_len[k]),
                                      "outcome": infos[k].get("outcome"), "parts": dict(p),
                                      "terminated": bool(term[k]), "scene": self.scenes[k],
                                      "env_return": infos[k].get("episode_return")})
                self.ep_return[k], self.ep_parts[k], self.ep_len[k] = 0.0, {}, 0

    # --- training ------------------------------------------------------------------------------

    def train(self, updates: int | None = None, final: bool = True) -> list[dict]:
        """Run updates up to `updates` (default run.updates); `final` saves the
        checkpoint and the actor-only export at the end."""
        cfg = self.cfg
        if self.envs is None:
            self.start()
        total = updates if updates is not None else cfg.run.updates
        rows = []
        while self.update_i < total:
            if cfg.ppo.lr_decay:
                self.ppo.set_lr_fraction(1.0 - self.update_i / max(1, cfg.run.updates))
            if cfg.ppo.entropy_ball_updates > 0:
                self.ppo.set_entropy_ball_fraction(1.0 - self.update_i / cfg.ppo.entropy_ball_updates)
            self.actor.pass_eps = self.pass_eps()
            roll = self.collect()
            adv, ret = self.buf.gae(cfg.ppo.gamma, cfg.ppo.lam)
            t0 = time.time()
            stats = self.ppo.update(self.buf, adv, ret)
            self.update_i += 1
            row = {"update": self.update_i, "env_steps": self.env_steps, **roll,
                   "update_s": time.time() - t0, **stats, **self._episode_summary(),
                   "beta": self.mixer.beta(self.env_steps), "reward_keys": list(self.mixer.keys),
                   "scenario": "mix" if len(self.mixers) > 1 else cfg.env.scenario, "difficulty": cfg.env.difficulty,
                   "sampler": cfg.env.sampler, "stage": cfg.reward.stage,
                   "pass_explore": float(self.actor.pass_eps),
                   "overridden_share": float(self.buf.overridden[self.buf.present & self.buf.trained].mean())}
            if len(rows) == 0:   # this process's first update: what it runs on
                row["threads"] = dict(self.threads)
                if len(self.mixers) > 1:
                    row["scene_workers"] = {scene: self.scenes.count(scene) for scene in self.mixers}
                    row["scene_reward_keys"] = {scene: m.weights for scene, m in self.mixers.items()}
            if self.init_log and self.update_i == 1:
                row["init"] = list(self.init_log)
                if self._ball_head_before is not None:
                    row["reinit_ball_entropy_kickable"] = self._reinit_entropy()
                    print(f"init: ball-head entropy where kicks are allowed (first rollout, ln 8 = 2.079): "
                          f"before {row['reinit_ball_entropy_kickable']['before']:.3f}, "
                          f"after {row['reinit_ball_entropy_kickable']['after']:.3f}", flush=True)
            if cfg.run.eval_every and self.update_i % cfg.run.eval_every == 0:
                row["eval"] = self.evaluate()
            self.logger.log(row, self.env_steps)
            rows.append(row)
            if time.time() - self.last_ckpt > cfg.run.checkpoint_minutes * 60:
                self.save(self.folder / "checkpoint.pt")
                self.last_ckpt = time.time()
        if final:
            self.finish()
        return rows

    def finish(self) -> None:
        self.save(self.folder / "checkpoint.pt")
        self.export_actor(self.folder / "actor.pt")

    def _episode_summary(self) -> dict:
        eps, self.episodes = self.episodes, []
        out = self._summarise(eps)
        if len(self.mixers) > 1:   # a scenario_mix run: the same numbers per scene
            out["scenes"] = {scene: self._summarise([e for e in eps if e["scene"] == scene]) for scene in self.mixers}
        return out

    @staticmethod
    def _summarise(eps: list[dict]) -> dict:
        if not eps:
            return {"episodes": 0}
        out = {"episodes": len(eps), "episode_return": float(np.mean([e["return"] for e in eps])),
               "episode_length": float(np.mean([e["length"] for e in eps]))}
        keys = sorted({k for e in eps for k in e["parts"]})
        out["terms"] = {k: float(np.mean([e["parts"].get(k, 0.0) for e in eps])) for k in keys}
        if "goals_for" in keys:
            out["goal_rate"] = float(np.mean([e["parts"].get("goals_for", 0.0) > 0 for e in eps]))
            out["goal_diff"] = float(np.mean([e["parts"].get("goals_for", 0.0) - e["parts"].get("goals_against", 0.0)
                                              for e in eps]))
        outcomes = [e["outcome"] for e in eps if e["outcome"]]
        out["outcomes"] = {o: outcomes.count(o) / len(eps) for o in sorted(set(outcomes))}
        return out

    @torch.no_grad()
    def _reinit_entropy(self) -> dict:
        """Ball-head entropy over the last rollout's rows where a kick is allowed (present,
        trained), with the ball head as loaded (before reinit) and as now. Called after the first
        update, so "after" includes one update's change (small next to ln 8)."""
        buf = self.buf
        rows = buf.present & buf.trained & (buf.masks["ball"].sum(-1) > 1)
        if not rows.any():
            return {"before": float("nan"), "after": float("nan"), "rows": 0}
        x = torch.from_numpy(buf.actor[rows]).to(self.device)
        m = torch.from_numpy(buf.masks["ball"][rows]).to(self.device)
        head = self.actor.heads["ball"]
        now = {k: v.clone() for k, v in head.state_dict().items()}
        out = {}
        for name, weights in (("before", self._ball_head_before), ("after", now)):
            head.load_state_dict(weights)
            logits = self.actor(x)[0]["ball"].masked_fill(~m, -1e9)
            logp = torch.log_softmax(logits, -1)
            out[name] = float(-(logp.exp() * logp).sum(-1).mean())
        head.load_state_dict(now)
        out["rows"] = int(rows.sum())
        return out

    def pass_eps(self) -> float:
        """ppo.pass_explore at this update (linear fade over pass_explore_updates, if set)."""
        p = self.cfg.ppo
        if p.pass_explore_updates > 0:
            return p.pass_explore * max(0.0, 1.0 - self.update_i / p.pass_explore_updates)
        return p.pass_explore

    def evaluate(self) -> dict:
        from mappo.evaluate import by_scene, check_gate, evaluate
        cfg = self.cfg
        if self.eval_envs is None:
            self.eval_envs = make_eval_envs(cfg)
        eps, self.actor.pass_eps = self.actor.pass_eps, 0.0   # evaluate the policy itself
        try:
            out = {"stochastic": evaluate(self.policy, cfg, self.eval_envs, cfg.run.eval_episodes, greedy=False),
                   "greedy": evaluate(self.policy, cfg, self.eval_envs, cfg.run.eval_episodes, greedy=True)}
        finally:
            self.actor.pass_eps = eps
        gate = check_gate(cfg, by_scene(out["greedy"]))
        if gate is not None:   # the stage's gate, on the greedy evaluation
            out["gate"] = {"passed": gate[0], "line": gate[1]}
            print(f"update {self.update_i}: {gate[1]}", flush=True)
        return out

    # --- checkpoints ---------------------------------------------------------------------------

    def state_dict(self) -> dict:
        d = {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
             "value_norm": self.vn.state_dict(), "opt_actor": self.ppo.opt_actor.state_dict(),
             "opt_critic": self.ppo.opt_critic.state_dict(), "update": self.update_i,
             "env_steps": self.env_steps, "config": C.to_dict(self.cfg),
             "rng": {"numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                     "python": random.getstate()}}
        if self.cfg.env.mock and self.envs is not None:  # in-process: the games themselves can be saved
            d["env_state"] = pickle.dumps({"envs": self.envs, "obs": self.obs, "stack": self.stack,
                                           "ep": (self.ep_return, self.ep_parts, self.ep_len)})
        return d

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path: Path, restore_env: bool = True) -> None:
        d = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
        self.vn.load_state_dict(d["value_norm"])
        self.ppo.opt_actor.load_state_dict(d["opt_actor"])
        self.ppo.opt_critic.load_state_dict(d["opt_critic"])
        self.update_i, self.env_steps = d["update"], d["env_steps"]
        np.random.set_state(d["rng"]["numpy"])
        torch.set_rng_state(d["rng"]["torch"])
        random.setstate(d["rng"]["python"])
        if restore_env and "env_state" in d:
            if self.envs is None:
                self.start()
            s = pickle.loads(d["env_state"])
            self.envs.close()
            self.envs, self.obs, self.stack = s["envs"], s["obs"], s["stack"]
            self.ep_return, self.ep_parts, self.ep_len = s["ep"]

    def init_weights(self, path: Path) -> None:
        """Warm start from another run's checkpoint (e.g. 3v2_attack -> 3v3_attack): actor,
        critic and value norm only. The optimisers, update / step counters (so the reward
        fade and lr decay restart) and the config are this run's own. The model settings
        must match, or loading fails on the shapes."""
        d = torch.load(path, map_location=self.device, weights_only=False)
        self.init_log.append(f"init_from {path}")
        self.init_log += load_actor_state(self.actor, d["actor"])
        self.critic.load_state_dict(d["critic"])
        self.vn.load_state_dict(d["value_norm"])

    def export_actor(self, path: Path) -> None:
        """Actor only, for the manager phase (players frozen) and G's joint matches."""
        torch.save({"actor": self.actor.state_dict(), "model": C.to_dict(self.cfg)["model"],
                    "row": ROW, "update": self.update_i}, path)


def load_actor(path, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=False)
    actor = Actor(C.ModelCfg(**d["model"])).to(device)
    actor.load_state_dict(d["actor"])
    return actor
