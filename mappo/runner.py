"""The training loop: rollouts over VecEnv, GAE, PPO updates, logging,
evaluation and checkpoints (docs/mappo_plan.md §5.4, §5.7).

All games run in VecEnv workers; the trainer process never creates an engine
(one engine setting per process, CONTEXT §7.7; bug F1). Training game k uses
seed env.seed * 1000 + k; evaluation seeds start at run.eval_seed (bug F2).
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch

from mappo import config as C
from mappo.buffer import Buffer
from mappo.distributions import HEADS, SIZES, ActionDist
from mappo.model import ROW, SELF_ACTIVE, STATE_SIZE, Actor, Critic
from mappo.ppo import PPO
from mappo.rewards_mix import RewardMixer
from mappo.valuenorm import Identity, ValueNorm

N = 11
HEAD_NAMES = HEADS + ("power",)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_envs(cfg: C.Config, n: int, seeds: list[int]):
    if cfg.env.mock:
        from mappo.mock_env import MockVecEnv
        return MockVecEnv(n, cfg.env.mock_agents, seeds=seeds)
    from outfield.env.vec import VecEnv
    engine = {**cfg.env.config}
    if cfg.env.scenario.startswith("ss_"):
        engine.setdefault("ss_difficulty", cfg.env.difficulty)
    scenarios = [cfg.env.scenarios[k % len(cfg.env.scenarios)] for k in range(n)] if cfg.env.scenarios else None
    return VecEnv(n, scenario=cfg.env.scenario, seeds=seeds, scenarios=scenarios, ai_on_ball=cfg.env.ai_on_ball,
                  fetch_first_touch=cfg.env.fetch_first_touch,
                  keeper=cfg.env.keeper, sampler="default" if cfg.env.sampler else None, config=engine,
                  reseed=cfg.env.reseed, strict_kick_mask=cfg.env.strict_kick_mask,
                  set_pieces_ai=cfg.env.set_pieces_ai, mask_rules=tuple(cfg.env.mask_rules))


def stack_infos(infos: list[dict], key: str, default) -> np.ndarray:
    return np.stack([np.asarray(i.get(key, default)) for i in infos])


def executed_array(infos: list[dict]) -> np.ndarray:
    """[E, 11, 5] bool from infos[k]["executed"] ({head: bool[11]}); ones if absent."""
    out = np.ones((len(infos), N, 5), bool)
    for k, info in enumerate(infos):
        ex = info.get("executed")
        if ex is not None:
            for j, h in enumerate(HEAD_NAMES):
                out[k, :, j] = ex[h]
    return out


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
        xt = torch.from_numpy(x.reshape(e * N, -1)[idx]).to(d)
        mt = {h: torch.from_numpy(masks[h].reshape(e * N, -1)[idx]).to(d) for h in HEADS}
        logits, a, b = self.actor(xt)
        dist = ActionDist(logits, mt, a, b)
        acts = dist.mode() if greedy else dist.sample()
        logp = dist.head_log_probs(acts)
        st = torch.from_numpy(np.repeat(state, N, axis=0)[idx]).to(d)
        slot = torch.from_numpy(np.tile(np.arange(N), e)[idx]).to(d)
        al = torch.from_numpy(alive.reshape(-1)[idx]).to(d)
        v = self.vn.denormalize(self.critic(st, xt[:, -ROW:], slot, al))
        if self.debug:
            for h in HEADS:
                legal = mt[h].gather(-1, acts[h].unsqueeze(-1)).squeeze(-1)
                assert bool(legal.all()), f"illegal {h} choice sampled (bug A3)"
            assert torch.isfinite(logp).all() and torch.isfinite(v).all(), "non-finite network output"
        out = {}
        for h in HEAD_NAMES:
            full = np.zeros(e * N, np.float32 if h == "power" else np.int64)
            full[idx] = acts[h].cpu().numpy()
            out[h] = full.reshape(e, N)
        lp = np.zeros((e * N, 5), np.float32)
        lp[idx] = logp.cpu().numpy()
        vals = np.zeros(e * N, np.float32)
        vals[idx] = v.cpu().numpy()
        return out, lp.reshape(e, N, 5), vals.reshape(e, N)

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
        self.actor = Actor(cfg.model).to(self.device)
        self.critic = Critic(cfg.model).to(self.device)
        self.vn = (ValueNorm() if cfg.ppo.value_norm else Identity()).to(self.device)
        self.ppo = PPO(self.actor, self.critic, self.vn, cfg.ppo, self.device)
        self.policy = Policy(self.actor, self.critic, self.vn, self.device, cfg.model.compact, cfg.run.debug)
        self.mixer = RewardMixer(cfg.reward, cfg.env.scenario)
        from outfield.env.rewards import POTENTIAL_KEYS
        potential = set(POTENTIAL_KEYS) & set(self.mixer.keys)
        shaping_gamma = float(cfg.env.config.get("shaping_gamma", 0.99))   # rewards.CHASE_GAMMA
        if potential and not cfg.env.mock and abs(shaping_gamma - cfg.ppo.gamma) > 1e-9:
            raise ValueError(f"{sorted(potential)} are potential-based: env.config.shaping_gamma "
                             f"({shaping_gamma}) must equal ppo.gamma ({cfg.ppo.gamma})")
        if cfg.run.init_from:
            self.init_weights(Path(cfg.run.init_from))
        self.apply_head_priors(cfg.run.head_priors)
        if cfg.ppo.kl_ref > 0:   # anchor: the actor as it starts (the warm-started copy)
            ref = copy.deepcopy(self.actor).eval()
            for prm in ref.parameters():
                prm.requires_grad_(False)
            self.ppo.ref_actor = ref
        if cfg.env.keeper != "agent" and cfg.ppo.train_keeper:
            raise ValueError("ppo.train_keeper needs env.keeper='agent'")
        self.update_i, self.env_steps = 0, 0
        self.actor_released = False   # critic warm-up over (stays over once reached)
        self.ev_recent: list[float] = []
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
        sc = cfg.env.scenarios
        self.scenes = [sc[k % len(sc)] if sc else cfg.env.scenario for k in range(E)]
        self.obs = self.envs.reset()
        self.stack = FrameStack(max(1, cfg.model.stack_frames), self.obs["actor"])
        mask_sizes = {h: SIZES[h] for h in HEADS}
        self.buf = Buffer(cfg.ppo.rollout, E, ROW * self.stack.k, STATE_SIZE, mask_sizes)
        self.trained_slots = np.zeros(N, bool)
        self.trained_slots[1:] = True
        self.trained_slots[0] = cfg.ppo.train_keeper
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
            mixed, parts = self.mixer(rewards, self.env_steps)
            mixed = mixed * present
            boot = np.zeros((len(infos), N), np.float32)
            for k in np.nonzero(trunc)[0]:
                final = infos[k]["final_obs"]
                xf = self.stack.with_last(k, final["actor"])[None]
                af = alive_of(final["actor"][None], final["present"][None])
                boot[k] = self.policy.value(xf, final["state"][None], af)[0]
            buf.add(actor=x, state=obs["state"], masks=obs["masks"], actions=acts, logp=logp,
                    values=values, rewards=mixed, present=present,
                    trained=present & self.trained_slots[None], alive=alive,
                    overridden=stack_infos(infos, "overridden", np.zeros(N, bool)),
                    executed=executed_array(infos), terminated=term, truncated=trunc, boot=boot)
            self._track(mixed, parts, rewards, term, trunc, infos, present)
            done = term | trunc
            self.stack.push(nxt["actor"], done)
            obs = nxt
            self.env_steps += len(infos)
        self.obs = obs
        alive = alive_of(obs["actor"], obs["present"])
        buf.last_values = self.policy.value(self.stack.view(), obs["state"], alive)
        return {"rollout_s": time.time() - t0, "steps_per_s": cfg.ppo.rollout * len(term) / (time.time() - t0)}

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
                                      "terminated": bool(term[k]),
                                      "env_return": infos[k].get("episode_return"),
                                      "zero_sum": (infos[k].get("ball_stats") or {}).get("zero_sum"),
                                      "rules": (infos[k].get("ball_stats") or {}).get("rules"),
                                      "scene": self.scenes[k] if hasattr(self, "scenes") else None})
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
            roll = self.collect()
            adv, ret = self.buf.gae(cfg.ppo.gamma, cfg.ppo.lam)
            t0 = time.time()
            frozen = self._actor_frozen()
            stats = self.ppo.update(self.buf, adv, ret, actor_frozen=frozen)
            self.update_i += 1
            ev = stats.get("explained_variance", float("nan"))
            self.ev_recent = (self.ev_recent + [ev if np.isfinite(ev) else 0.0])[-10:]
            row = {"update": self.update_i, "env_steps": self.env_steps, **roll,
                   "update_s": time.time() - t0, "warmup": frozen, **stats, **self._episode_summary(),
                   "beta": self.mixer.beta(self.env_steps), "reward_keys": list(self.mixer.keys),
                   "scenario": cfg.env.scenario, "difficulty": cfg.env.difficulty,
                   "sampler": cfg.env.sampler, "stage": cfg.reward.stage,
                   "overridden_share": float(self.buf.overridden[self.buf.present & self.buf.trained].mean())}
            if cfg.run.eval_every and self.update_i % cfg.run.eval_every == 0:
                row["eval"] = self.evaluate()
            self.logger.log(row, self.env_steps)
            rows.append(row)
            if cfg.run.save_every and self.update_i % cfg.run.save_every == 0:
                self.save(self.folder / f"checkpoint_u{self.update_i}.pt")
            if time.time() - self.last_ckpt > cfg.run.checkpoint_minutes * 60:
                self.save(self.folder / "checkpoint.pt")
                self.last_ckpt = time.time()
        if final:
            self.finish()
        return rows

    def _actor_frozen(self) -> bool:
        """Critic warm-up: frozen for the first critic_warmup updates; with critic_warmup_ev > 0
        also until the last 10 updates' mean explained variance reaches it, at most until
        critic_warmup_max. Once released, never frozen again."""
        p = self.cfg.ppo
        if self.actor_released:
            return False
        frozen = self.update_i < p.critic_warmup
        if not frozen and p.critic_warmup_ev > 0 and self.update_i < p.critic_warmup_max:
            frozen = len(self.ev_recent) < 10 or float(np.mean(self.ev_recent)) < p.critic_warmup_ev
        if not frozen:
            self.actor_released = True
            print(f"actor released at update {self.update_i} (explained variance, last 10: "
                  f"{np.mean(self.ev_recent) if self.ev_recent else float('nan'):.2f})", flush=True)
        return frozen

    def finish(self) -> None:
        self.save(self.folder / "checkpoint.pt")
        self.export_actor(self.folder / "actor.pt")

    def _episode_summary(self) -> dict:
        eps, self.episodes = self.episodes, []
        out = self._summarise(eps)
        scenes = sorted({e.get("scene") for e in eps if e.get("scene")})
        if len(set(self.cfg.env.scenarios)) > 1 and eps:   # mixed games: each scene on its own too
            out["by_scene"] = {sc: self._summarise([e for e in eps if e.get("scene") == sc]) for sc in scenes}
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
        zs = [e["zero_sum"] for e in eps if e.get("zero_sum")]
        if zs:   # per episode: holding steps, passes, grouped / off-pitch player-steps, us and them
            out["zero_sum"] = {k: float(np.mean([z[k] for z in zs])) for k in zs[0]}
        rl = [e["rules"] for e in eps if e.get("rules")]
        if rl:   # per episode: player-steps each mask rule restricted
            out["rules"] = {k: float(np.mean([r[k] for r in rl])) for k in rl[0]}
        outcomes = [e["outcome"] for e in eps if e["outcome"]]
        out["outcomes"] = {o: outcomes.count(o) / len(eps) for o in sorted(set(outcomes))}
        return out

    def evaluate(self) -> dict:
        from mappo.evaluate import evaluate
        cfg = self.cfg
        if self.eval_envs is None:
            n = max(1, cfg.run.eval_envs)
            self.eval_envs = make_envs(cfg, n, [cfg.run.eval_seed + k for k in range(n)])
        return {"stochastic": evaluate(self.policy, cfg, self.eval_envs, cfg.run.eval_episodes, greedy=False),
                "greedy": evaluate(self.policy, cfg, self.eval_envs, cfg.run.eval_episodes, greedy=True)}

    # --- checkpoints ---------------------------------------------------------------------------

    def state_dict(self) -> dict:
        d = {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
             "value_norm": self.vn.state_dict(), "opt_actor": self.ppo.opt_actor.state_dict(),
             "opt_critic": self.ppo.opt_critic.state_dict(), "update": self.update_i,
             "env_steps": self.env_steps, "config": C.to_dict(self.cfg),
             "actor_released": self.actor_released, "ev_recent": list(self.ev_recent),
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
        self.actor_released = d.get("actor_released", self.update_i >= self.cfg.ppo.critic_warmup)
        self.ev_recent = list(d.get("ev_recent", []))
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
        critic and value norm (those in run.init_parts; the rest stay fresh). The optimisers, update / step counters (so the reward
        fade and lr decay restart) and the config are this run's own. The model settings
        must match, or loading fails on the shapes."""
        d = torch.load(path, map_location=self.device, weights_only=False)
        parts = set(self.cfg.run.init_parts)
        unknown = parts - {"actor", "critic", "value_norm"}
        if unknown:
            raise ValueError(f"run.init_parts: unknown {sorted(unknown)}")
        if "actor" in parts:
            self.actor.load_state_dict(d["actor"])
        if "critic" in parts:
            self.critic.load_state_dict(d["critic"])
        if "value_norm" in parts:
            self.vn.load_state_dict(d["value_norm"])

    def apply_head_priors(self, priors: dict) -> None:
        """Re-initialise the named actor heads' output layers so they start at the given
        probabilities, whatever the state: weights orthogonal x 0.01 (as a fresh head), bias =
        log p. For a head the warm start saturated (2026-12-07: run 7's defend head had
        P(none) > 0.998 everywhere, so PPO never sampled anything else). A resumed run's
        load() overwrites this with its saved weights."""
        from mappo.model import init_layer
        for head, p in (priors or {}).items():
            if head not in SIZES:
                raise ValueError(f"run.head_priors: unknown head {head!r}")
            p = torch.as_tensor(p, dtype=torch.float32)
            if p.shape != (SIZES[head],) or (p <= 0).any():
                raise ValueError(f"run.head_priors[{head!r}]: need {SIZES[head]} positive probabilities")
            layer = self.actor.heads[head]
            with torch.no_grad():
                init_layer(layer, 0.01)
                layer.bias.copy_(torch.log(p / p.sum()).to(layer.bias.device))

    def export_actor(self, path: Path) -> None:
        """Actor only, for the manager phase (players frozen) and G's joint matches."""
        torch.save({"actor": self.actor.state_dict(), "model": C.to_dict(self.cfg)["model"],
                    "row": ROW, "update": self.update_i}, path)


def load_actor(path, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=False)
    actor = Actor(C.ModelCfg(**d["model"])).to(device)
    actor.load_state_dict(d["actor"])
    return actor
