"""Speed tests for the 11 v 11 PPO fine-tune, and training time extrapolated from them
(plan F1c, 2026-12-06). Nothing learned is kept.

    python -m mappo.bench_ft                          # local: all parts
    python -m mappo.bench_ft --skip-e2e               # without the 3 trainer updates
    python -m mappo.bench_ft --device cuda --envs 1 2 4 8 16 32 --update-devices cpu cuda   # HPC node

Parts:
  1. engine   one OutfieldEnv in this process, run 7 acting greedily: env steps/s, split into the
              engine's own step, the observation build, the rest of env.step, and the policy
  2. scaling  VecEnv with n games, run 7 sampling as Runner.collect does: env steps/s vs n
  3. update   PPO.update on a synthetic buffer of rollout x n x 11 rows (11v11_ft settings, kl_ref
              on and off), per device: seconds per update vs n
  4. e2e      Runner on 11v11_ft for 3 critic-only updates (critic_warmup 3) in a scratch folder:
              measured seconds per update, the check on 2 + 3
  5. extrapolation  seconds per update = rollout x n / steps/s(n) + update(n); updates, env steps
              and matches per hour; wall time for 1 M, 5 M, 10 M env steps

Writes runs/bench/<host>_<date>.json and prints a table.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import socket
import time
from pathlib import Path

import numpy as np
import torch

from mappo import config as C
from mappo import presets
from mappo.buffer import Buffer
from mappo.distributions import HEADS, SIZES
from mappo.model import ROW, STATE_SIZE
from mappo.ppo import PPO
from mappo.runner import N, Policy, Runner, alive_of, make_envs

MATCH_STEPS = 3000
TARGETS = (1_000_000, 5_000_000, 10_000_000)


def _cfg(n_envs: int, out_dir: str) -> C.Config:
    cfg = presets.get("11v11_ft")
    cfg.env.n_envs = n_envs
    cfg.run.out_dir = out_dir
    cfg.run.tensorboard = False
    cfg.run.device = "cpu"
    return cfg


def bench_engine(cfg: C.Config, policy: Policy, steps: int) -> dict:
    """Part 1: one game in this process."""
    from outfield.env import OutfieldEnv
    env = OutfieldEnv(cfg.env.scenario, seed=123, ai_on_ball=cfg.env.ai_on_ball, sampler=None,
                      config=dict(cfg.env.config), set_pieces_ai=cfg.env.set_pieces_ai,
                      strict_kick_mask=cfg.env.strict_kick_mask, mask_rules=tuple(cfg.env.mask_rules))
    t = {"engine": 0.0, "observe": 0.0, "policy": 0.0, "env_step": 0.0}
    try:
        obs = env.reset()
        inner_step, inner_obs = env._env.step, env._observe

        def timed(key, fn):
            def wrap(*a, **k):
                t0 = time.perf_counter()
                out = fn(*a, **k)
                t[key] += time.perf_counter() - t0
                return out
            return wrap
        env._env.step = timed("engine", inner_step)
        env._observe = timed("observe", inner_obs)
        for _ in range(steps):
            t0 = time.perf_counter()
            x = obs["actor"][None]
            present = obs["present"][None]
            acts, _, _ = policy.act(x, obs["state"][None], {h: m[None] for h, m in obs["masks"].items()},
                                    present, alive_of(x, present), greedy=True)
            t1 = time.perf_counter()
            t["policy"] += t1 - t0
            obs, _, term, trunc, _ = env.step({h: a[0] for h, a in acts.items()})
            t["env_step"] += time.perf_counter() - t1
            if term or trunc:
                obs = env.reset()
    finally:
        env.close()
    total = t["policy"] + t["env_step"]
    return {"steps": steps, "steps_per_s": steps / total,
            "ms_per_step": {"engine": 1e3 * t["engine"] / steps, "observe": 1e3 * t["observe"] / steps,
                            "env_other": 1e3 * (t["env_step"] - t["engine"] - t["observe"]) / steps,
                            "policy": 1e3 * t["policy"] / steps}}


def bench_scaling(cfg: C.Config, policy: Policy, ns: list[int], steps: int) -> dict:
    """Part 2: n games in VecEnv workers, sampled actions as in Runner.collect."""
    out = {}
    for n in ns:
        envs = make_envs(cfg, n, [cfg.env.seed * 1000 + k for k in range(n)])
        try:
            obs = envs.reset()
            for _ in range(5):   # warm the workers up
                acts, _, _ = policy.act(obs["actor"], obs["state"], obs["masks"], obs["present"],
                                        alive_of(obs["actor"], obs["present"]))
                obs, *_ = envs.step(acts)
            t0 = time.perf_counter()
            for _ in range(steps):
                acts, _, _ = policy.act(obs["actor"], obs["state"], obs["masks"], obs["present"],
                                        alive_of(obs["actor"], obs["present"]))
                obs, *_ = envs.step(acts)
            dt_s = time.perf_counter() - t0
        finally:
            envs.close()
        out[n] = {"steps_per_s": n * steps / dt_s, "per_game_steps_per_s": steps / dt_s}
        print(f"  scaling n={n:3d}: {out[n]['steps_per_s']:7.0f} env steps/s "
              f"({out[n]['per_game_steps_per_s']:.0f} per game)", flush=True)
    return out


def _synthetic_buffer(T: int, E: int, rng) -> Buffer:
    buf = Buffer(T, E, ROW, STATE_SIZE, {h: SIZES[h] for h in HEADS})
    buf.actor[:] = rng.standard_normal(buf.actor.shape).astype(np.float32) * 0.1
    buf.state[:] = rng.standard_normal(buf.state.shape).astype(np.float32) * 0.1
    for h in HEADS:
        buf.masks[h][:] = True
        buf.actions[h][:] = rng.integers(0, SIZES[h], buf.actions[h].shape)
    buf.actions["power"][:] = 0.5
    buf.logp[:] = -1.0
    buf.values[:] = rng.standard_normal(buf.values.shape).astype(np.float32)
    buf.rewards[:] = rng.standard_normal(buf.rewards.shape).astype(np.float32) * 0.01
    buf.present[:] = True
    buf.trained[:] = True
    buf.trained[..., 0] = False
    buf.alive[:] = True
    buf.t = T
    return buf


def bench_update(cfg: C.Config, runner: Runner, ns: list[int], devices: list[str]) -> dict:
    """Part 3: one PPO.update on rollout x n x 11 synthetic rows, per device, kl_ref on / off."""
    out = {}
    rng = np.random.default_rng(0)
    for dev_name in devices:
        dev = torch.device(dev_name)
        out[dev_name] = {}
        for n in ns:
            buf = _synthetic_buffer(cfg.ppo.rollout, n, rng)
            adv, ret = buf.gae(cfg.ppo.gamma, cfg.ppo.lam)
            row = {}
            try:
                _update_times(cfg, runner, buf, adv, ret, dev, row)
            except Exception as err:   # noqa: BLE001  e.g. an op the device lacks
                print(f"  update {dev_name} n={n}: failed ({type(err).__name__}: {err})", flush=True)
                out.pop(dev_name)
                break
            out[dev_name][n] = row
            print(f"  update {dev_name} n={n:3d}: {row['kl_ref_on']:.1f} s (kl_ref on), "
                  f"{row['kl_ref_off']:.1f} s (off)", flush=True)
    return out


def _update_times(cfg, runner, buf, adv, ret, dev, row) -> None:
    """Seconds for one PPO.update (after one untimed warm-up update) with kl_ref on and off."""
    import copy
    for kl_on in (True, False):
        actor = copy.deepcopy(runner.actor).to(dev)
        critic = copy.deepcopy(runner.critic).to(dev)
        vn = copy.deepcopy(runner.vn).to(dev)
        ppo = PPO(actor, critic, vn, cfg.ppo, dev)
        if kl_on:
            ppo.ref_actor = copy.deepcopy(runner.actor).to(dev).eval()
        ppo.update(buf, adv, ret)          # warm-up (allocations, kernels)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        ppo.update(buf, adv, ret)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elif dev.type == "mps":
            torch.mps.synchronize()
        row["kl_ref_on" if kl_on else "kl_ref_off"] = time.perf_counter() - t0


def bench_e2e(n: int, out_dir: str, device: str = "cpu") -> dict:
    """Part 4: the real trainer, 3 critic-only updates (the actor is not stepped), not kept."""
    cfg = _cfg(n, out_dir)
    cfg.ppo.critic_warmup = 3
    cfg.run.save_every = 0
    cfg.run.checkpoint_minutes = 1e9
    cfg.run.name = f"e2e_n{n}_{device}"
    cfg.run.device = device
    r = Runner(cfg)
    try:
        t0 = time.perf_counter()
        rows = r.train(3, final=False)
        total = time.perf_counter() - t0
    finally:
        r.close()
    return {"n_envs": n, "device": device, "seconds_per_update": total / 3,
            "rollout_s": [row["rollout_s"] for row in rows], "update_s": [row["update_s"] for row in rows],
            "steps_per_s": [row["steps_per_s"] for row in rows],
            "overridden_share": [row["overridden_share"] for row in rows]}


def extrapolate(scaling: dict, update: dict, rollout: int) -> list[dict]:
    rows = []
    for dev, per_n in update.items():
        for n, u in per_n.items():
            if n not in scaling:
                continue
            collect_s = rollout * n / scaling[n]["steps_per_s"]
            per_update = collect_s + u["kl_ref_on"]
            steps_h = 3600 / per_update * rollout * n
            rows.append({"device": dev, "n_envs": n, "collect_s": collect_s, "update_s": u["kl_ref_on"],
                         "seconds_per_update": per_update, "updates_per_h": 3600 / per_update,
                         "env_steps_per_h": steps_h, "matches_per_h": steps_h / MATCH_STEPS,
                         "hours_for": {f"{t // 1_000_000}M": t / steps_h for t in TARGETS},
                         "collect_share": collect_s / per_update})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, nargs="+", default=[1, 2, 4, 6, 8, 10])
    ap.add_argument("--update-devices", nargs="+", default=None,
                    help="default: cpu, plus mps or cuda when available")
    ap.add_argument("--engine-steps", type=int, default=1000)
    ap.add_argument("--scaling-steps", type=int, default=400)
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--e2e-envs", type=int, default=None, help="default: the fastest n in part 2")
    ap.add_argument("--e2e-devices", nargs="+", default=["cpu"])
    ap.add_argument("--out", default="runs/bench")
    args = ap.parse_args()

    devices = args.update_devices
    if devices is None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + \
                  (["mps"] if torch.backends.mps.is_available() else [])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _cfg(max(args.envs), str(out_dir / "scratch"))
    runner = Runner(cfg)               # loads run 7's actor; its envs are never started
    policy = Policy(runner.actor, runner.critic, runner.vn, runner.device)
    host = {"host": socket.gethostname(), "platform": platform.platform(), "processor": platform.processor(),
            "cpus": __import__("os").cpu_count(), "torch": torch.__version__, "devices": devices}
    print(f"host: {host}", flush=True)
    report = {"host": host, "date": dt.datetime.now().isoformat(timespec="seconds"),
              "preset": "11v11_ft", "rollout": cfg.ppo.rollout,
              "ppo": {"epochs": cfg.ppo.epochs, "minibatches": cfg.ppo.minibatches}}

    print("1. engine (one game, this process)", flush=True)
    report["engine"] = bench_engine(cfg, policy, args.engine_steps)
    e = report["engine"]
    print(f"  {e['steps_per_s']:.0f} steps/s; ms per step: " +
          ", ".join(f"{k} {v:.2f}" for k, v in e["ms_per_step"].items()), flush=True)
    print("2. scaling (VecEnv workers)", flush=True)
    report["scaling"] = bench_scaling(cfg, policy, args.envs, args.scaling_steps)
    print("3. update cost (synthetic buffer)", flush=True)
    report["update"] = bench_update(cfg, runner, args.envs, devices)
    if not args.skip_e2e:
        best = args.e2e_envs or max(report["scaling"], key=lambda n: report["scaling"][n]["steps_per_s"])
        report["e2e"] = []
        for dev in args.e2e_devices:
            print(f"4. end to end: 3 critic-only updates at n={best} on {dev}", flush=True)
            r = bench_e2e(best, str(out_dir / "scratch"), dev)
            report["e2e"].append(r)
            print(f"  {r['seconds_per_update']:.1f} s per update (rollout "
                  + ", ".join(f"{x:.1f}" for x in r["rollout_s"]) + " s; update "
                  + ", ".join(f"{x:.1f}" for x in r["update_s"]) + " s); overridden share "
                  + ", ".join(f"{x:.3f}" for x in r["overridden_share"]), flush=True)
    report["extrapolation"] = extrapolate(report["scaling"], report["update"], cfg.ppo.rollout)

    print("\n5. extrapolation (kl_ref on)")
    print(f"{'device':6} {'n':>3} {'collect s':>9} {'update s':>8} {'s/upd':>6} {'upd/h':>6} "
          f"{'M steps/h':>9} {'matches/h':>9} {'h 1M':>5} {'h 5M':>5} {'h 10M':>6}")
    for r in report["extrapolation"]:
        h = r["hours_for"]
        print(f"{r['device']:6} {r['n_envs']:3d} {r['collect_s']:9.1f} {r['update_s']:8.1f} "
              f"{r['seconds_per_update']:6.1f} {r['updates_per_h']:6.0f} {r['env_steps_per_h'] / 1e6:9.2f} "
              f"{r['matches_per_h']:9.0f} {h['1M']:5.1f} {h['5M']:5.1f} {h['10M']:6.1f}")
    path = out_dir / f"{host['host'].split('.')[0]}_{dt.date.today().isoformat()}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
