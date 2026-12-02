"""The training loop, logging and checkpoints.

    trainer = Trainer(runner, {"outfield": PPO(policy, cfg)}, run_dir="runs/outfield_v1")
    trainer.train(total_steps=5_000_000)

Every update it logs one line to run_dir/log.jsonl (and to W&B if `wandb` is
installed and wandb_project is given) and every `save_every` updates writes
run_dir/checkpoints/<update>.pt plus <group>_latest.pt with just the network's
weights (what Bernard loads for clips). Trainer.resume(path) continues a run.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch


def _summary(stats: dict) -> dict:
    out = {}
    for k, v in stats.items():
        if k.startswith("outcome/"):
            out[k] = float(len(v))
        elif k.endswith("_count"):  # events: total per update
            out[k] = float(np.sum(v))
        elif v:
            out[k] = float(np.mean(v))
    return out


class Trainer:
    def __init__(self, runner, algos: dict, run_dir: str | Path, save_every: int = 20,
                 wandb_project: str | None = None, wandb_config: dict | None = None):
        self.runner, self.algos = runner, algos
        self.run_dir = Path(run_dir)
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.save_every = save_every
        self.log_path = self.run_dir / "log.jsonl"
        self.update = 0
        self.wandb = None
        if wandb_project:
            try:
                import wandb
                self.wandb = wandb.init(project=wandb_project, config=wandb_config or {},
                                        dir=str(self.run_dir))
            except ImportError:
                print("wandb is not installed; logging to log.jsonl only")

    def log(self, row: dict):
        with self.log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if self.wandb is not None:
            self.wandb.log(row, step=row["env_steps"])

    def save(self):
        groups = {g.name: g for g in self.runner.groups}
        state = {"update": self.update, "env_steps": self.runner.total_steps,
                 "policies": {n: groups[n].policy.state_dict() for n in groups},
                 "algos": {n: a.state_dict() for n, a in self.algos.items()}}
        torch.save(state, self.run_dir / "checkpoints" / f"{self.update:06d}.pt")
        for name, g in groups.items():
            net = getattr(g.policy, "net", g.policy)  # TupleNet: save the wrapped net itself
            torch.save(net.state_dict(), self.run_dir / "checkpoints" / f"{name}_latest.pt")

    def resume(self, path: str | Path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        groups = {g.name: g for g in self.runner.groups}
        for n, sd in state["policies"].items():
            groups[n].policy.load_state_dict(sd)
        for n, sd in state["algos"].items():
            self.algos[n].load_state_dict(sd)
        self.update = state["update"]
        self.runner.total_steps = state["env_steps"]

    def train(self, total_steps: int, print_every: int = 1):
        t0 = time.time()
        while self.runner.total_steps < total_steps:
            buffers, last_values, stats = self.runner.collect()
            row = {"update": self.update + 1, "env_steps": self.runner.total_steps}
            row.update(_summary(stats))
            for g in {k.split("/")[0] for k in row if k.endswith("/shot_save_count") or k.endswith("/shot_goal_count")}:
                s, gl = row.get(f"{g}/shot_save_count", 0.0), row.get(f"{g}/shot_goal_count", 0.0)
                if s + gl:
                    row[f"{g}/save_pct"] = 100.0 * s / (s + gl)
            for name, algo in self.algos.items():
                buf = buffers[name]
                buf.compute(last_values[name], algo.cfg.gamma, algo.cfg.gae_lambda)
                for k, v in algo.update(buf).items():
                    row[f"{name}/{k}"] = v
            self.update += 1
            row["steps_per_s"] = self.runner.total_steps / max(time.time() - t0, 1e-9)
            self.log(row)
            if print_every and self.update % print_every == 0:
                keys = [k for k in row if k.endswith("episode_return") or k.endswith("duty_ok")
                        or k.endswith("save_pct")]
                shown = "  ".join(f"{k}={row[k]:.3f}" for k in keys)
                print(f"update {self.update:5d}  steps {self.runner.total_steps:9d}  {shown}", flush=True)
            if self.save_every and self.update % self.save_every == 0:
                self.save()
        self.save()
        return self.update
