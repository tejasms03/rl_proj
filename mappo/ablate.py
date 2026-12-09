"""Ablation grid (docs/mappo_plan.md §8 M6): one command runs every combination,
one run after another, then writes a results table from the runs' metrics.jsonl.

    python -m mappo.ablate --preset 3v3_attack --seeds 1 2 \\
        --grid ppo.value_norm=True,False model.critic_input=ep,as,fp model.stack_frames=1,4
    python -m mappo.ablate --table runs/ablate/3v3_attack     # table only, from finished runs

Results: <out>/results.md, one row per run: the settings, then the mean of the
last 10 logged values of episode return, goal rate and the greedy evaluation.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def grid(items: list[str]) -> list[list[str]]:
    axes = []
    for item in items:
        key, values = item.split("=", 1)
        axes.append([f"{key}={v}" for v in values.split(",")])
    return [list(c) for c in itertools.product(*axes)] if axes else [[]]


def summarise(folder: Path) -> list[dict]:
    rows = []
    for metrics in sorted(folder.glob("*/metrics.jsonl")):
        lines = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
        if not lines:
            continue
        cfg = json.loads((metrics.parent / "config.json").read_text())
        tail = lines[-10:]
        evals = [r["eval"]["greedy"] for r in lines if "eval" in r][-3:]

        def mean(key, src):
            vals = [r[key] for r in src if key in r and r[key] is not None]
            return float(np.mean(vals)) if vals else float("nan")
        rows.append({"run": metrics.parent.name, "settings": (metrics.parent / "settings.txt").read_text().strip()
                     if (metrics.parent / "settings.txt").exists() else "", "seed": cfg["env"]["seed"],
                     "updates": lines[-1]["update"], "env_steps": lines[-1]["env_steps"],
                     "return": mean("episode_return", tail), "goal_rate": mean("goal_rate", tail),
                     "eval_goal": mean("goal_rate", evals), "eval_win": mean("win_rate", evals),
                     "steps_per_s": mean("steps_per_s", tail)})
    return rows


def table(rows: list[dict]) -> str:
    cols = ["settings", "seed", "updates", "env_steps", "return", "goal_rate", "eval_goal", "eval_win", "steps_per_s"]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="3v3_attack")
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--grid", nargs="*", default=[], metavar="SECTION.KEY=V1,V2")
    p.add_argument("--set", nargs="*", default=[], help="fixed overrides for every run")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--table", type=Path, help="only write the table for this folder")
    a = p.parse_args()
    if a.table:
        text = table(summarise(a.table))
        (a.table / "results.md").write_text(text + "\n")
        print(text)
        return
    out = a.out or Path("runs/ablate") / a.preset
    for combo in grid(a.grid):
        for seed in a.seeds:
            name = "_".join(c.replace("=", "-").replace(".", "-") for c in combo) or "base"
            name = f"{name}_s{seed}"
            folder = out / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "settings.txt").write_text(" ".join(combo) + "\n")
            cmd = [sys.executable, "-m", "mappo.run", "--preset", a.preset, "--seed", str(seed), "--set",
                   *a.set, *combo, f"run.out_dir={out.parent}", f"run.name={name}"]
            # The run folder is <out_dir>/<preset>/<name>: point out_dir at out's parent.
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
    text = table(summarise(out))
    (out / "results.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
