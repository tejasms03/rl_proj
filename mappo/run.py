"""Train the outfield network with MAPPO.

    python -m mappo.run --preset 3v3_attack --seed 1
    python -m mappo.run --preset 3v3_attack --set run.updates=1          # M0 smoke run
    python -m mappo.run --preset mock                                     # PPO core check, no engine
    python -m mappo.run --preset 4v4_match --set env.n_envs=32 ppo.clip=0.1
    python -m mappo.run --resume runs/3v3_attack/<run>/checkpoint.pt

Run from the repo root in the grf env. Output: runs/<preset>/<date>_s<seed>/
with config.json, metrics.jsonl, TensorBoard events, checkpoint.pt, actor.pt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mappo import config as C
from mappo import presets


def build(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="3v3_attack", choices=sorted(presets.PRESETS))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE")
    p.add_argument("--resume", type=Path, help="continue from a checkpoint.pt (its config, plus --set)")
    p.add_argument("--print-config", action="store_true")
    a = p.parse_args(argv)
    if a.resume:
        import torch
        cfg = C.from_dict(torch.load(a.resume, map_location="cpu", weights_only=False)["config"])
    else:
        cfg = presets.get(a.preset)
    if a.seed is not None:
        cfg.env.seed = a.seed
    cfg = C.apply_overrides(cfg, a.set)
    return a, cfg


def main(argv=None) -> None:
    a, cfg = build(argv)
    if a.print_config:
        print(json.dumps(C.to_dict(cfg), indent=2))
        return
    from mappo.runner import Runner
    folder = a.resume.parent if a.resume else None
    runner = Runner(cfg, folder=folder)
    try:
        runner.start()
        if a.resume:
            runner.load(a.resume)
        print(f"run folder: {runner.folder}", flush=True)
        for _ in _train_verbose(runner):
            pass
        runner.finish()
        print(f"saved {runner.folder / 'checkpoint.pt'} and {runner.folder / 'actor.pt'}", flush=True)
    finally:
        runner.close()


def _train_verbose(runner):
    cfg = runner.cfg
    while runner.update_i < cfg.run.updates:
        row = runner.train(runner.update_i + 1, final=False)[-1]
        msg = (f"update {row['update']:5d}  steps {row['env_steps']:9d}  {row['steps_per_s']:7.0f} st/s  "
               f"ret {row.get('episode_return', float('nan')):7.3f}  goal {row.get('goal_rate', float('nan')):5.2f}  "
               f"kl {row['approx_kl']:.4f}  clip {row['clip_frac']:.3f}  ev {row['explained_variance']:.2f}")
        if "eval" in row:
            ev = row["eval"]["greedy"]
            msg += (f"  | eval goal {ev['goal_rate']:.2f} win {ev['win_rate']:.2f}"
                    f" touch {ev.get('touched_share', float('nan')):.2f} loose {ev.get('loose_share', float('nan')):.2f}"
                    f" chase {ev.get('chase_heading', float('nan')):+.2f}"
                    f" pass {ev.get('pass_share', float('nan')):.2f}"
                    f" passes {ev.get('passes', {}).get('attempted', float('nan')):.2f}/{ev.get('passes', {}).get('completed', float('nan')):.2f}"
                    f" missed {ev.get('missed_per_game', float('nan')):.2f}"
                    f" Hball {ev.get('entropy_ball_kickable', float('nan')):.2f}")
        print(msg, flush=True)
        yield row


if __name__ == "__main__":
    main()
