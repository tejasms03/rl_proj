"""Compare keepers on save percentage (and goals conceded) in drills or full matches.

    PYTHONPATH=. python -m ppo.examples.eval_keeper --scenario 11_vs_11_stochastic \\
        --keepers builtin random models/keeper_v3.pt --episodes 5 --seeds 100 200

Each keeper plays the same episodes (same seeds). Our outfield is the game's AI
(ai_slots 1-10). A KeeperNet checkpoint samples its choices, as in training
(--greedy takes the top choice). Every keeper x seed runs in its own process
(one game engine per process), --jobs at a time.

Save % = saves / shots on target; shots on target = saves + goals
(ppo/keeper_stats.py says what counts as each). Claims = times the keeper
takes the ball when the opponent (or nobody) had it last (a catch, or sweeping up a through
ball or cross): the measure for drills where few shots reach the goal.
"""

from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def play(scenario: str, keeper: str, episodes: int, seed: int, greedy: bool, config: dict | None = None) -> dict:
    import numpy as np
    import torch

    from grf_tools.keeper import check_shot_position
    from outfield.env import OutfieldEnv
    from outfield.env.scenarios import is_full_match
    from ppo.keeper_stats import SaveTracker

    pol = None
    if keeper not in ("builtin", "random"):
        from grf_tools.keeper import KeeperNet
        from ppo import TupleNet
        net = KeeperNet()
        net.load_state_dict(torch.load(keeper, map_location="cpu"))
        pol = TupleNet(net)
    from ppo import act
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    base = OutfieldEnv(scenario, seed=seed, keeper="builtin" if keeper == "builtin" else "agent",
                       ai_slots=range(1, 11) if is_full_match(scenario) else (),  # drills: defenders stand still
                       sampler=None, keeper_check=check_shot_position,
                       config=config)
    from grf_tools.keeper_drills import CrossLaunchHook, needs_launch
    from ppo.vec import HookedEnv
    env = HookedEnv(base, [CrossLaunchHook()]) if needs_launch(scenario) else base  # the cross drill's launch
    tracker, counts, episodes_done = SaveTracker(), collections.Counter(), 0
    try:
        for ep in range(episodes):
            obs = env.reset(seed=seed) if ep == 0 else env.reset()  # as training: one seed, then the next game (a new seed every reset gives broken 1-step attacks)
            tracker.reset()
            tracker.update(base.raw_list[0])
            last_team, keeper_had = -1, False
            while True:
                a = {h: np.zeros(11, int) for h in obs["masks"]}
                a["power"] = np.zeros(11)
                if keeper == "random":
                    for h, m in obs["masks"].items():
                        a[h][0] = rng.choice(np.flatnonzero(m[0]))
                    a["power"][0] = rng.random()
                elif pol is not None:
                    k, _, _ = act(pol, obs["actor"][:1], None, {h: m[:1] for h, m in obs["masks"].items()},
                                  deterministic=greedy)
                    for h in k:
                        a[h][0] = k[h][0]
                obs, _, term, trunc, info = env.step(a)
                raw = info["raw"][0]
                for e in tracker.update(raw):
                    counts[e] += 1
                team, player = int(raw["ball_owned_team"]), int(raw["ball_owned_player"])
                has = team == 0 and player == 0
                if has and not keeper_had and last_team != 0:  # opponent, or nobody since the attack began
                    counts["claim"] += 1
                keeper_had = has
                if team != -1:
                    last_team = team
                if term or trunc:
                    break
            episodes_done += 1
    finally:
        env.close()
    return {"episodes": episodes_done, **counts}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="11_vs_11_stochastic")
    p.add_argument("--keepers", nargs="+", default=["builtin", "random"],
                   help="builtin, random, or KeeperNet checkpoint paths")
    p.add_argument("--episodes", type=int, default=5, help="per seed")
    p.add_argument("--seeds", type=int, nargs="+", default=[100, 200])
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--config", default="{}", help='engine switches, e.g. \'{"ball_magnet": true}\'')
    p.add_argument("--child", nargs=2, help=argparse.SUPPRESS)  # keeper seed
    args = p.parse_args()

    if args.child:
        print(json.dumps(play(args.scenario, args.child[0], args.episodes, int(args.child[1]), args.greedy,
                              json.loads(args.config))))
        return

    def run(job):
        keeper, seed = job
        cmd = [sys.executable, "-m", "ppo.examples.eval_keeper", "--scenario", args.scenario,
               "--episodes", str(args.episodes), "--config", args.config, "--child", keeper, str(seed)] + (["--greedy"] if args.greedy else [])
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        lines = [l for l in out.stdout.splitlines() if l.startswith("{")]
        if not lines:
            raise RuntimeError(f"{keeper} seed {seed} failed:\n{out.stderr[-2000:]}")
        r = json.loads(lines[-1])
        print(f"  done: {keeper} seed {seed}: {r}", flush=True)
        return keeper, r

    jobs = [(k, s) for k in args.keepers for s in args.seeds]
    totals = {k: collections.Counter() for k in args.keepers}
    with ThreadPoolExecutor(args.jobs) as pool:
        for keeper, r in pool.map(run, jobs):
            totals[keeper].update(r)

    unit = "match" if args.scenario.startswith("11_vs_11") else "episode"
    print(f"\n{args.scenario}: {args.episodes} x {len(args.seeds)} seeds per keeper"
          + (" (greedy)" if args.greedy else ""))
    print(f"  {'keeper':28s} {'save %':>7s} {'on target':>9s} {'saves':>6s} {'goals':>6s} "
          f"{'goals/' + unit:>12s} {'claims/' + unit:>13s} {'blocked':>8s}")
    for keeper, c in totals.items():
        on = c["goal"] + c["save"]
        pct = f"{100 * c['save'] / on:.0f}%" if on else "-"
        print(f"  {keeper.split('/')[-1]:28s} {pct:>7s} {on:9d} {c['save']:6d} {c['goal']:6d} "
              f"{c['goal'] / max(c['episodes'], 1):12.2f} {c['claim'] / max(c['episodes'], 1):13.2f} {c['blocked']:8d}")


if __name__ == "__main__":
    main()
