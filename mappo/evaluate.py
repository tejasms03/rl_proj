"""Fixed-seed evaluation and baselines (docs/mappo_plan.md §5.6).

    python -m mappo.evaluate --actor runs/3v3_attack/<run>/checkpoint.pt --episodes 50
    python -m mappo.evaluate --preset 3v3_attack --baseline random
    python -m mappo.evaluate --preset 3v3_attack --baseline ai      # outfield_3v3 only

Every evaluation restarts its games from the same held-out seeds
(run.eval_seed + k, disjoint from training seeds), so numbers are comparable
across updates. Headless only: never compare with rendered runs (CONTEXT §7.5).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from outfield.env import duties as du

N = 11
PASS_BUTTONS = ("short_pass", "high_pass", "long_pass", "through_ball")


def random_policy(rng):
    from outfield.env import random_actions

    class _Random:
        def act(self, x, state, masks, present, alive, greedy=False):
            a = random_actions(masks, rng)
            return a, None, None
    return _Random()


def evaluate(policy, cfg, envs, episodes: int, greedy: bool = False) -> dict:
    """Play until `episodes` games have finished; returns the metrics."""
    from mappo.runner import FrameStack, alive_of
    k_frames = max(1, cfg.model.stack_frames)
    n = envs.n
    obs = envs.reset(seeds=[cfg.run.eval_seed + k for k in range(n)])
    stack = FrameStack(k_frames, obs["actor"])
    trained = np.zeros(N, bool)
    trained[1:] = True
    trained[0] = cfg.ppo.train_keeper
    acc = [dict() for _ in range(n)]
    done_eps: list[dict] = []
    duty_ok: dict[str, list] = {}
    duty_strict: dict[str, list] = {}
    over, over_n = 0, 0
    after = [[0, 0] for _ in range(n)]          # per game: [steps after our first touch, loose ones]
    headings: list[float] = []
    kicks = [dict() for _ in range(n)]           # per game: kick events of trained players by type
    press_speed: dict[str, list] = {"struck": [], "missed": []}   # passes: passer's speed at the press
    power_sum, power_n, ball_ent = None, 0, []   # where a kick is allowed (trained players)
    while len(done_eps) < episodes:
        present = obs["present"]
        alive = alive_of(obs["actor"], present)
        acts, _, _ = policy.act(stack.view(), obs["state"], obs["masks"], present, alive, greedy=greedy)
        last = getattr(policy, "last", None)
        kickable = present & trained[None] & obs["masks"]["ball"][..., 1:].any(-1)
        if last is not None and kickable.any():
            pm = last["power_means"][kickable]
            power_sum = pm.sum(0) if power_sum is None else power_sum + pm.sum(0)
            power_n += len(pm)
            ball_ent.extend(last["ball_entropy"][kickable].tolist())
        nxt, rewards, term, trunc, infos = envs.step(acts)
        rows = present & trained[None]
        slot = np.argmax(rows, axis=1)
        for k, info in enumerate(infos):
            a = acc[k]
            for key, v in rewards.items():
                a[key] = a.get(key, 0.0) + float(v[k, slot[k]])
            if "goal" in rewards:
                g = float(rewards["goal"][k, slot[k]])
                a["goals_for"] = a.get("goals_for", 0.0) + max(g, 0.0)
                a["goals_against"] = a.get("goals_against", 0.0) + max(-g, 0.0)
            ov = np.asarray(info.get("overridden", np.zeros(N, bool)))[rows[k]]
            over += int(ov.sum())
            over_n += int(rows[k].sum())
            active = np.asarray(info.get("duty_active", np.full(N, -1)))
            for i in np.nonzero(rows[k])[0]:
                if active[i] >= 0:
                    code = du.DUTY_CODES[active[i]]
                    duty_ok.setdefault(code, []).append(float(info["duty_ok"][i]))
                    duty_strict.setdefault(code, []).append(float(info["duty_strict"][i]))
            for ev in info.get("kicks", []):
                if not rows[k][ev["slot"]]:
                    continue
                kicks[k][ev["event"]] = kicks[k].get(ev["event"], 0) + 1
                if ev["button"] in PASS_BUTTONS and ev["event"] in ("left_foot", "missed"):
                    press_speed["struck" if ev["event"] == "left_foot" else "missed"].append(
                        float(ev.get("press_speed", float("nan"))))
            bs = info.get("ball_stats")
            if bs is not None and bs["touched"]:
                after[k][0] += 1
                if bs["loose"]:
                    after[k][1] += 1
                    if np.isfinite(bs["heading"]):
                        headings.append(bs["heading"])
            if term[k] or trunc[k]:
                done_eps.append({"outcome": info.get("outcome"), "parts": acc[k],
                                 "touched": bool(bs and bs["touched"]), "after": tuple(after[k]),
                                 "passes": dict((bs or {}).get("passes", {})), "kicks": kicks[k]})
                kicks[k] = {}
                acc[k] = {}
                after[k] = [0, 0]
        stack.push(nxt["actor"], term | trunc)
        obs = nxt
    eps = done_eps[:episodes]
    gf = np.array([e["parts"].get("goals_for", 0.0) for e in eps])
    ga = np.array([e["parts"].get("goals_against", 0.0) for e in eps])
    keys = sorted({k for e in eps for k in e["parts"]})
    outcomes = [e["outcome"] for e in eps]
    return {
        "episodes": len(eps), "greedy": greedy,
        "goal_rate": float(np.mean(gf > 0)), "win_rate": float(np.mean(gf > ga)),
        "goal_diff": float(np.mean(gf - ga)),
        "outcomes": {o: outcomes.count(o) / len(eps) for o in sorted({o for o in outcomes if o})},
        "returns": {k: float(np.mean([e["parts"].get(k, 0.0) for e in eps])) for k in keys},
        "duty_ok": {c: float(np.nanmean(v)) for c, v in duty_ok.items() if np.isfinite(v).any()},
        "duty_strict": {c: float(np.nanmean(v)) for c, v in duty_strict.items() if np.isfinite(v).any()},
        "overridden_share": over / max(1, over_n),
        # Behaviour: did we ever have the ball; how much of the time after that it was loose;
        # did our nearest player run at it while loose (+1 straight at it, 0 ignoring it).
        "touched_share": float(np.mean([e.get("touched", False) for e in eps])),
        "loose_share": float(sum(e.get("after", (0, 0))[1] for e in eps)
                             / max(1, sum(e.get("after", (0, 0))[0] for e in eps))),
        "chase_heading": float(np.mean(headings)) if headings else float("nan"),
        # Passes (pass buttons leaving the foot): per episode, and the share of episodes
        # with at least one that reached a teammate.
        "passes": {k: float(np.mean([e["passes"].get(k, 0) for e in eps]))
                   for k in ("attempted", "completed", "failed")},
        "pass_share": float(np.mean([e["passes"].get("completed", 0) > 0 for e in eps])),
        # Completed / attempted over all games (attempts = passes that really left the foot).
        "pass_completion": _ratio(sum(e["passes"].get("completed", 0) for e in eps),
                                  sum(e["passes"].get("attempted", 0) for e in eps)),
        # Kick presses per game by how they ended: left_foot (struck), missed (lost the ball
        # before striking it), expired (never left him in 1 s, or they won it).
        "kick_events": {ev: float(np.mean([e.get("kicks", {}).get(ev, 0) for e in eps]))
                        for ev in ("pressed", "left_foot", "missed", "expired")},
        "missed_per_game": float(np.mean([e.get("kicks", {}).get("missed", 0) for e in eps])),
        "press_speed": {c: {"mean": float(np.nanmean(v)) if v else float("nan"), "n": len(v)}
                        for c, v in press_speed.items()},
        "entropy_ball_kickable": float(np.mean(ball_ent)) if ball_ent else float("nan"),
        "power_by_kick": _power_by_kick(power_sum, power_n),
    }


def _ratio(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def _power_by_kick(total, n: int) -> dict:
    """Mean Beta mean per kick type where a kick is allowed ({"all": m} for a shared power)."""
    if total is None or not n:
        return {}
    from mappo.model import KICK_NAMES
    names = KICK_NAMES if len(total) == len(KICK_NAMES) else ("all",)
    return {name: float(v / n) for name, v in zip(names, total)}


def ai_baseline(seeds: list[int]) -> dict:
    """The game's AI playing our side of outfield_3v3 (outfield/scripted/run.py
    --mode ai), each game in its own process (one engine per process)."""
    import multiprocessing as mp

    from outfield.scripted import run as scripted
    with mp.get_context("spawn").Pool(min(8, len(seeds))) as pool:
        results = pool.starmap(scripted.episode, [("ai", s) for s in seeds])
    outcomes = [r["outcome"] for r in results]
    return {"episodes": len(results), "goal_rate": outcomes.count("goal") / len(results),
            "outcomes": {o: outcomes.count(o) / len(results) for o in sorted(set(outcomes))}}


def main() -> None:
    from mappo import config as C
    from mappo import presets
    from mappo.runner import Policy, Runner, make_envs
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="3v3_attack")
    p.add_argument("--checkpoint", help="a checkpoint.pt from a run (its config is used)")
    p.add_argument("--baseline", choices=("random", "ai"))
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    if a.checkpoint:
        import torch
        cfg = C.from_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=False)["config"])
    else:
        cfg = presets.get(a.preset)
    cfg = C.apply_overrides(cfg, a.set)
    episodes = a.episodes or cfg.run.eval_episodes
    if a.baseline == "ai":
        print(json.dumps(ai_baseline([cfg.run.eval_seed + k for k in range(episodes)]), indent=2))
        return
    envs = make_envs(cfg, max(1, cfg.run.eval_envs), [cfg.run.eval_seed + k for k in range(cfg.run.eval_envs)])
    try:
        if a.baseline == "random":
            policy = random_policy(np.random.default_rng(cfg.run.eval_seed))
        else:
            runner = Runner(cfg)
            if a.checkpoint:
                runner.load(a.checkpoint, restore_env=False)
            policy = Policy(runner.actor, runner.critic, runner.vn, runner.device)
        print(json.dumps(evaluate(policy, cfg, envs, episodes, greedy=a.greedy), indent=2))
    finally:
        envs.close()


if __name__ == "__main__":
    main()
