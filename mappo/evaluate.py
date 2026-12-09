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

from outfield.config import STEP_S
from outfield.env import duties as du

N = 11
PASS_BUTTONS = ("short_pass", "high_pass", "long_pass", "through_ball")
SHOT_BUTTONS = ("shot", "curl_shot", "chip")


def random_policy(rng):
    from outfield.env import random_actions

    class _Random:
        def act(self, x, state, masks, present, alive, greedy=False):
            a = random_actions(masks, rng)
            return a, None, None
    return _Random()


class _Tally:
    """One scene's evaluation: finished games (up to its quota) and the per-step numbers."""

    def __init__(self, quota: int):
        self.quota = quota
        self.eps: list[dict] = []
        self.duty_ok: dict[str, list] = {}
        self.duty_strict: dict[str, list] = {}
        self.over, self.over_n = 0, 0
        self.headings: list[float] = []
        self.press_speed: dict[str, list] = {"struck": [], "missed": []}   # passes: passer's speed at the press
        self.power_sum, self.power_n, self.ball_ent = None, 0, []          # where a kick is allowed (trained players)

    @property
    def full(self) -> bool:
        return len(self.eps) >= self.quota

    def add_power(self, pm, entropies) -> None:
        self.power_sum = pm.sum(0) if self.power_sum is None else self.power_sum + pm.sum(0)
        self.power_n += len(pm)
        self.ball_ent.extend(entropies)

    @classmethod
    def pooled(cls, tallies: list["_Tally"]) -> "_Tally":
        out = cls(sum(t.quota for t in tallies))
        for t in tallies:
            out.eps += t.eps
            for name in ("duty_ok", "duty_strict", "press_speed"):
                for key, values in getattr(t, name).items():
                    getattr(out, name).setdefault(key, []).extend(values)
            out.over, out.over_n = out.over + t.over, out.over_n + t.over_n
            out.headings += t.headings
            out.ball_ent += t.ball_ent
            if t.power_sum is not None and (out.power_sum is None or len(out.power_sum) == len(t.power_sum)):
                out.power_sum = t.power_sum.copy() if out.power_sum is None else out.power_sum + t.power_sum
                out.power_n += t.power_n
        return out

    def summary(self, greedy: bool, scenario: str) -> dict:
        eps = self.eps
        gf = np.array([e["parts"].get("goals_for", 0.0) for e in eps])
        ga = np.array([e["parts"].get("goals_against", 0.0) for e in eps])
        keys = sorted({k for e in eps for k in e["parts"]})
        outcomes = [e["outcome"] for e in eps]

        def per_game(key):   # an indicator key's events per game
            return float(np.mean([e["parts"].get(key, 0.0) for e in eps]))

        def share(key):      # share of games in which the key fired at all
            return float(np.mean([e["parts"].get(key, 0.0) > 0 for e in eps]))

        dists = [d for e in eps for d in e.get("shots", []) if np.isfinite(d)]
        return {
            "episodes": len(eps), "greedy": greedy, "scenario": scenario,
            # Curriculum numbers (stage gates and the traps left open, outfield/checkpoint_log.md).
            # Shots: struck shots per game; on target (the attack's first shot scored, was saved or
            # turned behind) and wide (ball out after our shot) per game; the median distance from
            # the shooter to their goal over every struck shot.
            "shots": {"struck": float(np.mean([len(e.get("shots", [])) for e in eps])),
                      "on_target": per_game("shot_on_target"), "wide": per_game("shot_wide"),
                      "median_dist_m": float(np.median(dists)) if dists else float("nan"), "n": len(dists)},
            "out_off_us_share": share("out_off_us"), "timeout_share": share("timeout"),
            # The attack's first struck pass: reached a teammate / an opponent, per game, and the
            # share of games with one that reached a teammate.
            "first_pass": {"completed": per_game("first_pass_completed"),
                           "intercepted": per_game("first_pass_intercepted"),
                           "completed_share": share("first_pass_completed")},
            "ball_won_share": share("win_ball"), "ball_lost_share": share("lose_ball"),
            "conceded_share": float(np.mean(ga > 0)), "fouls_per_game": per_game("foul"),
            "goal_rate": float(np.mean(gf > 0)), "win_rate": float(np.mean(gf > ga)),
            "goal_diff": float(np.mean(gf - ga)),
            # Midfield drills: the share of games ending with ours on the ball in their final
            # third / theirs in ours, and net possession (seconds ours minus theirs, per game).
            "final_third_rate": outcomes.count("final_third") / len(eps),
            "their_third_rate": outcomes.count("their_third") / len(eps),
            # Hunter moments (outfield/env/moment.py HunterTask): one of ours won it back in 10 s.
            "won_back_rate": outcomes.count("won_back") / len(eps),
            "possession_net_s": float(np.mean([e["parts"].get("possession", 0.0) for e in eps])) * STEP_S,
            "outcomes": {o: outcomes.count(o) / len(eps) for o in sorted({o for o in outcomes if o})},
            "returns": {k: float(np.mean([e["parts"].get(k, 0.0) for e in eps])) for k in keys},
            "duty_ok": {c: float(np.nanmean(v)) for c, v in self.duty_ok.items() if np.isfinite(v).any()},
            "duty_strict": {c: float(np.nanmean(v)) for c, v in self.duty_strict.items() if np.isfinite(v).any()},
            "overridden_share": self.over / max(1, self.over_n),
            # Behaviour: did we ever have the ball; how much of the time after that it was loose;
            # did our nearest player run at it while loose (+1 straight at it, 0 ignoring it).
            "touched_share": float(np.mean([e.get("touched", False) for e in eps])),
            "loose_share": float(sum(e.get("after", (0, 0))[1] for e in eps)
                                 / max(1, sum(e.get("after", (0, 0))[0] for e in eps))),
            "chase_heading": float(np.mean(self.headings)) if self.headings else float("nan"),
            # Passes (pass buttons leaving the foot): per episode, and the share of episodes
            # with at least one that reached a teammate.
            "passes": {k: float(np.mean([e["passes"].get(k, 0) for e in eps]))
                       for k in ("attempted", "completed", "failed")},
            "pass_share": float(np.mean([e["passes"].get("completed", 0) > 0 for e in eps])),
            # The same as pass_done counts them (first-time passes and receptions included).
            "passes_done": {k: float(np.mean([e.get("passes_done", {}).get(k, 0) for e in eps]))
                            for k in ("attempted", "completed", "failed", "first_time_received")},
            "pass_done_share": float(np.mean([e.get("passes_done", {}).get("completed", 0) > 0 for e in eps])),
            "no_shot_share": share("no_shot"),
            # Completed / attempted over all games (attempts = passes that really left the foot).
            "pass_completion": _ratio(sum(e["passes"].get("completed", 0) for e in eps),
                                      sum(e["passes"].get("attempted", 0) for e in eps)),
            # Kick presses per game by how they ended: left_foot (struck), missed (lost the ball
            # before striking it), expired (never left him in 1 s, or they won it); first_time = a
            # loose ball struck without his ever "having" it (such a press also ends as expired).
            "kick_events": {ev: float(np.mean([e.get("kicks", {}).get(ev, 0) for e in eps]))
                            for ev in ("pressed", "left_foot", "first_time", "missed", "expired")},
            "missed_per_game": float(np.mean([e.get("kicks", {}).get("missed", 0) for e in eps])),
            "press_speed": {c: {"mean": float(np.nanmean(v)) if v else float("nan"), "n": len(v)}
                            for c, v in self.press_speed.items()},
            "entropy_ball_kickable": float(np.mean(self.ball_ent)) if self.ball_ent else float("nan"),
            "power_by_kick": _power_by_kick(self.power_sum, self.power_n),
        }


def scene_quotas(scenes: list[str], mix: dict, episodes: int) -> dict[str, int]:
    """How many of `episodes` each scene gets: all of them for one scene; for several, in
    proportion to the mix's weights (equal if a scene has none), at least one each, the
    rounding going to the largest remainders."""
    names = list(dict.fromkeys(scenes))
    if len(names) == 1:
        return {names[0]: episodes}
    weights = np.array([float(mix.get(name, 0.0)) for name in names])
    if not (weights > 0).all():
        weights = np.ones(len(names))
    exact = episodes * weights / weights.sum()
    quota = np.maximum(1, np.floor(exact).astype(int))
    for j in np.argsort(-(exact - np.floor(exact)), kind="stable"):
        if quota.sum() >= episodes:
            break
        quota[j] += 1
    return {name: int(q) for name, q in zip(names, quota)}


def evaluate(policy, cfg, envs, episodes: int, greedy: bool = False) -> dict:
    """Play until `episodes` games have finished; returns the metrics. With several scenes
    (envs.scenarios, a scenario_mix run) the episodes are split by scene_quotas, the result
    pools them all, and result["scenes"][scene] holds the same metrics for each scene."""
    from mappo.runner import FrameStack, alive_of
    k_frames = max(1, cfg.model.stack_frames)
    n = envs.n
    scene_of = list(getattr(envs, "scenarios", None) or [cfg.env.scenario] * n)
    tallies = {scene: _Tally(q) for scene, q in scene_quotas(scene_of, cfg.env.scenario_mix, episodes).items()}
    obs = envs.reset(seeds=[cfg.run.eval_seed + k for k in range(n)])
    stack = FrameStack(k_frames, obs["actor"])
    trained = np.zeros(N, bool)
    trained[1:] = True
    trained[0] = cfg.ppo.train_keeper
    acc = [dict() for _ in range(n)]
    after = [[0, 0] for _ in range(n)]          # per game: [steps after our first touch, loose ones]
    kicks = [dict() for _ in range(n)]           # per game: kick events of trained players by type
    shots = [[] for _ in range(n)]               # per game: each struck shot's distance to their goal (m)
    while not all(t.full for t in tallies.values()):
        present = obs["present"]
        alive = alive_of(obs["actor"], present)
        acts, _, _ = policy.act(stack.view(), obs["state"], obs["masks"], present, alive, greedy=greedy)
        last = getattr(policy, "last", None)
        kickable = present & trained[None] & obs["masks"]["ball"][..., 1:].any(-1)
        if last is not None:
            for k in np.nonzero(kickable.any(-1))[0]:
                tallies[scene_of[k]].add_power(last["power_means"][k][kickable[k]],
                                               last["ball_entropy"][k][kickable[k]].tolist())
        nxt, rewards, term, trunc, infos = envs.step(acts)
        rows = present & trained[None]
        slot = np.argmax(rows, axis=1)
        for k, info in enumerate(infos):
            a, tally = acc[k], tallies[scene_of[k]]
            for key, v in rewards.items():
                a[key] = a.get(key, 0.0) + float(v[k, slot[k]])
            if "goal" in rewards:
                g = float(rewards["goal"][k, slot[k]])
                a["goals_for"] = a.get("goals_for", 0.0) + max(g, 0.0)
                a["goals_against"] = a.get("goals_against", 0.0) + max(-g, 0.0)
            if "pass_first" in rewards:   # +1 and -1 would cancel in a match's sum: count each
                v = float(rewards["pass_first"][k, slot[k]])
                a["first_pass_completed"] = a.get("first_pass_completed", 0.0) + max(v, 0.0)
                a["first_pass_intercepted"] = a.get("first_pass_intercepted", 0.0) + max(-v, 0.0)
            ov = np.asarray(info.get("overridden", np.zeros(N, bool)))[rows[k]]
            tally.over += int(ov.sum())
            tally.over_n += int(rows[k].sum())
            active = np.asarray(info.get("duty_active", np.full(N, -1)))
            for i in np.nonzero(rows[k])[0]:
                if active[i] >= 0:
                    code = du.DUTY_CODES[active[i]]
                    tally.duty_ok.setdefault(code, []).append(float(info["duty_ok"][i]))
                    tally.duty_strict.setdefault(code, []).append(float(info["duty_strict"][i]))
            for ev in info.get("kicks", []):
                if not rows[k][ev["slot"]]:
                    continue
                kicks[k][ev["event"]] = kicks[k].get(ev["event"], 0) + 1
                if ev["event"] in ("left_foot", "first_time") and ev["button"] in SHOT_BUTTONS:
                    shots[k].append(float(ev.get("dist_m", float("nan"))))
                if ev["button"] in PASS_BUTTONS and ev["event"] in ("left_foot", "missed"):
                    tally.press_speed["struck" if ev["event"] == "left_foot" else "missed"].append(
                        float(ev.get("press_speed", float("nan"))))
            bs = info.get("ball_stats")
            if bs is not None and bs["touched"]:
                after[k][0] += 1
                if bs["loose"]:
                    after[k][1] += 1
                    if np.isfinite(bs["heading"]):
                        tally.headings.append(bs["heading"])
            if term[k] or trunc[k]:
                if not tally.full:
                    tally.eps.append({"outcome": info.get("outcome"), "parts": acc[k],
                                      "touched": bool(bs and bs["touched"]), "after": tuple(after[k]),
                                      "passes": dict((bs or {}).get("passes", {})),
                                      "passes_done": dict((bs or {}).get("passes_done", {})), "kicks": kicks[k],
                                      "shots": shots[k]})
                kicks[k] = {}
                shots[k] = []
                acc[k] = {}
                after[k] = [0, 0]
        stack.push(nxt["actor"], term | trunc)
        obs = nxt
    if len(tallies) == 1:
        (scene, tally), = tallies.items()
        return tally.summary(greedy, scene)
    out = _Tally.pooled(list(tallies.values())).summary(greedy, "mix")
    out["scenes"] = {scene: tally.summary(greedy, scene) for scene, tally in tallies.items()}
    return out


def by_scene(result: dict) -> dict[str, dict]:
    """{scene: metrics} of an evaluate() result, for check_gate."""
    return result.get("scenes") or {result["scenario"]: result}


GATE_LABELS = {"goal_rate": "goals", "win_rate": "win rate", "pass_share": "completed pass",
               "pass_done_share": "completed pass (pass_done)",
               "conceded_share": "conceded", "ball_won_share": "ball won",
               "final_third_rate": "final third", "their_third_rate": "their third",
               "won_back_rate": "won back"}


def check_gate(cfg, by_scene: dict[str, dict]) -> tuple[bool, str] | None:
    """The stage's gate (cfg.run.gate) against one evaluation, as (passed, one line); None when
    the preset has no gate. by_scene: {scene: evaluate() result}; a condition's metric is the
    episode-weighted mean over its scenes (default: all of them). A condition whose scenes
    weren't played, or whose reference number isn't set, counts as not met."""
    conds = cfg.run.gate
    if not conds:
        return None
    parts, ok = [], True
    for c in conds:
        name = c.get("name") or GATE_LABELS.get(c["metric"], c["metric"])
        scenes = [s for s in (c.get("scenes") or list(by_scene)) if s in by_scene]
        n = sum(by_scene[s]["episodes"] for s in scenes)
        if not n:
            parts.append(f"{name}: no data ({', '.join(c.get('scenes') or [])} not in this evaluation) NO")
            ok = False
            continue
        value = sum(by_scene[s][c["metric"]] * by_scene[s]["episodes"] for s in scenes) / n
        if "ref" in c:
            ref = cfg.run.gate_refs.get(c["ref"])
            if ref is None:
                parts.append(f"{name} {value:.1%}: no reference (--set run.gate_refs.{c['ref']}=<rate>) NO")
                ok = False
                continue
            low, met = float(ref) - float(c.get("within", 0.0)), None
            met = value >= low
            parts.append(f"{name} {value:.1%} >= {low:.1%} ({float(ref):.1%} - {float(c.get('within', 0.0)):.0%}) {'ok' if met else 'NO'}")
        elif "min" in c:
            met = value >= float(c["min"])
            parts.append(f"{name} {value:.1%} >= {float(c['min']):.0%} {'ok' if met else 'NO'}")
        else:
            met = value <= float(c["max"])
            parts.append(f"{name} {value:.1%} <= {float(c['max']):.0%} {'ok' if met else 'NO'}")
        ok &= bool(met)
    played = sum(r["episodes"] for r in by_scene.values())
    mode = "greedy" if all(r.get("greedy") for r in by_scene.values()) else "sampled actions: the gate is defined on greedy"
    short = "" if played >= cfg.run.gate_episodes else f"; the gate needs {cfg.run.gate_episodes}"
    return ok, f"GATE {'PASS' if ok else 'FAIL'} {cfg.preset} ({mode}, {played} episodes{short}): " + "; ".join(parts)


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


def main(argv=None) -> None:
    from mappo import config as C
    from mappo import presets
    from mappo.runner import Policy, Runner, make_eval_envs
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="3v3_attack")
    p.add_argument("--checkpoint", help="a checkpoint.pt from a run (its config is used)")
    p.add_argument("--baseline", choices=("random", "ai"))
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--scene", help="evaluate this one scene (instead of the run's scene or scenario_mix)")
    p.add_argument("--gate", action="store_true",
                   help="the stage's gate check: run.gate_episodes games unless --episodes is given, and "
                        "exit code 3 if the gate fails (so chained jobs stop)")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args(argv)
    if a.checkpoint:
        import torch
        cfg = C.from_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=False)["config"])
    else:
        cfg = presets.get(a.preset)
    cfg = C.apply_overrides(cfg, a.set)
    if a.scene:
        cfg.env.scenario, cfg.env.scenario_mix = a.scene, {}
    episodes = a.episodes or (cfg.run.gate_episodes if a.gate else cfg.run.eval_episodes)
    if a.baseline == "ai":
        print(json.dumps(ai_baseline([cfg.run.eval_seed + k for k in range(episodes)]), indent=2))
        return
    envs = make_eval_envs(cfg)
    try:
        if a.baseline == "random":
            policy = random_policy(np.random.default_rng(cfg.run.eval_seed))
        else:
            runner = Runner(cfg)
            if a.checkpoint:
                runner.load(a.checkpoint, restore_env=False)
            policy = Policy(runner.actor, runner.critic, runner.vn, runner.device)
        result = evaluate(policy, cfg, envs, episodes, greedy=a.greedy)
        print(json.dumps(result, indent=2))
        gate = check_gate(cfg, by_scene(result))
        if gate is not None:
            print(gate[1], flush=True)
    finally:
        envs.close()
    if a.gate and gate is not None and not gate[0]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
