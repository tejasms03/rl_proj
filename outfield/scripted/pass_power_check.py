"""Do our passes fail because of kick power? A scripted engine check, no training.

    python -m outfield.scripted.pass_power_check                  # everything, ~10 processes
    python -m outfield.scripted.pass_power_check --episodes 5 --power-episodes 5   # quick look

Scene: the env of preset 3v2_support (ss_3v2_attack, ss_start_x [0, 0.7], ss_support
[0.03, 0.11], difficulty 0.05, dribbling on, ai_on_ball off) with fetch_first_touch = 1.0, so
our player nearest the ball is walked onto it.

Script: on the first step one of ours is the raw owner, he presses short_pass with the move
direction pointing at the support player (the wide player who started nearest the ball; if he
is the one on the ball, his nearest outfield teammate) and power p. Everyone else, and he after
the press, is idle. The pass is settled by the env's own reward terms (rewards.py: the keys pass
/ pass_fail, i.e. RewardTerms), so the numbers match training:
    completed     a different one of ours is next on the ball (raw owner)
    intercepted   failed with them on the ball
    out_of_play   failed with play stopped
    other         failed with the episode over in flight, never settled (time-out), neutral
                  (passer took it back), or the kick never left his foot
After a completed pass the game runs KEEP_S more so `kept` can tell a clean first touch from a
heavy one (ours still on the ball, or the ball within KEEP_M of the receiver, game not over).

Conditions, each in its own process (one engine per process, docs/CONTEXT.md §7.7), on the same
held-out seeds (run.eval_seed = 900000 + k, a fresh engine per seed so every condition replays the
same starting scenes):
    p0.1 ... p1.0     fixed power, pass_power_assist 0
    ideal             p = (d - 3) / 32, d = passer-receiver distance at the press
    assist            pass_power_assist 1 (the engine picks the power; p ignored)
    assist_no_sa      as assist, plus situational_accuracy False (no heavy first touch from pace)
    policy            p = the run-5 actor's Beta mean for the passer in that state
    p<x>_no_sa        extra, by --conditions: fixed power with situational_accuracy False
Plus `policy_power`: greedy episodes of the run-5 policy (its own env config, as mappo.evaluate)
recording its power (Beta mean and one sample) on every step one of ours has the ball and kicks
are unmasked.

Output: runs/checks/pass_power_<date>.csv (one row per episode) and
runs/checks/pass_power_<date>_policy_steps.csv (one row per on-ball step of policy_power).
Headless only.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import multiprocessing as mp
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

CHECKPOINT = "runs/3v2_support/20261203_104758_s1/checkpoint.pt"
SEED0 = 900_000
POWERS = (0.1, 0.2, 0.3, 0.5, 0.8, 1.0)
CONDITIONS = tuple(f"p{p}" for p in POWERS) + ("ideal", "assist", "assist_no_sa", "policy")
SCALE = np.array([54.4, -83.6])   # pitch units -> metres, team frame (+y up)
MAX_STEPS = 320                   # an attack lasts at most 300
KEEP_S, KEEP_M = 1.0, 2.0
STRIKE_DV, STRIKE_NEAR_M, STRIKE_WINDOW = 4.0, 2.0, 15   # m/s, m, steps after the press
STEP_S = 0.1
N = 11

FIELDS = ("condition", "seed", "kicked", "struck", "launch_mps", "result", "outcome", "passer", "receiver", "power",
          "assist", "situational_accuracy", "d_m", "implied_m", "travel_m", "next_owner",
          "press_step", "settle_step", "flight_s", "kept", "on_ball_steps", "power_mean",
          "power_sample_mean")
STEP_FIELDS = ("seed", "step", "slot", "beta_mean", "beta_sample", "ball_choice")


def _velocity(raw) -> np.ndarray:
    """Ball velocity in m/s (ball_direction is the move per step, pitch units)."""
    return np.asarray(raw["ball_direction"], np.float64)[:2] * SCALE / STEP_S


def _metres(xy) -> np.ndarray:
    return np.asarray(xy, np.float64)[:2] * SCALE


def _env(fetch: float, extra: dict | None = None):
    """The 3v2_support env (mappo.presets / mappo.runner.make_envs) in this process."""
    from mappo import presets
    from outfield.env.env import OutfieldEnv
    cfg = presets.get("3v2_support")
    engine = {**cfg.env.config, "ss_difficulty": cfg.env.difficulty, **(extra or {})}
    return OutfieldEnv(cfg.env.scenario, seed=SEED0, ai_on_ball=cfg.env.ai_on_ball,
                       fetch_first_touch=fetch, no_dribble=cfg.env.no_dribble,
                       keeper=cfg.env.keeper, sampler=None, config=engine)


def _load_policy(checkpoint: str):
    """As mappo.evaluate: the checkpoint's config, Runner, load without the env state."""
    import torch

    from mappo import config as C
    from mappo.runner import Policy, Runner
    cfg = C.from_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["config"])
    runner = Runner(cfg)
    runner.load(Path(checkpoint), restore_env=False)
    runner.actor.eval()
    return cfg, runner, Policy(runner.actor, runner.critic, runner.vn, runner.device)


def _beta(actor, rows: np.ndarray, gen):
    """Actor rows [11, 960] -> Beta mean [11], one sample [11], ball logits [11, 8]."""
    import torch
    with torch.no_grad():
        logits, a, b = actor(torch.from_numpy(np.ascontiguousarray(rows, np.float32)))
        sample = torch.distributions.Beta(a, b).sample()
    return (a / (a + b)).numpy(), sample.numpy(), logits["ball"].numpy()


def _idle() -> dict:
    return {"move": np.zeros(N, np.int64), "speed": np.zeros(N, np.int64),
            "ball": np.zeros(N, np.int64), "defend": np.zeros(N, np.int64),
            "power": np.zeros(N, np.float32)}


def _target(raw, passer: int, support: int, n_left: int) -> int:
    if passer != support:
        return support
    me = _metres(raw["left_team"][passer])
    others = [i for i in range(1, n_left) if i != passer]
    return min(others, key=lambda i: float(np.linalg.norm(_metres(raw["left_team"][i]) - me)))


def pass_episode(env, condition: str, seed: int, actor=None) -> dict:
    """One scripted pass on `seed`; returns the CSV row."""
    from outfield.env.actions import direction_index
    obs = env.reset(seed=seed)
    raw = env.raw_list[0]
    n = env.n_left
    ball0 = _metres(raw["ball"])
    support = min(range(2, n), key=lambda i: float(np.linalg.norm(_metres(raw["left_team"][i]) - ball0)))
    terms = env.reward_terms
    row = dict(condition=condition, seed=seed, kicked=0, struck=0, launch_mps=float("nan"),
               result="no_press", outcome="",
               passer=-1, receiver=-1, power=float("nan"),
               assist=env.config.get("pass_power_assist", 0.0),
               situational_accuracy=env.config.get("situational_accuracy"),
               d_m=float("nan"), implied_m=float("nan"), travel_m=float("nan"), next_owner="",
               press_step=-1, settle_step=-1, flight_s=float("nan"), kept="", on_ball_steps="",
               power_mean="", power_sample_mean="")
    pressed = left = False
    strike_pos = None            # ball where the pass was struck (else: last step the passer owned it)
    settled_at, keep_until = None, None
    for t in range(MAX_STEPS):
        raw = env.raw_list[0]
        acts = _idle()
        owner = (int(raw["ball_owned_team"]), int(raw["ball_owned_player"]))
        if not pressed and owner[0] == 0:
            passer = owner[1]
            recv = _target(raw, passer, support, n)
            me, you = _metres(raw["left_team"][passer]), _metres(raw["left_team"][recv])
            d = float(np.linalg.norm(you - me))
            if condition == "ideal":
                p = (d - 3.0) / 32.0
            elif condition == "policy":
                p = float(_beta(actor, obs["actor"], None)[0][passer])
            elif condition.startswith("assist"):
                p = 0.5                                     # ignored by the engine
            else:
                p = float(condition[1:].removesuffix("_no_sa"))
            p = float(np.clip(p, 0.0, 1.0))
            assert obs["masks"]["ball"][passer, 1], "short pass masked for the player on the ball"
            acts["ball"][passer] = 1
            acts["move"][passer] = direction_index(*(you - me))
            acts["power"][passer] = p
            pressed = True
            row.update(passer=passer, receiver=recv, power=p, d_m=d, implied_m=3 + 32 * p,
                       press_step=t, result="not_kicked")
        if pressed and not left and not row["struck"] and owner == (0, row["passer"]):
            strike_pos = _metres(raw["ball"])
        obs, rewards, term, trunc, info = env.step(acts)
        raw2 = info["raw"][0]
        owner2 = (int(raw2["ball_owned_team"]), int(raw2["ball_owned_player"]))
        # A real strike: the ball's velocity jumps (a dribble touch is ~4 m/s and keeps its
        # line) while the passer is next to it, soon after the press. The adapter's left_foot
        # event only means the raw owner moved off him, which a dribble touch also does.
        if pressed and not row["struck"] and t - row["press_step"] <= STRIKE_WINDOW:
            v1, v2 = _velocity(raw), _velocity(raw2)
            near = np.linalg.norm(_metres(raw["ball"]) - _metres(raw["left_team"][row["passer"]]))
            if np.linalg.norm(v2 - v1) > STRIKE_DV and near <= STRIKE_NEAR_M and owner2[0] != 1:
                row["struck"], row["launch_mps"] = 1, float(np.linalg.norm(v2))
                strike_pos = _metres(raw["ball"])
        for e in info["kicks"]:
            if e["slot"] == row["passer"] and e["event"] == "left_foot" and e["button"] == "short_pass":
                left, row["kicked"] = True, 1
                row["result"] = "in_flight"
                if strike_pos is None:
                    strike_pos = _metres(raw["ball"])
        if left and settled_at is None:
            if owner2[0] != -1 or term or trunc or int(raw2["game_mode"]) != 0:
                if not row["next_owner"] and owner2[0] != -1:
                    row["next_owner"] = "ours" if owner2[0] == 0 else "theirs"
            if terms.pass_from is None or term or trunc:   # the env settled it (or the game is over)
                if rewards["pass"].max() > 0:
                    row["result"] = "completed"
                elif rewards["pass_fail"].min() < 0:
                    row["result"] = ("out_of_play" if int(raw2["game_mode"]) != 0 else
                                     "intercepted" if owner2[0] == 1 else "other")
                else:
                    row["result"] = "other"                  # neutral, or never settled
                settled_at = t
                row["settle_step"] = t
                row["flight_s"] = (t - row["press_step"]) * STEP_S
                row["travel_m"] = float(np.linalg.norm(_metres(raw2["ball"]) - strike_pos))
                if row["result"] == "completed":
                    keep_until = t + int(KEEP_S / STEP_S)
        if term or trunc:
            row["outcome"] = info["outcome"] or ("time" if trunc else "")
            if keep_until is not None and row["kept"] == "":
                row["kept"] = 0
            break
        if keep_until is not None and t >= keep_until:
            near = np.linalg.norm(_metres(raw2["ball"]) - _metres(raw2["left_team"][row["receiver"]]))
            row["kept"] = int(owner2[0] == 0 or (owner2[0] == -1 and near <= KEEP_M))
            row["outcome"] = "stopped"
            break
        if pressed and not left and row["press_step"] >= 0 and t - row["press_step"] > 15:
            break                                            # the kick expired without a strike
    return row


def run_condition(condition: str, seeds: list[int], checkpoint: str) -> list[dict]:
    extra = {}
    if condition.startswith("assist"):
        extra["pass_power_assist"] = 1.0
    if condition.endswith("_no_sa"):
        extra["situational_accuracy"] = False
    actor = _load_policy(checkpoint)[1].actor if condition == "policy" else None
    env = _env(1.0, extra)
    try:
        return [pass_episode(env, condition, s, actor) for s in seeds]
    finally:
        env.close()


def run_policy_power(seeds: list[int], checkpoint: str) -> tuple[list[dict], list[dict]]:
    """Greedy run-5 episodes in the run's own env config; the power on every on-ball step."""
    import torch

    from mappo.runner import FrameStack, alive_of
    from outfield.env.env import OutfieldEnv
    torch.manual_seed(SEED0)
    cfg, runner, policy = _load_policy(checkpoint)
    engine = {**cfg.env.config, "ss_difficulty": cfg.env.difficulty}
    env = OutfieldEnv(cfg.env.scenario, seed=SEED0, ai_on_ball=cfg.env.ai_on_ball,
                      fetch_first_touch=cfg.env.fetch_first_touch, no_dribble=cfg.env.no_dribble,
                      keeper=cfg.env.keeper, sampler=None, config=engine)
    rows, steps = [], []
    try:
        for s in seeds:
            obs = env.reset(seed=s)
            stack = FrameStack(max(1, cfg.model.stack_frames), obs["actor"][None])
            means, samples = [], []
            outcome = ""
            for t in range(MAX_STEPS):
                raw = env.raw_list[0]
                owner = (int(raw["ball_owned_team"]), int(raw["ball_owned_player"]))
                if owner[0] == 0 and obs["masks"]["ball"][owner[1], 1:].any():
                    mean, sample, _ = _beta(runner.actor, stack.view()[0], None)
                    i = owner[1]
                    means.append(float(mean[i]))
                    samples.append(float(sample[i]))
                    steps.append(dict(seed=s, step=t, slot=i, beta_mean=float(mean[i]),
                                      beta_sample=float(sample[i]), ball_choice=-1))
                present = obs["present"][None]
                acts, _, _ = policy.act(stack.view(), obs["state"][None],
                                        {h: m[None] for h, m in obs["masks"].items()},
                                        present, alive_of(obs["actor"][None], present), greedy=True)
                if steps and steps[-1]["seed"] == s and steps[-1]["step"] == t:
                    steps[-1]["ball_choice"] = int(acts["ball"][0, steps[-1]["slot"]])
                obs, _, term, trunc, info = env.step({h: v[0] for h, v in acts.items()})
                stack.push(obs["actor"][None], np.array([term or trunc]))
                if term or trunc:
                    outcome = info["outcome"] or ("time" if trunc else "")
                    break
            rows.append(dict(condition="policy_power", seed=s, outcome=outcome,
                             on_ball_steps=len(means),
                             power_mean=float(np.mean(means)) if means else float("nan"),
                             power_sample_mean=float(np.mean(samples)) if samples else float("nan"),
                             passes=dict(env.reward_terms.passes)))
    finally:
        env.close()
    for r in rows:
        r.pop("passes")
    return rows, steps


def _job(args):
    kind, payload, seeds, checkpoint = args
    if kind == "condition":
        return kind, payload, run_condition(payload, seeds, checkpoint), []
    rows, steps = run_policy_power(seeds, checkpoint)
    return kind, payload, rows, steps


def table(rows: list[dict]) -> str:
    """Counts follow the env's settlement over every pass it counted (the adapter's left_foot
    event); `Struck` is how many of those really hit the ball (strike check above)."""
    out = ["| Condition | Kicked (env) | Struck | Completed | Intercepted | Out of play | Other "
           "| Completion % | Completion % of struck | Passer-receiver d (m) | Ball travel to next touch (m) "
           "| Launch speed (m/s) | Kept 1 s after completion |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in dict.fromkeys(r["condition"] for r in rows if r["condition"] != "policy_power"):
        rs = [r for r in rows if r["condition"] == c]
        if not rs:
            continue
        k = [r for r in rs if r["kicked"]]
        st = [r for r in k if r["struck"]]
        cnt = {x: sum(r["result"] == x for r in k) for x in ("completed", "intercepted", "out_of_play")}
        other = len(k) - sum(cnt.values())
        pct = 100 * cnt["completed"] / len(k) if k else float("nan")
        pct_st = 100 * sum(r["result"] == "completed" for r in st) / len(st) if st else float("nan")
        d = np.nanmean([r["d_m"] for r in rs])
        travel = np.nanmean([r["travel_m"] for r in k]) if k else float("nan")
        launch = np.nanmean([r["launch_mps"] for r in st]) if st else float("nan")
        kept = [r["kept"] for r in k if r["result"] == "completed" and r["kept"] != ""]
        out.append(f"| {c} | {len(k)}/{len(rs)} | {len(st)} | {cnt['completed']} | {cnt['intercepted']} | "
                   f"{cnt['out_of_play']} | {other} | {pct:.0f}% | {pct_st:.0f}% | {d:.1f} | {travel:.1f} | "
                   f"{launch:.1f} | {sum(kept)}/{len(kept)} |")
    return "\n".join(out)


def power_summary(steps: list[dict]) -> str:
    if not steps:
        return "(no on-ball steps)"
    lines = ["| | Mean | p10 | p50 | p90 |", "|---|---|---|---|---|"]
    for key, label in (("beta_mean", "Beta mean"), ("beta_sample", "Beta sample")):
        v = np.array([s[key] for s in steps])
        q = np.percentile(v, [10, 50, 90])
        lines.append(f"| {label} (power) | {v.mean():.3f} | {q[0]:.3f} | {q[1]:.3f} | {q[2]:.3f} |")
        lines.append(f"| {label}: short pass 3 + 32p (m) | {3 + 32 * v.mean():.1f} | {3 + 32 * q[0]:.1f} | "
                     f"{3 + 32 * q[1]:.1f} | {3 + 32 * q[2]:.1f} |")
    n_ep = len({s["seed"] for s in steps})
    lines.append(f"\n{len(steps)} on-ball steps with kicks unmasked, in {n_ep} episodes.")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=40, help="seeds per condition")
    p.add_argument("--power-episodes", type=int, default=50, help="greedy run-5 episodes")
    p.add_argument("--seed0", type=int, default=SEED0)
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    p.add_argument("--jobs", type=int, default=min(11, mp.cpu_count()))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    seeds = [a.seed0 + k for k in range(a.episodes)]
    jobs = [("condition", c, seeds, a.checkpoint) for c in a.conditions]
    if a.power_episodes > 0:
        jobs.append(("power", "policy_power", [a.seed0 + k for k in range(a.power_episodes)], a.checkpoint))
    rows, steps = [], []
    # maxtasksperchild=1: every condition gets a fresh process, so one engine setting each.
    with mp.get_context("spawn").Pool(a.jobs, maxtasksperchild=1) as pool:
        for kind, name, r, s in pool.imap_unordered(_job, jobs):
            print(f"done: {name} ({len(r)} episodes)", flush=True)
            rows += r
            steps += s
    out = Path(a.out or f"runs/checks/pass_power_{dt.date.today():%Y%m%d}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    order = {c: i for i, c in enumerate((*CONDITIONS, "policy_power"))}
    rows.sort(key=lambda r: (order.get(r["condition"], 99), r["seed"]))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    if steps:
        with open(out.with_name(out.stem + "_policy_steps.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=STEP_FIELDS)
            w.writeheader()
            w.writerows(steps)
    print(f"\nwrote {out}\n")
    print(table(rows))
    print()
    print(power_summary(steps))


if __name__ == "__main__":
    main()
