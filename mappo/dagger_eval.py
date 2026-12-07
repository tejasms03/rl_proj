"""Paired evaluation for DAgger: the student, or the game's AI as teacher, one episode per
seed on a fresh engine, so seed s starts from the same attack for everyone and results pair
by seed.

    python -m mappo.dagger_eval --init runs/3v2_attack/<run>/checkpoint.pt --gate
    python -m mappo.dagger_eval --init <checkpoint.pt> --gate --scene 11v11 --episodes 32
    python -m mappo.dagger_eval --init <checkpoint.pt> --seeds final --episodes 400

Settings are the checkpoint's own config with fetch_first_touch = 0 (the fetch would take
the first touch away from the policy and from the teacher alike), whoever plays.

Per episode: outcome, goal, length; pass requests (pressed pass buttons), strikes (pass
buttons leaving the foot) and completed passes (rewards.RewardTerms) for the student; for the
teacher, its fresh pass choices (get_last_commands), how many the student's ball mask would
have allowed on that observation, and how many a teammate received (the next owner after the
choice is another of ours, before them, the ball going out or the episode ending). Both: the
retreat share, moves toward our own goal by our off-ball outfield players while we have the
ball, out of all their moving steps.

The gate: the teacher must beat the student (greedy) by more than 2 paired SE, on goal rate
per attack (3v2) or goal difference per match (11v11: 11_vs_11_stochastic, both teams at
difficulty 0.95), or there is nothing to imitate in that scene. In ss_3v2_attack it failed
(2026-12-05: teacher 3.0% goals against the student's 21.5%; the AI keeps the ball until time
runs out), hence 11v11.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import torch

from mappo import config as C
from mappo import imitate_labels as il
from outfield.env.actions import BALL, KICK_CLASS, move_vector

N = 11
# Seed ranges, disjoint from training games (env.seed * 1000 + k) and the trainer's own
# evaluation seeds (run.eval_seed = 900 000 + k).
SEEDS = {"gate": 910_000, "iter": 920_000, "final": 930_000, "defence": 950_000,
         "ft": 960_000, "ft_final": 970_000}   # PPO fine-tune: checkpoint choice, final
SEED_SPAN = 10_000
PASS_TYPES = ("short_pass", "long_pass", "high_pass")


def seed_list(name: str, n: int) -> list[int]:
    assert n <= SEED_SPAN
    return [SEEDS[name] + k for k in range(n)]


def assert_disjoint(cfg: C.Config, n_collect_envs: int) -> None:
    collect = {cfg.env.seed * 1000 + k for k in range(n_collect_envs)}
    ranges = [range(s, s + SEED_SPAN) for s in SEEDS.values()]
    ranges.append(range(cfg.run.eval_seed, cfg.run.eval_seed + SEED_SPAN))
    for r in ranges:
        assert not collect & set(r), "collection seeds overlap an evaluation range"
    for a in range(len(ranges)):
        for b in range(a + 1, len(ranges)):
            assert set(ranges[a]).isdisjoint(ranges[b]), (ranges[a], ranges[b])


def eval_config(cfg: C.Config) -> C.Config:
    cfg = copy.deepcopy(cfg)
    cfg.env.fetch_first_touch = 0.0
    if cfg.env.scenario.startswith("11_vs_11"):       # imitation brief trap 3.1
        for key in DIFFICULTY:
            assert key in cfg.env.config, f"{key} missing: the engine's defaults are unequal"
    return cfg


DIFFICULTY = {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}


def match_config(cfg: C.Config) -> C.Config:
    """The checkpoint's settings moved to full matches against the game's AI at equal
    strength: 11_vs_11_stochastic, both teams at difficulty 0.95 (it also scales player
    stats), our players carry the ball themselves, zero instructions, the AI keeper."""
    cfg = copy.deepcopy(cfg)
    cfg.env.scenario = "11_vs_11_stochastic"
    # shaping_gamma only shapes the reward, not play; kept so a fine-tune's checkpoint
    # (potential-based terms, shaping_gamma == ppo.gamma) still passes the runner's check.
    keep = {k: cfg.env.config[k] for k in ("shaping_gamma",) if k in cfg.env.config}
    cfg.env.config = {**DIFFICULTY, **keep}
    cfg.env.ai_on_ball = False
    cfg.env.sampler = False
    cfg.env.keeper = "builtin"
    cfg.env.fetch_first_touch = 0.0
    return cfg


def scene_config(cfg: C.Config, scene: str) -> C.Config:
    assert scene in ("3v2", "11v11"), scene
    return match_config(cfg) if scene == "11v11" else eval_config(cfg)


def load_runner(path: str | Path, device: str = "cpu", scene: str | None = None):
    """(cfg, Runner) from a checkpoint.pt: its config (moved to `scene` if given) and its
    actor, critic and value norm. The model settings stay the checkpoint's."""
    from mappo.runner import Runner
    d = torch.load(path, map_location="cpu", weights_only=False)
    cfg = C.from_dict(d["config"])
    if scene is not None:
        cfg = scene_config(cfg, scene)
    cfg.run.init_from = ""
    cfg.run.device = device
    runner = Runner(cfg)
    for name, mod in (("actor", runner.actor), ("critic", runner.critic), ("value_norm", runner.vn)):
        mod.load_state_dict(d[name])
    return cfg, runner


def load_student(path: str | Path, device: str = "cpu"):
    """(cfg, Policy) from a checkpoint.pt: its config and actor (critic, value norm too)."""
    cfg, runner = load_runner(path, device)
    return cfg, runner.policy


def _retreat(moves_dx: np.ndarray, owner_before, present: np.ndarray) -> tuple[int, int]:
    """(retreating, moving) among our off-ball outfield players while we have the ball."""
    if owner_before[0] != 0:
        return 0, 0
    rows = present.copy()
    rows[0] = False
    if 0 <= owner_before[1] < N:
        rows[owner_before[1]] = False
    moving = rows & ~np.isnan(moves_dx)
    return int((moving & (moves_dx < 0)).sum()), int(moving.sum())


def paired_eval(cfg: C.Config, seeds: list[int], policy=None, greedy: bool = True,
                n_envs: int = 8, set_pieces_ai: bool = True, step_hook=None,
                extra_teacher=None) -> list[dict]:
    """One episode per seed. policy=None: the game's AI plays all our outfield players
    (teacher); else the student acts. set_pieces_ai: during set pieces (game_mode != 0, as
    of the last step) the student's outfield players are handed to the game's AI, which
    takes the restart. Set pieces are out of scope (imitation brief), and a policy that never
    learned them stalls a full match (2026-12-05: one free kick held 2,930 of 3,000 steps).
    step_hook(episode, info, present, actions): optional, called once per live step after the
    step's own counting (actions: the student's {head: int[11]} for that game, None for the
    teacher); it may add keys to the episode dict (mappo.defence_report).
    extra_teacher(obs) -> bool[E, 11]: optional, student only; more players handed to the AI
    this step (e.g. our defender nearest their carrier; smoke tests).
    Returns one dict per seed, in order."""
    from mappo.runner import alive_of, make_envs
    cfg = eval_config(cfg)
    assert cfg.model.stack_frames == 1
    teacher = policy is None
    n_envs = min(n_envs, len(seeds))
    envs = make_envs(cfg, n_envs, seeds[:n_envs])
    results: list[dict] = []
    try:
        for b in range(0, len(seeds), n_envs):
            batch = seeds[b:b + n_envs]
            pad = batch + [batch[-1]] * (n_envs - len(batch))
            obs = envs.reset(seeds=pad)
            live = np.ones(n_envs, bool)
            live[len(batch):] = False
            ep = [_episode(s) for s in pad]
            prev_cmd: list[np.ndarray | None] = [None] * n_envs
            pending: list[list[dict]] = [[] for _ in range(n_envs)]
            mode = np.zeros(n_envs, int)                  # game_mode after the last step
            while live.any():
                present = obs["present"]
                if teacher:
                    acts = {h: np.zeros((n_envs, N), np.int64) for h in ("move", "speed", "ball", "defend")}
                    acts["power"] = np.zeros((n_envs, N), np.float32)
                    t_mask = present.copy()
                    t_mask[:, 0] = False
                    nxt, rewards, term, trunc, infos = envs.step(acts, teacher=t_mask)
                else:
                    alive = alive_of(obs["actor"], present)
                    acts, _, _ = policy.act(obs["actor"], obs["state"], obs["masks"], present, alive,
                                            greedy=greedy)
                    # An all-False teacher changes nothing sent to the engine (tests/test_dagger.py)
                    # but adds the owner / commands / game_mode keys to info.
                    t_mask = np.zeros((n_envs, N), bool)
                    if set_pieces_ai:
                        t_mask = present & (mode != 0)[:, None]
                        t_mask[:, 0] = False
                    if extra_teacher is not None:
                        t_mask = t_mask | (np.asarray(extra_teacher(obs), bool) & present)
                        t_mask[:, 0] = False
                    nxt, rewards, term, trunc, infos = envs.step(acts, teacher=t_mask)
                for k in np.flatnonzero(live):
                    e, info = ep[k], infos[k]
                    e["steps"] += 1
                    e["set_piece_steps"] += int(mode[k] != 0)
                    mode[k] = int(info["game_mode"])
                    g = float(rewards["goal"][k, 1])          # a team term: any present slot
                    e["goals_for"] += int(g > 0)
                    e["goals_against"] += int(g < 0)
                    if teacher:
                        _teacher_step(e, info, obs["masks"]["ball"][k], present[k], prev_cmd[k],
                                      pending[k])
                        prev_cmd[k] = info["commands"]
                    else:
                        _student_step(e, info, acts, k, present[k])
                    if step_hook is not None:
                        step_hook(e, info, present[k],
                                  None if teacher else {h: acts[h][k] for h in acts})
                    if term[k] or trunc[k]:
                        e["outcome"] = info.get("outcome")
                        e["goal"] = int(e["outcome"] == "goal_for")
                        e["gd"] = e["goals_for"] - e["goals_against"]
                        if not teacher:
                            e["passes_completed"] = int(info["ball_stats"]["passes"]["completed"])
                        for p in pending[k]:
                            e["pass_unresolved"] += 1
                        pending[k] = []
                        live[k] = False
                        results.append(e)
                obs = nxt
    finally:
        envs.close()
    order = {s: i for i, s in enumerate(seeds)}
    results.sort(key=lambda e: order[e["seed"]])
    return results


def _episode(seed: int) -> dict:
    return {"seed": int(seed), "steps": 0, "outcome": None, "goal": 0,
            "goals_for": 0, "goals_against": 0, "gd": 0, "set_piece_steps": 0,
            "pass_requests": 0, "pass_strikes": 0, "passes_completed": 0,
            "shot_requests": 0,
            "ai_pass_choices": 0, "ai_pass_allowed": 0, "ai_pass_received": 0,
            "ai_pass_intercepted": 0, "pass_unresolved": 0, "ai_shot_choices": 0,
            "retreat": 0, "moving": 0}


def _student_step(e: dict, info: dict, acts: dict, k: int, present: np.ndarray) -> None:
    for ev in info.get("kicks", []):
        cls = KICK_CLASS.get(ev["button"])
        if ev["event"] == "pressed":
            e["pass_requests"] += int(cls == "pass")
            e["shot_requests"] += int(cls == "shot")
        elif ev["event"] == "left_foot" and cls == "pass":
            e["pass_strikes"] += 1
    owner = tuple(info["owner_before"])
    dx = np.full(N, np.nan)
    moved = ~info["overridden"] & (acts["move"][k] > 0)
    dx[moved] = [move_vector(int(m))[0] for m in acts["move"][k][moved]]
    r, m = _retreat(dx, owner, present)
    e["retreat"] += r
    e["moving"] += m


def _teacher_step(e: dict, info: dict, ball_mask: np.ndarray, present: np.ndarray,
                  prev: np.ndarray | None, pending: list[dict]) -> None:
    cmd = info["commands"]
    owner = tuple(info["owner"])
    for p in list(pending):                       # settle earlier passes on the new owner
        if owner[0] == 1:
            e["ai_pass_intercepted"] += 1
            pending.remove(p)
        elif owner[0] == 0 and owner[1] != p["slot"]:
            e["ai_pass_received"] += 1
            pending.remove(p)
    handed = info["teacher_handed"]
    if prev is not None:
        new = cmd[:, il.N_COL] > prev[:, il.N_COL]
        ft = cmd[:, il.FT_COL].astype(int)
        for i in np.flatnonzero(new & handed & (cmd[:, il.EXT_COL] == 0)):
            name = il.FUNCTION_TYPES[ft[i]]
            if name in PASS_TYPES:
                e["ai_pass_choices"] += 1
                e["ai_pass_allowed"] += int(ball_mask[i, BALL.index(name)])
                pending[:] = [p for p in pending if p["slot"] != i]   # a re-choice supersedes
                pending.append({"slot": int(i)})
            elif name == "shot":
                e["ai_shot_choices"] += 1
    dx = np.where(handed & (cmd[:, il.VEL_COL] >= il.V_IDLE), cmd[:, il.DX_COL], np.nan)
    r, m = _retreat(dx, tuple(info["owner_before"]), present)
    e["retreat"] += r
    e["moving"] += m


# --- summaries ----------------------------------------------------------------------------

def mean_se(x) -> dict:
    x = np.asarray(x, np.float64)
    se = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")
    return {"mean": float(x.mean()), "se": se, "n": int(len(x))}


def summary(eps: list[dict]) -> dict:
    outcomes = [e["outcome"] for e in eps]
    keys = ("goal", "gd", "goals_for", "goals_against", "steps", "set_piece_steps", "pass_requests", "pass_strikes", "passes_completed", "shot_requests",
            "ai_pass_choices", "ai_pass_allowed", "ai_pass_received", "ai_pass_intercepted",
            "ai_shot_choices")
    out = {k: mean_se([e[k] for e in eps]) for k in keys}
    out["outcomes"] = {o: outcomes.count(o) / len(eps) for o in sorted({o for o in outcomes if o})}
    mv = sum(e["moving"] for e in eps)
    out["retreat_share"] = sum(e["retreat"] for e in eps) / max(1, mv)
    out["totals"] = {k: int(sum(e[k] for e in eps)) for k in keys if k not in ("goal", "gd", "steps", "set_piece_steps")}
    return out


def paired(a: list[dict], b: list[dict], key: str = "goal") -> dict:
    assert [e["seed"] for e in a] == [e["seed"] for e in b], "not paired by seed"
    return mean_se([x[key] - y[key] for x, y in zip(a, b)])


def gate(student_ckpt: str, episodes: int = 200, n_envs: int = 8, out: Path | None = None,
         scene: str = "3v2") -> dict:
    """3v2: goal rate per attack; 11v11: goal difference per match (key "gd")."""
    cfg, policy = load_student(student_ckpt)
    cfg = scene_config(cfg, scene)
    assert_disjoint(cfg, cfg.env.n_envs)
    seeds = seed_list("gate", episodes)
    key = "gd" if scene == "11v11" else "goal"
    rows, speed = {}, {}
    for name, pol, greedy in (("student_greedy", policy, True), ("student_sampled", policy, False),
                              ("teacher", None, True)):
        t0 = time.time()
        rows[name] = paired_eval(cfg, seeds, pol, greedy=greedy, n_envs=n_envs)
        speed[name] = sum(e["steps"] for e in rows[name]) / (time.time() - t0)
    diff = paired(rows["teacher"], rows["student_greedy"], key)
    report = {"checkpoint": str(student_ckpt), "scene": scene, "scenario": cfg.env.scenario,
              "env_config": cfg.env.config, "metric": key, "seeds": [seeds[0], seeds[-1]],
              "fetch_first_touch": 0.0, "reseed": cfg.env.reseed,
              "strict_kick_mask": cfg.env.strict_kick_mask,
              "summary": {k: summary(v) for k, v in rows.items()},
              "teacher_minus_student": diff,
              "gate_passed": bool(diff["mean"] > 2 * diff["se"]),
              "env_steps_per_s": speed}
    if scene == "3v2":
        report["historical_student_goal_rate"] = 0.205
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "gate.json").write_text(json.dumps(report, indent=2))
        with open(out / "episodes.jsonl", "w") as f:
            for name, eps in rows.items():
                for e in eps:
                    f.write(json.dumps({"who": name, **e}) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True, help="the student's checkpoint.pt")
    p.add_argument("--gate", action="store_true", help="student (greedy, sampled) vs teacher")
    p.add_argument("--seeds", default="gate", choices=sorted(SEEDS))
    p.add_argument("--scene", default="3v2", choices=("3v2", "11v11"),
                   help="3v2: the checkpoint's own scene; 11v11: full matches, both teams 0.95")
    p.add_argument("--episodes", type=int, default=200, help="attacks (3v2) or matches (11v11)")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = a.out or Path("runs/dagger/eval") / stamp
    if a.gate:
        rep = gate(a.init, a.episodes, a.envs, out, a.scene)
    else:
        cfg, policy = load_student(a.init)
        cfg = scene_config(cfg, a.scene)
        eps = paired_eval(cfg, seed_list(a.seeds, a.episodes), policy, greedy=True, n_envs=a.envs)
        rep = {"checkpoint": a.init, "scene": a.scene, "seeds": a.seeds, "summary": summary(eps)}
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
