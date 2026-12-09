"""Why do scripted passes sometimes never strike the ball, and does the env count them as passes?
A scripted check, no training (follow-up to pass_power_check, Test 1a).

    python -m outfield.scripted.pass_strike_check

Same scene and seeds as pass_power_check (3v2_support env, fetch_first_touch 1.0, seeds 900000+).
Jobs, each in its own process (one engine per process):
    first     p = 0.2, short pass pressed on the first step one of ours is the raw owner (Test 1a);
              a step-by-step timeline of every seed from the first touch to the outcome
    delayed   p = 0.2, the press waits until the ball is within READY_M of the passer and in front
              of him (ahead of his running direction, or he is nearly still), at most READY_S after
              the first touch, then presses anyway. While waiting he walks at the ball.
    first_p0  p = 0.0, as first: the slowest real strikes, for the fix's speed threshold
    touches   run-5 greedy episodes (its own env config): the ball's speed every time it leaves one
              of ours with no kick pending (dribble touches), for the same threshold

Ball speed "away" = the ball's velocity relative to the passer, along passer -> ball (m/s, + away).
A strike is a jump of > 4 m/s in the ball's velocity with the passer within 2 m (pass_power_check).

Output (runs/checks/): pass_strike_<date>.csv (one row per episode), pass_strike_<date>_timeline.csv
(one row per step), pass_strike_<date>_touches.csv (dribble touches and kicks of the run-5 policy).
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

from outfield.scripted.pass_power_check import (CHECKPOINT, KEEP_M, KEEP_S, MAX_STEPS, SCALE, SEED0,
                                                STEP_S, STRIKE_DV, STRIKE_NEAR_M, STRIKE_WINDOW,
                                                _env, _idle, _load_policy, _metres, _target,
                                                _velocity)

warnings.filterwarnings("ignore")

READY_M, READY_S = 1.0, 1.0
FRONT_DEG = 90.0          # in front: the ball within this angle of his running direction
STILL_MPS = 0.5           # ...or he is slower than this
EP_FIELDS = ("job", "seed", "button", "power", "touch_step", "press_step", "press_delay_s", "press_reason",
             "press_d_m", "press_away_mps", "press_ball_mps", "press_front", "press_def_m",
             "fetch_at_press", "left_foot", "left_foot_step", "left_foot_away_mps",
             "left_foot_ball_mps", "left_foot_rel_mps", "struck", "strike_step", "launch_mps", "expired", "result",
             "outcome", "attempted", "pass_fail", "kept")
TL_FIELDS = ("job", "seed", "t", "owner", "passer_d_m", "ball_mps", "away_mps", "front",
             "def_d_m", "windup", "events", "fetch", "overridden")
TOUCH_FIELDS = ("seed", "t", "slot", "kind", "button", "ball_mps", "away_mps", "rel_mps", "player_mps",
                "theirs_m")


def _player_velocity(raw, i: int) -> np.ndarray:
    return np.asarray(raw["left_team_direction"][i], np.float64)[:2] * SCALE / STEP_S


def _rel(raw, i: int) -> tuple[float, float, float, bool]:
    """Passer i vs the ball: distance (m), ball speed (m/s), speed away from him (m/s), in front."""
    me, ball = _metres(raw["left_team"][i]), _metres(raw["ball"])
    gap = ball - me
    d = float(np.linalg.norm(gap))
    vb, vp = _velocity(raw), _player_velocity(raw, i)
    u = gap / d if d > 1e-6 else np.zeros(2)
    away = float(np.dot(vb - vp, u))
    sp = float(np.linalg.norm(vp))
    front = bool(sp < STILL_MPS or d < 1e-6 or
                 np.dot(vp, gap) / (sp * d) >= math.cos(math.radians(FRONT_DEG)))
    return d, float(np.linalg.norm(vb)), away, front


def _rel_mps(raw, i: int) -> float:
    """|ball velocity - player velocity| (m/s)."""
    return float(np.linalg.norm(_velocity(raw) - _player_velocity(raw, i)))


def _defender_d(raw) -> float:
    ball = _metres(raw["ball"])
    them = np.asarray(raw["right_team"], np.float64)[1:, :2] * SCALE  # outfield only
    return float(np.min(np.linalg.norm(them - ball, axis=1))) if len(them) else float("nan")


def pass_episode(env, job: str, seed: int, p: float, delayed: bool, timeline: list,
                 button: str = "short_pass", retouch: bool = False) -> dict:
    from outfield.env.actions import BALL, _nearest_to_ball, direction_index
    obs = env.reset(seed=seed)
    raw = env.raw_list[0]
    n = env.n_left
    ball0 = _metres(raw["ball"])
    support = min(range(2, n), key=lambda i: float(np.linalg.norm(_metres(raw["left_team"][i]) - ball0)))
    ad, terms = env.adapter, env.reward_terms
    row = {k: "" for k in EP_FIELDS}
    row.update(job=job, seed=seed, power=p, button=button, left_foot=0, struck=0, expired=0, result="no_press",
               attempted=0, pass_fail=0.0)
    passer = recv = -1
    touch = press = None
    gap_seen = False             # retouch: the ball has been off him since the first touch
    left = settled = False
    keep_until = None
    for t in range(MAX_STEPS):
        raw = env.raw_list[0]
        owner = (int(raw["ball_owned_team"]), int(raw["ball_owned_player"]))
        fetch_on = bool(ad.fetch_first_touch and not (ad.touched or owner[0] == 0))
        fetcher = _nearest_to_ball(raw, env.present, n)[0] if fetch_on else -1
        if touch is None and owner[0] == 0:
            touch, passer = t, owner[1]
            recv = _target(raw, passer, support, n)
            row["touch_step"] = t
        acts = _idle()
        if touch is not None and press is None:
            d, vb, away, front = _rel(raw, passer)
            waited = (t - touch) * STEP_S
            gap_seen |= owner != (0, passer)
            ready = (owner == (0, passer) and gap_seen) if retouch else (d <= READY_M and front)
            if not (delayed or retouch) or ready or waited >= READY_S:
                me, you = _metres(raw["left_team"][passer]), _metres(raw["left_team"][recv])
                acts["ball"][passer] = BALL.index(button)
                acts["move"][passer] = direction_index(*(you - me))
                acts["power"][passer] = p
                press = t
                row.update(press_step=t, press_delay_s=round(waited, 2),
                           press_reason="first_owner" if not (delayed or retouch) else ("ready" if ready else "timeout"),
                           press_d_m=d, press_away_mps=away, press_ball_mps=vb, press_front=int(front),
                           press_def_m=_defender_d(raw), fetch_at_press=int(fetcher == passer),
                           result="not_kicked")
                if not obs["masks"]["ball"][passer, BALL.index(button)]:
                    row["press_reason"] += "_masked"
            else:                                   # waiting: walk at the ball
                gap = _metres(raw["ball"]) - _metres(raw["left_team"][passer])
                acts["move"][passer] = direction_index(*gap)
        windup = ad.kicks[passer].steps if passer in ad.kicks else ""
        obs, rewards, term, trunc, info = env.step(acts)
        raw2 = info["raw"][0]
        owner2 = (int(raw2["ball_owned_team"]), int(raw2["ball_owned_player"]))
        row["pass_fail"] += float(rewards["pass_fail"].min())   # <= 0, same for every present slot
        evs = [e for e in info["kicks"] if e["slot"] == passer]
        for e in evs:
            if e["event"] == "left_foot" and not left and press is not None:
                left = True
                # the adapter decided this from the raw before the step (`raw`)
                _, vb, away, _ = _rel(raw, passer)
                row.update(left_foot=1, left_foot_step=t, left_foot_away_mps=away, left_foot_ball_mps=vb,
                           left_foot_rel_mps=_rel_mps(raw, passer))
            if e["event"] == "expired":
                row["expired"] = 1
        if press is not None and not row["struck"] and t - press <= STRIKE_WINDOW:
            near = np.linalg.norm(_metres(raw["ball"]) - _metres(raw["left_team"][passer]))
            if (np.linalg.norm(_velocity(raw2) - _velocity(raw)) > STRIKE_DV and near <= STRIKE_NEAR_M
                    and owner2[0] != 1):
                row.update(struck=1, strike_step=t, launch_mps=float(np.linalg.norm(_velocity(raw2))))
        if touch is not None:
            d, vb, away, front = _rel(raw2, passer)
            timeline.append(dict(job=job, seed=seed, t=t, owner=f"{owner2[0]}:{owner2[1]}", passer_d_m=round(d, 2),
                                 ball_mps=round(vb, 2), away_mps=round(away, 2), front=int(front),
                                 def_d_m=round(_defender_d(raw2), 2), windup=windup,
                                 events=" ".join(e["event"] for e in evs),
                                 fetch=int(fetcher == passer), overridden=int(info["overridden"][passer])))
        if left and not settled and (terms.pass_from is None or term or trunc):
            settled = True
            if rewards["pass"].max() > 0:
                row["result"] = "completed"
                keep_until = t + int(KEEP_S / STEP_S)
            elif rewards["pass_fail"].min() < 0:
                row["result"] = ("out_of_play" if int(raw2["game_mode"]) != 0 else
                                 "intercepted" if owner2[0] == 1 else "other")
            else:
                row["result"] = "other"
        if term or trunc:
            row["outcome"] = info["outcome"] or ("time" if trunc else "")
            if keep_until is not None and row["kept"] == "":
                row["kept"] = 0
            break
        if keep_until is not None and t >= keep_until:
            near = np.linalg.norm(_metres(raw2["ball"]) - _metres(raw2["left_team"][recv]))
            row["kept"] = int(owner2[0] == 0 or (owner2[0] == -1 and near <= KEEP_M))
            row["outcome"] = "stopped"
            break
        if press is not None and not left and t - press > STRIKE_WINDOW and passer not in ad.kicks:
            row["outcome"] = "kick_expired"
            break
    row["attempted"] = terms.passes["attempted"]
    return row


def run_passes(job: str, seeds: list[int], p: float, delayed: bool, buttons=("short_pass",),
               retouch: bool = False):
    env = _env(1.0)
    timeline: list = []
    try:
        rows = [pass_episode(env, job, s, p, delayed, timeline, b, retouch) for b in buttons for s in seeds]
    finally:
        env.close()
    return rows, timeline


def run_touches(seeds: list[int], checkpoint: str) -> list[dict]:
    """Run-5 greedy: every time the ball leaves one of ours (raw owner -> nobody), its speed;
    kind 'kick' if he had a kick pending (pressed, not yet left_foot / expired), else 'touch'."""
    import torch

    from mappo.runner import FrameStack, alive_of
    from outfield.env.env import OutfieldEnv
    torch.manual_seed(SEED0)
    cfg, _, policy = _load_policy(checkpoint)
    engine = {**cfg.env.config, "ss_difficulty": cfg.env.difficulty}
    env = OutfieldEnv(cfg.env.scenario, seed=SEED0, ai_on_ball=cfg.env.ai_on_ball,
                      fetch_first_touch=cfg.env.fetch_first_touch, no_dribble=cfg.env.no_dribble,
                      keeper=cfg.env.keeper, sampler=None, config=engine)
    out = []
    try:
        for s in seeds:
            obs = env.reset(seed=s)
            stack = FrameStack(max(1, cfg.model.stack_frames), obs["actor"][None])
            for t in range(MAX_STEPS):
                raw = env.raw_list[0]
                before = (int(raw["ball_owned_team"]), int(raw["ball_owned_player"]))
                present = obs["present"][None]
                acts, _, _ = policy.act(stack.view(), obs["state"][None],
                                        {h: m[None] for h, m in obs["masks"].items()},
                                        present, alive_of(obs["actor"][None], present), greedy=True)
                obs, _, term, trunc, info = env.step({h: v[0] for h, v in acts.items()})
                raw2 = info["raw"][0]
                if before[0] == 0 and int(raw2["ball_owned_team"]) == -1:
                    i = before[1]
                    kick = env.adapter.kicks.get(i)
                    _, vb, away, _ = _rel(raw2, i)
                    out.append(dict(seed=s, t=t, slot=i, kind="kick" if kick else "touch",
                                    button=kick.button if kick else "", ball_mps=round(vb, 2),
                                    away_mps=round(away, 2), rel_mps=round(_rel_mps(raw2, i), 2),
                                    theirs_m=round(_defender_d(raw2), 2),
                                    player_mps=round(float(np.linalg.norm(_player_velocity(raw2, i))), 2)))
                stack.push(obs["actor"][None], np.array([term or trunc]))
                if term or trunc:
                    break
    finally:
        env.close()
    return out


def _job(args):
    name, seeds, checkpoint = args
    if name == "touches":
        return name, [], [], run_touches(seeds, checkpoint)
    if name == "buttons":   # every kick at p = 0, pressed on the first owner step: slowest real strikes
        from outfield.env.actions import BALL
        rows, _ = run_passes(name, seeds, 0.0, False, BALL[1:])
        return name, rows, [], []
    p = 0.0 if name == "first_p0" else 0.2
    rows, tl = run_passes(name, seeds, p, delayed=name == "delayed", retouch=name == "retouch")
    return name, rows, tl, []


def _q(v, qs=(0, 50, 90, 100)):
    v = np.asarray([x for x in v if x != "" and np.isfinite(x)], float)
    return "n/a" if not len(v) else " / ".join(f"{np.percentile(v, q):.1f}" for q in qs)


def report(rows: list[dict], touches: list[dict]) -> str:
    first = [r for r in rows if r["job"] == "first"]
    bad = [r for r in first if not r["struck"]]
    good = [r for r in first if r["struck"]]
    lines = [f"## Test 1a seeds that never struck: {len(bad)} of {len(first)} (p = 0.2, press on first owner step)",
             "min / median / p90 / max at the press, never-struck vs struck:"]
    for key, label in (("press_d_m", "passer-ball distance (m)"), ("press_away_mps", "ball away from him (m/s)"),
                       ("press_ball_mps", "ball speed (m/s)"), ("press_def_m", "nearest defender to ball (m)"),
                       ("press_step", "press step (= first touch step)")):
        lines.append(f"- {label}: {_q([r[key] for r in bad])}  vs  {_q([r[key] for r in good])}")
    lines.append(f"- ball in front at the press: {sum(r['press_front'] for r in bad)}/{len(bad)} vs "
                 f"{sum(r['press_front'] for r in good)}/{len(good)}; fetch still overriding the passer at "
                 f"the press: {sum(r['fetch_at_press'] for r in bad)}/{len(bad)}")
    lf = [r for r in bad if r["left_foot"]]
    lines.append(f"- left_foot emitted though never struck: {len(lf)}/{len(bad)}, after "
                 f"{_q([(r['left_foot_step'] - r['press_step']) * STEP_S for r in lf])} s; "
                 f"pass attempts counted {sum(r['attempted'] for r in bad)}, pass_fail paid in "
                 f"{sum(r['pass_fail'] < 0 for r in bad)} (total {sum(r['pass_fail'] for r in bad):.1f} at the logged -0.3); "
                 f"kick expired instead: {sum(r['expired'] for r in bad)}")
    lines.append(f"- outcomes: " + ", ".join(f"{k} {sum(r['result'] == k for r in bad)}"
                                             for k in ("intercepted", "out_of_play", "completed", "other")))
    # Speeds at left_foot: false (never struck) vs real.
    real = [r for r in rows if r["job"] in ("first", "first_p0") and r["struck"] and r["left_foot"]]
    early = [r for r in real if r["left_foot_step"] < r["strike_step"]]
    lines += ["", "## Ball speed at the left_foot event (min / median / p90 / max)",
              f"- never struck (false):   away {_q([r['left_foot_away_mps'] for r in lf])}, "
              f"abs {_q([r['left_foot_ball_mps'] for r in lf])}",
              f"- struck, p 0 and 0.2:    away {_q([r['left_foot_away_mps'] for r in real])}, "
              f"abs {_q([r['left_foot_ball_mps'] for r in real])}  (left_foot before the strike: {len(early)})"]
    bt = [r for r in rows if r["job"] == "buttons"]
    for b in dict.fromkeys(r["button"] for r in bt):
        rs = [r for r in bt if r["button"] == b]
        st = [r for r in rs if r["struck"] and r["left_foot"]]
        fa = [r for r in rs if r["left_foot"] and not r["struck"]]
        lines.append(f"- {b} at p 0: struck {len(st)}/{len(rs)}, abs at left_foot {_q([r['left_foot_ball_mps'] for r in st])}, "
                     f"rel {_q([r['left_foot_rel_mps'] for r in st])}; false left_foot {len(fa)}, "
                     f"abs {_q([r['left_foot_ball_mps'] for r in fa])}, rel {_q([r['left_foot_rel_mps'] for r in fa])}")
    tt = [x for x in touches if x["kind"] == "touch"]
    kk = [x for x in touches if x["kind"] == "kick"]
    lines += [f"- run-5 dribble touches ({len(tt)}): away {_q([x['away_mps'] for x in tt])}, "
              f"abs {_q([x['ball_mps'] for x in tt])}, rel {_q([x['rel_mps'] for x in tt])}, "
              f"player speed {_q([x['player_mps'] for x in tt])}, nearest opponent to ball {_q([x['theirs_m'] for x in tt])}",
              f"- run-5 kicks pending as the ball left ({len(kk)}): away {_q([x['away_mps'] for x in kk])}"]
    lines += ["", "## Delayed press (p = 0.2): pressed / struck / completed / receiver kept it 1 s",
              "| Press | Seeds | Pressed | Struck | Completed | Receiver kept it | Press delay (s) | d at press (m) |",
              "|---|---|---|---|---|---|---|---|"]
    for job, label in (("first", "first owner step (Test 1a)"), ("delayed", "ball ≤ 1 m and in front, ≤ 1 s"),
                       ("retouch", "his next touch (walks at the ball), ≤ 1 s")):
        rs = [r for r in rows if r["job"] == job]
        if not rs:
            continue
        comp = [r for r in rs if r["result"] == "completed"]
        lines.append(f"| {label} | {len(rs)} | {sum(r['press_step'] != '' for r in rs)} | {sum(r['struck'] for r in rs)} | "
                     f"{len(comp)} | {sum(int(r['kept'] or 0) for r in comp)}/{len(comp)} | "
                     f"{np.mean([r['press_delay_s'] for r in rs if r['press_delay_s'] != '']):.2f} | "
                     f"{np.mean([r['press_d_m'] for r in rs if r['press_d_m'] != '']):.2f} |")
    for dl in ([r for r in rows if r["job"] == j] for j in ("delayed", "retouch")):
        if not dl:
            continue
        by = {}
        for r in dl:
            by.setdefault(r["press_reason"], []).append(r)
        lines.append(f"{dl[0]['job']}, by why he pressed: " + "; ".join(
            f"{k}: {len(v)} pressed, {sum(r['struck'] for r in v)} struck" for k, v in sorted(by.items())))
        lines.append(f"{dl[0]['job']}, seeds that failed in Test 1a: struck {sum(r['struck'] for r in dl if r['seed'] in {b['seed'] for b in bad})}"
                     f"/{len(bad)}, completed {sum(r['result'] == 'completed' for r in dl if r['seed'] in {b['seed'] for b in bad})}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--touch-episodes", type=int, default=100)
    p.add_argument("--seed0", type=int, default=SEED0)
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    seeds = [a.seed0 + k for k in range(a.episodes)]
    jobs = [(name, seeds, a.checkpoint) for name in ("first", "delayed", "retouch", "first_p0", "buttons")]
    if a.touch_episodes > 0:
        jobs.append(("touches", [a.seed0 + k for k in range(a.touch_episodes)], a.checkpoint))
    rows, timeline, touches = [], [], []
    with mp.get_context("spawn").Pool(len(jobs), maxtasksperchild=1) as pool:
        for name, r, tl, tc in pool.imap_unordered(_job, jobs):
            rows += r
            timeline += tl
            touches += tc
    order = {"first": 0, "delayed": 1, "retouch": 2, "first_p0": 3, "buttons": 4}
    rows.sort(key=lambda r: (order[r["job"]], r["seed"]))
    timeline.sort(key=lambda r: (order[r["job"]], r["seed"], r["t"]))
    out = Path(a.out or f"runs/checks/pass_strike_{dt.date.today():%Y%m%d}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    for path, fields, data in ((out, EP_FIELDS, rows),
                               (out.with_name(out.stem + "_timeline.csv"), TL_FIELDS, timeline),
                               (out.with_name(out.stem + "_touches.csv"), TOUCH_FIELDS, touches)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
    print(f"wrote {out} (+ _timeline, _touches)\n")
    print(report(rows, touches))


if __name__ == "__main__":
    main()
