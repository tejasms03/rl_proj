"""Teach a KeeperNet to come for crosses by copying a hand-written rule, then keep PPO for the rest.

    PYTHONPATH=. python -m ppo.examples.bc_keeper_cross --init runs/keeper_v7_cross/keeper_u260.pt \\
        --out runs/keeper_bc/keeper_bc.pt --seeds 11 12 13 14 15 16 --episodes 40

Why: rewards alone (--approach-bonus 0.1 and 0.5) never taught the trained keeper to claim
crosses (about 10 balls won per 50 updates throughout), while a simple rule claims
0.12-0.17 per cross. The rule (ppo.keeper.catch_point): while the opponent's ball is loose
in our third, sprint (with keeper rush) to the first point on its flight where it is low
enough to catch and he can get there in time.

1. Collect (one process per seed, cross drill): the network plays; on "rule" steps (the
   opponent's ball loose in our third) the rule's choice is recorded as the label, and the
   rule's choice is played with probability --beta so the data reaches good positions.
   A sample of the other steps is kept too.
2. Train: cross-entropy towards the rule's move / speed / defend choices on rule steps,
   plus KL to the starting network on the other steps so his shot-stopping and the rest of
   his play stay as they were.

Result (2026-12-02, from keeper_v7_cross u260, 6 seeds x 100 crosses, 30 epochs): FAILED.
Matched the rule's speed 99%, direction only 33%. Cross claims 0.00 per cross (start
0.02, rule 0.12-0.17); shots drill save % fell from 47% to 15%. The rule's trigger (any
opponent ball loose in our third) also fires on shots, so it taught him to charge shots.
Next attempt needs a cross-only trigger (ball high, coming from a wide position) and the
KL term sampled from shots too.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

RULE_HEADS = ("move", "speed", "defend")


def rule_step(raw, last_team: int) -> bool:
    return (int(raw["ball_owned_team"]) == -1 and last_team == 1 and raw["ball"][0] < -0.33
            and int(raw["game_mode"]) == 0)


def rule_action(raw, masks0) -> dict[str, int]:
    from outfield.env.actions import METRES, direction_index
    from ppo.keeper import catch_point
    kx, ky = raw["left_team"][0][:2]
    tx, ty = catch_point(raw)
    k = direction_index(*(METRES * np.array([tx - kx, ty - ky])))
    return {"move": k if masks0["move"][k] else 0,
            "speed": 1 if masks0["speed"][1] else 0,
            "defend": 4 if masks0["defend"][4] else 0}


def collect(init: str, seed: int, episodes: int, beta: float, keep_other: float, out: str):
    import torch
    from grf_tools.keeper import KeeperNet, check_shot_position
    from grf_tools.keeper_drills import CrossLaunchHook
    from outfield.env import OutfieldEnv
    from ppo import TupleNet, act
    from ppo.vec import HookedEnv

    net = KeeperNet()
    net.load_state_dict(torch.load(init, map_location="cpu"))
    pol = TupleNet(net)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    base = OutfieldEnv("drill_keeper_cross", seed=seed, keeper="agent", sampler=None,
                       keeper_check=check_shot_position, config={"ball_magnet": True})
    env = HookedEnv(base, [CrossLaunchHook()])
    obs_r, lab, msk_r, obs_o, msk_o = [], [], [], [], []
    for ep in range(episodes):
        obs = env.reset(seed=seed) if ep == 0 else env.reset()
        last_team = -1
        while True:
            raw = base.raw_list[0]
            m0 = {h: v[0] for h, v in obs["masks"].items()}
            k, _, _ = act(pol, obs["actor"][:1], None, {h: v[:1] for h, v in obs["masks"].items()})
            a = {h: np.zeros(11, int) for h in obs["masks"]}
            a["power"] = np.zeros(11)
            for h in k:
                a[h][0] = k[h][0]
            if rule_step(raw, last_team):
                r = rule_action(raw, m0)
                obs_r.append(obs["actor"][0])
                lab.append([r[h] for h in RULE_HEADS])
                msk_r.append(np.concatenate([m0[h] for h in ("move", "speed", "ball", "defend")]))
                if rng.random() < beta:
                    for h in RULE_HEADS:
                        a[h][0] = r[h]
                    a["ball"][0] = 0
            elif rng.random() < keep_other:
                obs_o.append(obs["actor"][0])
                msk_o.append(np.concatenate([m0[h] for h in ("move", "speed", "ball", "defend")]))
            obs, _, term, trunc, info = env.step(a)
            team = int(info["raw"][0]["ball_owned_team"])
            if team != -1:
                last_team = team
            if term or trunc:
                break
    env.close()
    np.savez_compressed(out, obs_r=np.array(obs_r, np.float32), lab=np.array(lab, np.int64),
                        msk_r=np.array(msk_r, bool), obs_o=np.array(obs_o, np.float32),
                        msk_o=np.array(msk_o, bool))
    print(json.dumps({"seed": seed, "rule_steps": len(obs_r), "other_steps": len(obs_o)}))


def split_masks(flat):
    import torch
    from ppo.policy import HEADS
    from outfield.env.actions import HEADS as SIZES
    out, i = {}, 0
    for h in HEADS:
        out[h] = torch.as_tensor(flat[:, i:i + SIZES[h]])
        i += SIZES[h]
    return out


def train(init: str, files: list[str], out: str, epochs: int, lr: float, kl_coef: float, batch: int):
    import copy
    import torch
    from grf_tools.keeper import KeeperNet
    from ppo import TupleNet
    from ppo.distributions import ActionDist

    d = [np.load(f) for f in files]
    obs_r = torch.as_tensor(np.concatenate([x["obs_r"] for x in d]))
    lab = torch.as_tensor(np.concatenate([x["lab"] for x in d]))
    msk_r = split_masks(np.concatenate([x["msk_r"] for x in d]))
    obs_o = torch.as_tensor(np.concatenate([x["obs_o"] for x in d]))
    msk_o = split_masks(np.concatenate([x["msk_o"] for x in d]))
    print(f"rule steps {len(obs_r)}, other steps {len(obs_o)}", flush=True)

    net = KeeperNet()
    net.load_state_dict(torch.load(init, map_location="cpu"))
    pol, ref = TupleNet(net), TupleNet(copy.deepcopy(net)).eval()
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    with torch.no_grad():
        ref_logits, _, _ = ref(obs_o)
        ref_dist = ActionDist(ref_logits, msk_o)

    def agree():
        with torch.no_grad():
            lg, _, _ = pol(obs_r)
            dist = ActionDist(lg, msk_r)
            return {h: float((dist.cats[h].probs.argmax(-1) == lab[:, i]).float().mean())
                    for i, h in enumerate(RULE_HEADS)}

    print("before: picks the rule's choice", agree(), flush=True)
    n_r, n_o = len(obs_r), len(obs_o)
    for ep in range(epochs):
        pr, po = torch.randperm(n_r), torch.randperm(n_o)
        steps = max(n_r // batch, 1)
        tot_ce = tot_kl = 0.0
        for s in range(steps):
            ir = pr[s * batch:(s + 1) * batch]
            io = po[(s * batch) % n_o:(s * batch) % n_o + batch]
            lg, _, _ = pol(obs_r[ir])
            dist = ActionDist(lg, {h: v[ir] for h, v in msk_r.items()})
            ce = -sum(dist.cats[h].log_prob(lab[ir, i]) for i, h in enumerate(RULE_HEADS)).mean()
            lo, _, _ = pol(obs_o[io])
            new = ActionDist(lo, {h: v[io] for h, v in msk_o.items()})
            kl = sum(torch.distributions.kl_divergence(
                torch.distributions.Categorical(probs=ref_dist.cats[h].probs[io]), new.cats[h]).mean()
                for h in new.cats)
            loss = ce + kl_coef * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_ce += ce.item()
            tot_kl += kl.item()
        print(f"epoch {ep + 1}: copy loss {tot_ce / steps:.3f}  drift from start (KL) {tot_kl / steps:.4f}", flush=True)
    print("after: picks the rule's choice", agree(), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out)
    print("saved", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="KeeperNet weights to start from")
    p.add_argument("--out", required=True, help="where to save the new KeeperNet weights")
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13, 14, 15, 16])
    p.add_argument("--episodes", type=int, default=40, help="crosses per seed")
    p.add_argument("--beta", type=float, default=0.5, help="chance the rule plays on a rule step")
    p.add_argument("--keep-other", type=float, default=0.2, help="share of other steps kept for the KL term")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--kl-coef", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--child", nargs=2, help=argparse.SUPPRESS)  # seed outfile
    args = p.parse_args()

    if args.child:
        collect(args.init, int(args.child[0]), args.episodes, args.beta, args.keep_other, args.child[1])
        return

    data_dir = Path(args.out).parent / "bc_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    def run(seed):
        f = str(data_dir / f"seed{seed}.npz")
        cmd = [sys.executable, "-m", "ppo.examples.bc_keeper_cross", "--init", args.init, "--out", args.out,
               "--episodes", str(args.episodes), "--beta", str(args.beta), "--keep-other", str(args.keep_other),
               "--child", str(seed), f]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"seed {seed} failed:\n{r.stderr[-2000:]}")
        print(" ", r.stdout.strip().splitlines()[-1], flush=True)
        return f

    with ThreadPoolExecutor(args.jobs) as pool:
        files = list(pool.map(run, args.seeds))
    train(args.init, files, args.out, args.epochs, args.lr, args.kl_coef, args.batch)


if __name__ == "__main__":
    main()
