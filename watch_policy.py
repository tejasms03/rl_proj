"""Record the trained network playing, with the reward terms on screen.

    python watch_policy.py                       # newest checkpoint under runs/
    python watch_policy.py --episodes 5 --greedy
    python watch_policy.py --checkpoint runs/3v3_attack/<run>/checkpoint.pt

Loads a checkpoint written by `python -m mappo.run`, plays its scenario in
one game through the env wrapper and writes an MP4 next to the checkpoint.
The network acts exactly as in mappo/evaluate.py. Rendered games don't replay
headless ones, so goal rates come from `python -m mappo.evaluate`, not from here.
"""

import argparse
import glob
import os
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

YELLOW, WHITE, GREY = (255, 230, 0), (240, 240, 240), (150, 150, 150)
OWNER = {0: "ours", 1: "theirs", -1: "loose"}


def newest_checkpoint() -> str | None:
    files = glob.glob("runs/*/*/checkpoint.pt")
    return max(files, key=os.path.getmtime) if files else None


def draw(frame, raw, header, step_terms, totals, trained_on, banner=None):
    """Top bar, the reward table (terms the run trains on in white, the rest
    grey) and the mini-pitch. banner: big text for the end of an attack."""
    import cv2
    from outfield.scripted import overlay

    img = cv2.resize(frame, overlay.SIZE, interpolation=cv2.INTER_AREA)
    put = lambda s, x, y, c, sc=0.5, th=1: cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, c, th, cv2.LINE_AA)  # noqa: E731

    def shade(x0, y0, x1, y1):
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)

    shade(560, 0, 1280, 34)
    put(header, 572, 23, WHITE, 0.6)

    x0, y0, line = 880, 44, 22
    rows = list(step_terms)
    shade(x0, y0, 1280, y0 + line * (len(rows) + 2) + 10)
    for text, dx in (("reward", 10), ("this step", 170), ("total", 290)):
        put(text, x0 + dx, y0 + 18, GREY)
    for n, name in enumerate(rows):
        y = y0 + 18 + line * (n + 1)
        base = WHITE if name in trained_on else GREY
        colour = YELLOW if abs(step_terms[name]) > 1e-9 else base
        put(name, x0 + 10, y, colour)
        put(f"{step_terms[name]:+.4f}", x0 + 170, y, colour)
        put(f"{totals[name]:+.3f}", x0 + 290, y, base)
    put("white = terms this run trains on", x0 + 10, y0 + 18 + line * (len(rows) + 1), GREY, 0.42)
    if banner:
        shade(340, 300, 940, 380)
        put(banner, 370, 352, YELLOW, 1.1, 2)
    overlay._map(img, raw)
    return img


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", help="default: the newest runs/*/*/checkpoint.pt")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--greedy", action="store_true", help="always the most likely action (default: sample)")
    args = parser.parse_args()

    import torch

    from mappo import config as C
    from mappo.runner import FrameStack, Policy, Runner, alive_of
    from outfield.config import STEP_S
    from outfield.env import OutfieldEnv
    from outfield.scripted import overlay

    ckpt = args.checkpoint or newest_checkpoint()
    if not ckpt or not os.path.exists(ckpt):
        raise SystemExit("No checkpoint found. A run writes checkpoint.pt when it ends (and every 20 minutes).")
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = C.from_dict(saved["config"])
    runner = Runner(cfg)
    runner.load(ckpt, restore_env=False)
    policy = Policy(runner.actor, runner.critic, runner.vn, runner.device)
    trained_on = set(runner.mixer.keys)
    print(f"checkpoint: {ckpt}  (update {saved['update']}, {saved['env_steps']} steps, scenario {cfg.env.scenario})")

    engine = {**cfg.env.config}
    if cfg.env.scenario.startswith("ss_"):
        engine.setdefault("ss_difficulty", cfg.env.difficulty)
    extra = {}
    if hasattr(cfg.env, "fetch_first_touch"):  # newer trainer: a script may walk our player to the ball first
        extra["fetch_first_touch"] = cfg.env.fetch_first_touch
    env = OutfieldEnv(cfg.env.scenario, seed=args.seed, ai_on_ball=cfg.env.ai_on_ball, keeper=cfg.env.keeper,
                      sampler="default" if cfg.env.sampler else None, config=engine, **extra)
    obs = env.reset()
    env._env.render(mode="rgb_array")  # rendering on from the first step
    stack = FrameStack(max(1, cfg.model.stack_frames), obs["actor"][None])
    path = Path(ckpt).parent / f"watch_update{saved['update']}{'_greedy' if args.greedy else ''}.mp4"
    writer = overlay.VideoWriter(path)
    write = lambda img: writer.proc.stdin.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())  # noqa: E731
    episode, steps, totals, outcomes = 0, 0, {}, []
    try:
        while episode < args.episodes:
            present = obs["present"][None]
            acts, _, _ = policy.act(stack.view(), obs["state"][None], {h: m[None] for h, m in obs["masks"].items()},
                                    present, alive_of(obs["actor"][None], present), greedy=args.greedy)
            obs, rewards, term, trunc, info = env.step({h: a[0] for h, a in acts.items()})
            steps += 1
            done = bool(term or trunc)
            step_terms = {k: float(v[1]) for k, v in rewards.items()}  # slot 1: our first outfield player
            for k, v in step_terms.items():
                totals[k] = totals.get(k, 0.0) + v
            raw = info["raw"][0]
            header = (f"{steps * STEP_S:5.1f} s   attack {episode + 1} of {args.episodes}   "
                      f"ball: {OWNER[env.possession.team]}   update {saved['update']}")
            frame = env._env.render(mode="rgb_array")
            write(draw(frame, raw, header, step_terms, totals, trained_on))
            if done:
                outcomes.append(info["outcome"])
                end = draw(frame, raw, header, step_terms, totals, trained_on, banner=f"END: {info['outcome']}")
                for _ in range(15):  # hold the last frame 1.5 s
                    write(end)
                print(f"attack {episode + 1}: {info['outcome']} after {steps * STEP_S:.1f} s   "
                      + "  ".join(f"{k}={v:+.3f}" for k, v in totals.items()))
                episode, steps, totals = episode + 1, 0, {}
                if episode < args.episodes:
                    obs = env.reset()
            stack.push(obs["actor"][None], np.array([done]))
    finally:
        writer.close()
        env.close()
    print(f"outcomes: {outcomes}\nvideo: {path}")


if __name__ == "__main__":
    main()
