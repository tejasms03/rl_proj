"""Record the scripted 3v3 attack with every reward term drawn on screen.

    PYTHONPATH=. python rewards_video.py --seeds 1 2 3

Writes out/outfield/rewards/seed<N>.mp4 and prints each attack's totals.
The numbers belong to this recorded run only: a rendered game plays
differently from a headless one with the same seed (docs/CONTEXT.md §7.5).
"""

import argparse
import importlib.util
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

# Load rewards.py by path: it needs only numpy.
_spec = importlib.util.spec_from_file_location("rewards", Path(__file__).parent / "outfield/env/rewards.py")
rw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rw)

YELLOW, WHITE, GREY = (255, 230, 0), (240, 240, 240), (170, 170, 170)


def panel(img, step_terms: dict, totals: dict):
    """Reward table, right side under the top bar: term, this step, running total."""
    import cv2
    x0, y0, line = 900, 44, 22
    rows = list(step_terms) + ["TOTAL"]
    box = img[y0:y0 + line * (len(rows) + 1) + 10, x0:1280]
    box[:] = (box * 0.35).astype(np.uint8)
    put = lambda s, x, y, c: cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)  # noqa: E731
    for text, dx in (("reward", 10), ("this step", 150), ("total", 270)):
        put(text, x0 + dx, y0 + 18, GREY)
    step_all = dict(step_terms, TOTAL=sum(step_terms.values()))
    total_all = dict(totals, TOTAL=sum(totals.values()))
    for n, name in enumerate(rows):
        y = y0 + 18 + line * (n + 1)
        colour = YELLOW if abs(step_all[name]) > 1e-9 else WHITE
        put(f"{name:<14s}", x0 + 10, y, colour)
        put(f"{step_all[name]:+.4f}", x0 + 150, y, colour)
        put(f"{total_all[name]:+.3f}", x0 + 270, y, WHITE)
    return img


def record(seed: int, folder: Path) -> dict:
    import gfootball.env as football_env
    from outfield.config import STEP_S, TRAINING_CONFIG
    from outfield.env.possession import Possession
    from outfield.scripted import overlay, play, scene

    env = football_env.create_environment(
        scene.NAME, representation="raw", render=False, number_of_left_players_agent_controls=4,
        other_config_options={**TRAINING_CONFIG, "game_engine_random_seed": seed})
    script, possession, rewards = play.TrianglePlay(), Possession(), rw.Rewards()
    present = np.zeros(11, bool)
    present[:4] = True
    obs = env.reset()
    possession(obs[0])
    env.render(mode="rgb_array")
    folder.mkdir(parents=True, exist_ok=True)
    writer = overlay.VideoWriter(folder / f"seed{seed}.mp4")
    totals, steps, done = {}, 0, False
    try:
        while not done:
            kicks_before = len(script.log)
            actions = script.actions(obs)
            sent = {i: play.action_name(a) for i, a in enumerate(actions)}
            prev, owner_prev = obs[0], possession.team
            obs, _, done, _ = env.step(actions)
            steps += 1
            possession(obs[0])
            shots = [i for _, i, button, _ in script.log[kicks_before:] if button in ("shot", "curl_shot", "chip")]
            terms = rewards(prev, obs[0], owner_prev, possession.team, present, shots=shots)
            step_terms = {k: float(v[1]) for k, v in terms.items()}  # player 1's view of each term
            for k, v in step_terms.items():
                totals[k] = totals.get(k, 0.0) + v
            img = overlay.annotate(env.render(mode="rgb_array"), obs[0], script.intent, sent,
                                   steps * STEP_S, "scripted")
            writer.proc.stdin.write(np.ascontiguousarray(panel(img, step_terms, totals), dtype=np.uint8).tobytes())
    finally:
        writer.close()
        env.close()
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = parser.parse_args()
    out = Path("out/outfield/rewards")
    for seed in args.seeds:
        t = record(seed, out)
        print(f"seed {seed}: " + "  ".join(f"{k}={v:+.3f}" for k, v in t.items())
              + f"  TOTAL={sum(t.values()):+.3f}  -> {out}/seed{seed}.mp4")
