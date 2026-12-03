"""Record a game through the env wrapper with rewards and duties drawn on screen.

    PYTHONPATH=. python rewards_match_video.py --seconds 40 --seed 1
    PYTHONPATH=. python rewards_match_video.py --scenario lab_attack --seconds 20

No network plays here: every outfield player of ours sprints to the spot his
duty heads for (info["duty_target"]) and the game's AI plays the ball when we
have it (ai_on_ball). The instructions come from the wrapper's sampler.
Writes out/outfield/rewards/match_<scenario>_seed<N>.mp4. Rendered runs
don't replay headless ones (docs/CONTEXT.md §7.5).
"""

import argparse
import math
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

YELLOW, WHITE, GREY, GREEN, RED = (255, 230, 0), (240, 240, 240), (170, 170, 170), (110, 220, 110), (255, 110, 110)
METRES = np.array([54.4, -83.6])  # raw pitch units -> metres, +y up the screen
OWNER = {0: "ours", 1: "theirs", -1: "loose"}


def toward(src, dst) -> int:
    """Move-head index (1..16) of the direction from src to dst, both in metres."""
    d = dst - src
    return int(round(math.atan2(d[1], d[0]) / (2 * math.pi / 16))) % 16 + 1


def follow_duties(raw, target, present) -> dict:
    """Outfield players sprint to their duty's target spot; no target: stand still."""
    pos = np.asarray(raw["left_team"])[:, :2] * METRES
    a = {k: np.zeros(11, dtype=int) for k in ("move", "speed", "ball", "defend")}
    a["power"] = np.zeros(11, np.float32)
    if target is None:
        return a
    for i in range(1, len(pos)):
        if present[i] and np.isfinite(target[i]).all() and np.linalg.norm(target[i] - pos[i]) > 1.0:
            a["move"][i], a["speed"][i] = toward(pos[i], target[i]), 1
    return a


def draw(frame, raw, seconds, plan, owner, step_terms, totals, duty_rows):
    """duty_rows: (slot, duty code, ok (1 / 0 / NaN), duty reward so far) per outfield player."""
    import cv2
    from outfield.scripted import overlay

    img = cv2.resize(frame, overlay.SIZE, interpolation=cv2.INTER_AREA)
    put = lambda s, x, y, c, sc=0.5: cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, c, 1, cv2.LINE_AA)  # noqa: E731

    def shade(x0, y0, x1, y1):
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)

    shade(640, 0, 1280, 34)
    put(f"{seconds:5.1f} s   plan: {plan}   ball: {OWNER[owner]}", 652, 23, WHITE, 0.6)

    # Team terms: this step and so far.
    x0, y0, line = 880, 44, 22
    rows = list(step_terms) + ["TEAM TOTAL"]
    shade(x0, y0, 1280, y0 + line * (len(rows) + 1) + 10)
    for text, dx in (("team reward", 10), ("this step", 170), ("total", 290)):
        put(text, x0 + dx, y0 + 18, GREY)
    step_all = dict(step_terms, **{"TEAM TOTAL": sum(step_terms.values())})
    total_all = dict(totals, **{"TEAM TOTAL": sum(totals.values())})
    for n, name in enumerate(rows):
        y = y0 + 18 + line * (n + 1)
        colour = YELLOW if abs(step_all[name]) > 1e-9 else WHITE
        put(name, x0 + 10, y, colour)
        put(f"{step_all[name]:+.4f}", x0 + 170, y, colour)
        put(f"{total_all[name]:+.3f}", x0 + 290, y, WHITE)

    # Per player: his duty, whether it is met now, and his own duty reward so far.
    line = 20
    top = 720 - 12 - line * (len(duty_rows) + 1) - 8
    shade(0, top, 330, 720)
    for text, x in (("player", 10), ("duty", 80), ("met", 140), ("duty reward", 200)):
        put(text, x, top + 18, GREY)
    for n, (slot, code, ok, earned) in enumerate(duty_rows):
        y = top + 18 + line * (n + 1)
        colour, word = (GREEN, "yes") if ok == 1 else (RED, "no") if ok == 0 else (GREY, "--")
        put(f"#{slot}", 10, y, WHITE)
        put(code, 80, y, colour)
        put(word, 140, y, colour)
        put(f"{earned:+.3f}", 200, y, WHITE)
    overlay._map(img, raw)
    return img


def record(scenario: str, seed: int, seconds: float, folder: Path) -> None:
    from outfield.config import STEP_S
    from outfield.env import OutfieldEnv
    from outfield.env import duties as du
    from outfield.scripted import overlay

    env = OutfieldEnv(scenario, seed=seed)
    obs = env.reset()
    env._env.render(mode="rgb_array")  # rendering on from the first step
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"match_{scenario}_seed{seed}.mp4"
    writer = overlay.VideoWriter(path)
    n = int(obs["present"].sum())
    totals, duty_total, target, steps = {}, np.zeros(11), None, 0
    try:
        for _ in range(int(seconds / STEP_S)):
            obs, rewards, term, trunc, info = env.step(follow_duties(env.raw_list[0], target, obs["present"]))
            steps += 1
            target = info["duty_target"]
            step_terms = {k: float(v[1]) for k, v in rewards.items() if k != "duty"}  # same for every player
            for k, v in step_terms.items():
                totals[k] = totals.get(k, 0.0) + v
            duty_total += rewards["duty"]
            duty_rows = [(i, du.DUTY_CODES[info["duty_active"][i]] if info["duty_active"][i] >= 0 else "--",
                          info["duty_ok"][i], duty_total[i]) for i in range(1, n)]
            img = draw(env._env.render(mode="rgb_array"), env.raw_list[0], steps * STEP_S, info["plan"],
                       env.possession.team, step_terms, totals, duty_rows)
            writer.proc.stdin.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())
            if term or trunc:
                break
    finally:
        writer.close()
        env.close()
    print(f"{scenario} seed {seed}, {steps * STEP_S:.1f} s -> {path}")
    print("  team terms:  " + "  ".join(f"{k}={v:+.3f}" for k, v in totals.items())
          + f"  TEAM TOTAL={sum(totals.values()):+.3f}")
    print("  duty reward per player #1..: " + " ".join(f"{v:+.3f}" for v in duty_total[1:n]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="11_vs_11_easy_stochastic")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=40.0)
    args = parser.parse_args()
    record(args.scenario, args.seed, args.seconds, Path("out/outfield/rewards"))
