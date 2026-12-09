"""Real GRF render of one whole match: our style vs the plain game AI, both 0.95.
    PYTHONPATH=ops/local/engine_habit8:upstream:. python ops/diag/engine_video.py STYLE SEED OUT.mp4 [MAX_STEPS]
One video frame per engine step (10 steps = 1 s of play -> 10 fps plays in real time).
Rendering is switched on BEFORE the styles are set: GRF's first render() on a started match saves the state, swaps in a
new engine and restores the state, and our setters (styles, habits) are not part of that state, so they would be lost
silently (found 2026-12-09). Done this way, the rendered match equals the unrendered one step for step (seed 16217,
gegen2, all 3000 steps identical)."""
import subprocess, sys
import numpy as np
import cv2

style, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
max_steps = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
from outfield.env import OutfieldEnv
from manager.style_registry import apply_style, clear_style
env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_slots=range(1, 11),
                  config={"left_team_difficulty": 0.95, "right_team_difficulty": 0.95})
obs = env.reset(seed=seed)
g = env._env
g.render(mode="rgb_array")   # swap in the rendering engine first (it drops setters)
core = env._env.unwrapped
assert (core._config["left_team_difficulty"], core._config["right_team_difficulty"]) == (0.95, 0.95)
clear_style(core, "right")
apply_style(core, style) if style != "plain" else clear_style(core, "left")
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "10",
                       "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out], stdin=subprocess.PIPE)
for t in range(max_steps):
    a = {h: np.zeros(11, int) for h in obs["masks"]}
    a["power"] = np.zeros(11)
    obs, _, term, trunc, _ = env.step(a)
    f = g.render(mode="rgb_array")
    if f.shape[1::-1] != (1280, 720):
        f = cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA)
    sc = env.raw_list[0]["score"]
    cv2.rectangle(f, (0, 680), (1280, 720), (0, 0, 0), -1)
    cv2.putText(f, f"FCB = ours: {style}   |   RMA = GRF hard AI   |   seed {seed}   score {sc[0]}-{sc[1]}",
                (14, 708), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    ff.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    if t % 300 == 0:
        print(f"{t} of {max_steps} steps, score {sc}", flush=True)
    if term or trunc:
        break
ff.stdin.close(); ff.wait()
print("done", out, "score", env.raw_list[0]["score"], flush=True)
