"""Top-down video of one saved match trace (npz from engine_styles.play): python -m ops.diag.match_video NPZ OUT.mp4 "left name" "right name"
10 engine steps = 1 s of play; the video plays the whole match at 10 fps (one frame per step), clock = match clock."""
import subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

src, out, lname, rname = sys.argv[1:5]
d = np.load(src)
ball, L, R, ot, op, sc, gm = d["ball"], d["left"], d["right"], d["owned_team"], d["owned_player"], d["score"], d["game_mode"]
T = len(ball)
fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
ax = fig.add_axes([0, 0, 1, 0.9])
ax.set_xlim(-1.08, 1.08); ax.set_ylim(0.47, -0.47); ax.set_aspect("equal"); ax.axis("off")
fig.patch.set_facecolor("#1b1b1b")
ax.add_patch(Rectangle((-1, -0.42), 2, 0.84, fc="#3a7d44", ec="white", lw=1.5))
ax.plot([0, 0], [-0.42, 0.42], c="white", lw=1)
ax.add_patch(Circle((0, 0), 0.17, fill=False, ec="white", lw=1))
for x0 in (-1, 0.68):
    ax.add_patch(Rectangle((x0, -0.24), 0.32, 0.48, fill=False, ec="white", lw=1))
ax.add_patch(Rectangle((-1.025, -0.044), 0.025, 0.088, fc="white"))
ax.add_patch(Rectangle((1.0, -0.044), 0.025, 0.088, fc="white"))
lp = ax.scatter(L[0, :, 0], L[0, :, 1], s=170, c="#2f7bff", ec="white", lw=1.2, zorder=3)
rp = ax.scatter(R[0, :, 0], R[0, :, 1], s=170, c="#e8423f", ec="white", lw=1.2, zorder=3)
lk = ax.scatter([L[0, 0, 0]], [L[0, 0, 1]], s=170, c="#7fe0ff", ec="white", lw=1.2, zorder=3)
rk = ax.scatter([R[0, 0, 0]], [R[0, 0, 1]], s=170, c="#ffb04a", ec="white", lw=1.2, zorder=3)
ring = ax.scatter([], [], s=420, facecolors="none", ec="yellow", lw=2.2, zorder=4)
bl = ax.scatter([ball[0, 0]], [ball[0, 1]], s=60, c="white", ec="black", lw=1, zorder=5)
hud = fig.text(0.5, 0.95, "", ha="center", va="center", color="white", fontsize=18, family="monospace")
note = fig.text(0.5, 0.905, "", ha="center", va="center", color="yellow", fontsize=13)
fig.text(0.01, 0.95, f"■ {lname} (keeper light blue)", color="#2f7bff", fontsize=11, va="center")
fig.text(0.99, 0.95, f"{rname} (keeper orange) ■", color="#e8423f", fontsize=11, va="center", ha="right")
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1280x720", "-r", "10",
                       "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out], stdin=subprocess.PIPE)
goal_until, last = -1, tuple(sc[0])
for t in range(T):
    lp.set_offsets(L[t, 1:]); rp.set_offsets(R[t, 1:]); lk.set_offsets(L[t, :1]); rk.set_offsets(R[t, :1])
    bl.set_offsets([ball[t, :2]]); bl.set_sizes([60 + 400 * min(ball[t, 2], 3) / 3])
    if ot[t] in (0, 1) and op[t] >= 0:
        ring.set_offsets([(L if ot[t] == 0 else R)[t, op[t]]])
    else:
        ring.set_offsets(np.empty((0, 2)))
    if tuple(sc[t]) != last:
        goal_until, who = t + 60, (lname if sc[t][0] > last[0] else rname); last = tuple(sc[t])
    minute = t / 3000 * 90
    hud.set_text(f"{lname}  {sc[t][0]} - {sc[t][1]}  {rname}     {int(minute):2d}:{int(minute % 1 * 60):02d}")
    note.set_text(f"GOAL  {who}" if t < goal_until else ("" if gm[t] == 0 else "set piece / restart"))
    fig.canvas.draw()
    ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
ff.stdin.close(); ff.wait()
print(out, T, "frames")
