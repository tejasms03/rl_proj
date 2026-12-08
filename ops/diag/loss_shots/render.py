"""Top-down clips of shots against from full.jsonl: python render.py full.jsonl outdir [per_arm]
Picks per arm the shots with the most xG that came within 15 s of losing the ball (goals first)."""
import json, os, subprocess, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

SRC, OUT = sys.argv[1], sys.argv[2]
PER = int(sys.argv[3]) if len(sys.argv) > 3 else 5
LAB = {0: "GK", 1: "FB1", 2: "CB2", 3: "CB3", 4: "FB4", 5: "M5", 6: "DM6", 7: "M7",
       8: "W8", 9: "ST9", 10: "W10"}
ARMNAME = {"off": "normal", "mind_att": "attacking mindset only", "mind_anchor": "attacking mindset + anchors"}
os.makedirs(OUT, exist_ok=True)

clips = []
for line in open(SRC):
    r = json.loads(line)
    for s in r["shots"]:
        if s.get("since_loss_s", 99) < 15:
            goal = s["frames"][-1]["sc"][1] > s["frames"][0]["sc"][1]
            clips.append((r["arm"], r["seed"], s, goal))


def pitch(ax):
    ax.set_xlim(-1.08, 1.08); ax.set_ylim(0.47, -0.47); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((-1, -0.42), 2, 0.84, fc="#3a7d44", ec="white", lw=1.5))
    ax.plot([0, 0], [-0.42, 0.42], c="white", lw=1)
    ax.add_patch(Circle((0, 0), 0.17, fill=False, ec="white", lw=1))
    ax.add_patch(Rectangle((-1, -0.24), 0.32, 0.48, fill=False, ec="white", lw=1))
    ax.add_patch(Rectangle((0.68, -0.24), 0.32, 0.48, fill=False, ec="white", lw=1))
    ax.add_patch(Rectangle((-1.025, -0.044), 0.025, 0.088, fc="white"))
    ax.add_patch(Rectangle((1.0, -0.044), 0.025, 0.088, fc="white"))


def render(arm, seed, s, goal, path):
    fr = s["frames"]
    loss_step = s["step"] - int(s["since_loss_s"] * 10)
    start = max(0, next((i for i, f in enumerate(fr) if f["step"] >= loss_step - 20), 0))
    fr = fr[start:]
    ahead = set(s.get("ahead_at_loss", []))
    tmp = path + "_frames"; os.makedirs(tmp, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.8, 5.6), dpi=100)
    for k, f in enumerate(fr):
        ax.clear(); pitch(ax)
        lost = f["step"] >= loss_step
        for i, (x, y) in enumerate(f["l"]):
            c = "#ffd23f" if (lost and i in ahead) else "#2b6cb0"
            ax.add_patch(Circle((x, y), 0.018, fc=c, ec="white", lw=1, zorder=3))
            ax.text(x, y - 0.03, LAB[i], color="white", fontsize=8, ha="center", zorder=4, weight="bold")
        for x, y in f["r"]:
            ax.add_patch(Circle((x, y), 0.018, fc="#c53030", ec="white", lw=1, zorder=3))
        bx, by, bz = f["b"]
        ax.add_patch(Circle((bx, by), 0.011 + bz * 0.002, fc="white", ec="black", lw=0.8, zorder=5))
        t = (f["step"] - loss_step) / 10
        phase = "we have it / loose" if not lost else ("BALL LOST" if t < 1.5 else "after the loss")
        if f["step"] >= s["step"]:
            phase = "SHOT" + (" - GOAL" if goal else "")
        ax.set_title(f"{ARMNAME[arm]}  |  seed {seed}  |  t = {t:+.1f} s from the loss  |  {phase}\n"
                     f"blue = us (attacking right), red = them; yellow = our players ahead of the ball when we lost it  |  "
                     f"shot xG {s['xg']:.2f}", fontsize=9)
        fig.savefig(f"{tmp}/{k:04d}.png")
    plt.close(fig)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", f"{tmp}/%04d.png",
                    "-vf", "tpad=stop_mode=clone:stop_duration=2,scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-pix_fmt", "yuv420p", path], check=True)
    subprocess.run(["rm", "-rf", tmp])


index = []
for arm in ("mind_anchor", "mind_att", "off"):
    pick = sorted([c for c in clips if c[0] == arm], key=lambda c: (not c[3], -c[2]["xg"]))[:PER]
    for n, (a, seed, s, goal) in enumerate(pick, 1):
        name = f"{a}_{n}_seed{seed}{'_goal' if goal else ''}.mp4"
        render(a, seed, s, goal, os.path.join(OUT, name))
        index.append(f"{name}: {ARMNAME[a]}, shot {s['since_loss_s']:.1f} s after the loss, xG {s['xg']:.2f}"
                     f"{', GOAL' if goal else ''}; ahead of the ball at the loss: "
                     f"{', '.join(LAB[i] for i in s.get('ahead_at_loss', [])) or 'none'}")
        print(index[-1], flush=True)
open(os.path.join(OUT, "index.txt"), "w").write("\n".join(index) + "\n")
