"""Test frozen probe hypotheses (runs/probe_hard/hypotheses.json + hypotheses_measures.py) on a run folder.

    PYTHONPATH=. python -m manager.probe_test runs/probe_hard          # discovery half (check)
    PYTHONPATH=. python -m manager.probe_test runs/probe_hard_sealed   # the test

Matches are the independent unit. 'A > others': every one of the five comparisons > 2 SE (Welch).
'them vs us': paired by match, pooled over tactics (or one tactic when 'a' is set), > 2 SE.
"""
import glob, importlib.util, json, sys
from pathlib import Path
import numpy as np

HYP = Path("runs/probe_hard")
TACTICS = ("high_press", "low_block", "possession", "counter", "wing_play", "false_nine")


def load_measures():
    spec = importlib.util.spec_from_file_location("hm", HYP / "hypotheses_measures.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def main(run):
    hyps = json.loads((HYP / "hypotheses.json").read_text())
    mod = load_measures()
    vals = {}  # (fn, side, tactic) -> list
    for f in sorted(glob.glob(f"{run}/m_*.npz")):
        tactic = Path(f).stem[2:].rsplit("_", 1)[0]
        d = dict(np.load(f))
        for h in hyps:
            for side in (0, 1):
                vals.setdefault((h["function"], side, tactic), []).append(float(getattr(mod, h["function"])(d, side)))
    out = []
    for h in hyps:
        fn, p = h["function"], h["prediction"]
        form, a, b = p["form"], p.get("a"), p.get("b")
        if form.startswith("them"):
            ts = [a] if a else list(TACTICS)
            d = np.concatenate([np.array(vals[fn, 1, t]) - np.array(vals[fn, 0, t]) for t in ts])
            d = d[~np.isnan(d)]
            m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
            z = m / se * (1 if form == "them > us" else -1)
            res = [(f"them-us{'' if not a else ' ' + a}", m, se, z)]
        else:
            side = h["side"]
            rivals = [x for x in TACTICS if x != a] if "others" in form else [b]
            sgn = 1 if ">" in form else -1
            res = []
            for r in rivals:
                x, y = (np.array(vals[fn, side, t]) for t in (a, r))
                x, y = x[~np.isnan(x)], y[~np.isnan(y)]
                se = np.hypot(x.std(ddof=1) / np.sqrt(len(x)), y.std(ddof=1) / np.sqrt(len(y)))
                res.append((f"{a}-{r}", x.mean() - y.mean(), se, sgn * (x.mean() - y.mean()) / se))
        ok = all(z > 2 for *_, z in res)
        worst = min(res, key=lambda r: r[3])
        out.append(f"| {h['id']} | {h['kind']} | {h['sentence']} | {form} {a or ''} | {worst[0]} {worst[1]:+.3f} ± {worst[2]:.3f} (z {worst[3]:.1f}) | {'🟢' if ok else '🔴'} |")
    print("| id | kind | hypothesis | prediction | weakest comparison | > 2 SE |\n|---|---|---|---|---|---|")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
