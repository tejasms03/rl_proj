"""Lever board: how much of a lever's move works, and did fixing it break anything else.

    python ops/diag/lever_board.py [lever ...]        (specs: docs/levers/board.json)

Reads every number from the lever's summary.md (situation_replay format: '| measure | base |
arm - base | ...', cells '+6.357 ± 0.590 (39 matches, ...)'); nothing is typed by hand.
Colour per cell, against its wanted direction: 🟢 / 🔴 moved good / bad by more than 2 SE,
↗🟢? / ↘🔴? leaning (0.5 to 2 SE), ⚪ flat (under 0.5 SE, exactly 0, or no data).
Progress = links working (🟢) in order, up to the first link that is not; that link is where the
move breaks. No-harm line: every guard measure; any 🔴 means the fix broke something else."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CELL = re.compile(r"([+-]?\d+\.\d+|[+-]?nan) ± (\d+\.\d+|nan) \((\d+) matches")


def table(path, column):
    rows, col = {}, None
    for line in (ROOT / path).read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        if cells[0] == "measure":
            col = cells.index(column) if column in cells else None
            continue
        if col is not None and col < len(cells):
            m = CELL.search(cells[col])
            if m:
                rows[cells[0]] = (float(m.group(1)), float(m.group(2)), int(m.group(3)), cells[1])
    if not rows:
        raise SystemExit(f"{path}: no '{column}' column found")
    return rows


def paired(path, measure, arm, base):
    """Per-seed mean of (arm - base) over moments where both are recorded; mean ± SE over seeds."""
    import numpy as np
    by = {}
    for line in (ROOT / path).read_text().splitlines():
        r = json.loads(line)
        a, b = r.get(arm), r.get(base)
        if not a or not b or a.get(measure) is None or b.get(measure) is None:
            continue
        by.setdefault(r["seed"], []).append(a[measure] - b[measure])
    per = np.array([np.mean(v) for v in by.values()])
    if len(per) < 2:
        return float("nan"), float("nan"), len(per), "n/a"
    basev = [json.loads(l)[base][measure] for l in (ROOT / path).read_text().splitlines()
             if json.loads(l).get(base) and json.loads(l)[base].get(measure) is not None]
    return float(per.mean()), float(per.std(ddof=1) / np.sqrt(len(per))), len(per), f"{np.mean(basev):.3f}"


MATCH = {"xg_for": lambda r: r["xg"][0], "xg_against": lambda r: r["xg"][1], "gd": lambda r: r["gd"],
         "shots_against": lambda r: r["shots_against"], "cb_gap_m": lambda r: r["cb_gap_m"]}


def matches(path, measure, arm, base):
    """Whole matches, one line per (seed, arm): paired arm - base per seed; mean ± SE over seeds."""
    import numpy as np
    by = {}
    for line in (ROOT / path).read_text().splitlines():
        r = json.loads(line)
        v = MATCH[measure](r)
        if v is not None:
            by.setdefault(r["seed"], {})[r["arm"]] = v
    d = np.array([x[arm] - x[base] for x in by.values() if arm in x and base in x])
    b = np.mean([x[base] for x in by.values() if base in x])
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), len(d), f"{b:.3f}"


def value(spec, item):
    """A link or guard's (diff, SE, n, base): from its own jsonl / arm / base if given, else the spec's."""
    if spec.get("matches"):
        return matches(spec["matches"], item["measure"], item.get("arm", spec["arm"]), item.get("base", spec["base"]))
    src = item.get("jsonl", spec.get("jsonl"))
    if src:
        return paired(src, item["measure"], item.get("arm", spec.get("arm")), item.get("base", spec.get("base")))
    return table(spec["summary"], spec["column"])[item["measure"]]


def colour(d, se, want):
    if d != d or se != se or (d == 0 and se == 0) or abs(d) < 0.5 * se:
        return "⚪"
    good = d > 0 if want == "up" else d < 0
    if abs(d) > 2 * se:
        return "🟢" if good else "🔴"
    return "↗🟢?" if good else "↘🔴?"


def bar(frac, n=10):
    k = round(frac * n)
    return "▓" * k + "░" * (n - k)


def board(name, spec):
    out, working, broke = [], 0, None
    for i, link in enumerate(spec["links"], 1):
        d, se, n, base = value(spec, link)
        c = colour(d, se, link["want"])
        if broke is None and c == "🟢":
            working += 1
        elif broke is None:
            broke = link["name"]
        arrow = "↑" if link["want"] == "up" else "↓"
        vs = f", vs {link['base']}" if "base" in link and link["base"] != spec.get("base") else ""
        out.append(f"  {i}. {c} {link['name']} (want {arrow}): {d:+.3f} ± {se:.3f}  [base {base}, {n} matches{vs}]")
    total = len(spec["links"])
    pct = round(100 * working / total)
    v = spec.get("verdict")
    if v:
        d, se, n, _ = value(spec, v)
        arrow = "↑" if v["want"] == "up" else "↓"
        verdict = f"\nVERDICT ({v['name']}, want {arrow}): {colour(d, se, v['want'])} {d:+.3f} ± {se:.3f} over {n} matches"
    else:
        verdict = "\nVERDICT: ⚪ xG NOT MEASURED in this test, so no verdict yet (" + spec.get("why_no_verdict", "") + ")"
    head = f"**{spec['title']}**{verdict}\n`{bar(working / total)}` {pct}% of the move works · {100 - pct}% left"
    head += f" · breaks at: {broke}" if broke else " · whole move works"
    harm = []
    for g in spec["guards"]:
        d, se, n, _ = value(spec, g)
        c = colour(d, se, g["want"])
        harm.append((c, f"{g['name']} {d:+.3f} ± {se:.3f}"))
    bad = [h for c, h in harm if c == "🔴"]
    lean = [h for c, h in harm if c == "↘🔴?"]
    if not harm:
        line = "⚪ no-harm check: NOT MEASURED in this test"
    elif bad:
        line = f"🔴 NO-HARM CHECK FAILS: worse by > 2 SE: {'; '.join(bad)}"
    elif lean:
        line = f"↘🔴? no-harm check: nothing worse by > 2 SE, but leaning worse: {'; '.join(lean)}"
    else:
        line = "🟢 no-harm check: nothing else got worse"
    if harm:
        line += "  (" + " · ".join(f"{c} {h}" for c, h in harm) + ")"
    return "\n".join([head, *out, line, f"  source: {spec.get('matches') or spec.get('jsonl') or spec.get('summary')}"])


if __name__ == "__main__":
    specs = json.loads((ROOT / "docs/levers/board.json").read_text())
    for name in sys.argv[1:] or specs:
        print(board(name, specs[name]) + "\n")
