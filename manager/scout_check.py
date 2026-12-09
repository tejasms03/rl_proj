"""Checks for the scout's outputs (2026-12-09). Prints PASS/FAIL per check; exit code 1 if any FAIL.

    PYTHONPATH=upstream:. python -m manager.scout_check                    # outputs in runs/scout
    PYTHONPATH=upstream:. python -m manager.scout_check --golden           # + seed 20001 equals Tejas's machine

Golden values: docs/handoff/scout/golden_20001.json (seed 20001, all 36 matches, played on Tejas's Mac with
engine built from branch manager-v2 at the commit named in that file).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from manager.scout import CELLS, GAPS, HABITS, LOSS_KEYS, MATCH_KEYS, OUR_STYLES, ROOT

GOLDEN = Path("docs/handoff/scout/golden_20001.json")
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--golden", action="store_true"); p.add_argument("--root", default=str(ROOT))
    a = p.parse_args(); root = Path(a.root)
    M = [json.loads(l) for l in (root / "matches.jsonl").read_text().splitlines()]
    L = [json.loads(l) for l in (root / "losses.jsonl").read_text().splitlines()]
    key = lambda r: (r["seed"], r["style"], r["habit"], r["gap"])
    check("match rows have exactly the schema keys", all(tuple(r) == MATCH_KEYS for r in M), f"{len(M)} rows")
    check("loss rows have exactly the schema keys", all(tuple(r) == LOSS_KEYS for r in L), f"{len(L)} rows")
    check("no duplicate matches", len({key(r) for r in M}) == len(M))
    check("styles / habits / gaps are the fixed lists", all(r["style"] in OUR_STYLES and r["habit"] in HABITS and r["gap"] in GAPS for r in M))
    n_by = Counter(key(r) for r in L)
    check("every loss row belongs to a match row", set(n_by) <= {key(r) for r in M})
    check("losses per match = its loss rows = sum over cells",
          all(r["losses"] == n_by.get(key(r), 0) == sum(r["losses_by_cell"].values()) for r in M))
    check("cells are the 9 fixed cells", all(r["cell"] in CELLS for r in L) and all(set(r["losses_by_cell"]) == set(CELLS) for r in M))
    check("how is 'pass cut out' or 'dispossessed'", all(r["how"] in ("pass cut out", "dispossessed") for r in L))
    # the engine stops play a moment after the ball crosses a line: up to a few metres outside is real (seed 20001: 2 of 940)
    check("coordinates within the pitch + 5 m (x -5 to 110 m, |y| <= 39 m)", all(-5 <= r["x_m"] <= 110 and abs(r["y_m"]) <= 39 for r in L))
    check("minutes in 0-91", all(0 <= r["minute"] <= 91 for r in L))
    check("entries into our third are counted (not all zero)", sum(sum(r["entries_into_our_third_by_cell"].values()) for r in M) > 0)
    per_seed = Counter(r["seed"] for r in M)
    full = [s for s, n in per_seed.items() if n == 36]
    check("every seed except the newest has all 36 matches", all(n == 36 for s, n in per_seed.items() if s != max(per_seed)),
          f"{len(full)} full seeds")
    g2 = [r["losses"] for r in M if r["style"] == "gegen2"]
    if g2:
        m = sum(g2) / len(g2)
        check("balls they lose vs our gegen2 per match in 20-36 (Tejas's earlier screens: 24.5-31.1)", 20 <= m <= 36, f"{m:.1f}")
    rep = root / "report.md"
    if rep.exists():
        txt = rep.read_text()
        from manager.scout_report import SECTIONS
        pos = [txt.find(s) for s in SECTIONS]
        check("report has the 7 sections in order", all(x >= 0 for x in pos) and pos == sorted(pos))
        check("report says mean ± SE over matches (no 'per loss' SE)", "±" in txt and "SE over loss" not in txt)
    else:
        check("report.md exists", False, "run python -m manager.scout_report first")
    if a.golden:
        gold = json.loads(GOLDEN.read_text())
        mine = {f"{r['style']}|{r['habit']}|{r['gap']}": [r["goals_for"], r["goals_against"], r["losses"]] for r in M if r["seed"] == 20001}
        diff = [k for k in gold["matches"] if mine.get(k) != gold["matches"][k]]
        check("seed 20001 identical to Tejas's machine (goals for, against, losses; 36 matches)", not diff and len(mine) == 36,
              f"{len(diff)} differ, e.g. {diff[:2]}" if diff else "")
    print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAIL: ' + '; '.join(fails)}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
