"""Scout report (2026-12-09): per their habit x our style, where they lose the ball and where they are safe.

    PYTHONPATH=upstream:. python -m manager.scout_report    -> runs/scout/report.md

Every number is mean ± SE over MATCHES (never over loss events: losses in one match are not independent).
Sections (fixed order; manager/scout_check.py checks them):
  1. Data          matches per habit x style x gap
  2. Losses        per habit x style: balls lost per match, by third, wide share, pass cut out share,
                   our shot within 15 s per match
  3. Cells         per habit x style: the 9 cells (3 thirds x left/centre/right): losses per match, their
                   possession s per match, loss rate (losses per minute of their possession there), our shots
                   from losses there per match
  4. Weak spots    per habit x style: top 3 cells by our shots from losses per match (where to win it)
  5. Safe routes   per habit x style: top 3 cells by entries into our third per match (where they hurt us)
                   and the 3 cells with the lowest loss rate among cells with > 5 s possession per match
  ("s" = seconds of play: 10 engine steps = 1 s; a match = 300 s of play)
  6. Stability     odd vs even seeds: same top weak-spot cell? (per habit x style)
  7. Control       habit labels shuffled across matches (fixed rng 0): spread of balls lost per match
                   across habits, real vs shuffled
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from manager.scout import CELLS, GAPS, HABITS, OUR_STYLES, ROOT

SECTIONS = ("## 1. Data", "## 2. Losses", "## 3. Cells", "## 4. Weak spots", "## 5. Safe routes", "## 6. Stability", "## 7. Control")


def ms(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return "n/a"
    return f"{v.mean():.2f} ± {v.std(ddof=1) / np.sqrt(len(v)):.2f}"


def main(root=ROOT):
    M = [json.loads(l) for l in (root / "matches.jsonl").read_text().splitlines()]
    L = [json.loads(l) for l in (root / "losses.jsonl").read_text().splitlines()]
    loss_by = defaultdict(list)
    for r in L:
        loss_by[(r["seed"], r["style"], r["habit"], r["gap"])].append(r)
    G = defaultdict(list)
    for m in M:
        m["L"] = loss_by[(m["seed"], m["style"], m["habit"], m["gap"])]
        G[(m["habit"], m["style"])].append(m)
    out = ["# Scout report: where the human habits lose the ball (SCREEN data, seeds " +
           f"{min(m['seed'] for m in M)}-{max(m['seed'] for m in M)}, {len(M)} matches, {len(L)} losses)", ""]
    out += [SECTIONS[0], "", "| their habit | our style | " + " | ".join(GAPS) + " |", "|---|---|" + "---|" * len(GAPS)]
    for h in HABITS:
        for st in OUR_STYLES:
            out.append(f"| {h} | {st} | " + " | ".join(str(sum(m['gap'] == g for m in G[(h, st)])) for g in GAPS) + " |")
    out += ["", SECTIONS[1], "", "| their habit | our style | balls lost / match | their third | middle | our third | wide share | pass cut out share | our shot within 15 s / match |",
            "|---|---|---|---|---|---|---|---|---|"]
    for h in HABITS:
        for st in OUR_STYLES:
            g = G[(h, st)]
            third = lambda name: ms([sum(r["cell"].startswith(name) for r in m["L"]) for m in g])
            share = lambda f: ms([np.mean([f(r) for r in m["L"]]) if m["L"] else 0.0 for m in g])
            out.append(f"| {h} | {st} | {ms([m['losses'] for m in g])} | {third('their third')} | {third('middle')} | {third('our third')} | "
                       f"{share(lambda r: not r['cell'].endswith('centre'))} | {share(lambda r: r['how'] == 'pass cut out')} | "
                       f"{ms([sum(r['our_shot_15s'] for r in m['L']) for m in g])} |")
    out += ["", SECTIONS[2], ""]
    weak, safe = {}, {}
    for h in HABITS:
        for st in OUR_STYLES:
            g = G[(h, st)]
            out += [f"### {h} vs our {st} ({len(g)} matches)", "",
                    "| cell (their view) | losses / match | their possession s / match | losses per min of their possession | our shots from losses there / match | their entries into our third from here / match |",
                    "|---|---|---|---|---|---|"]
            shots_c, into_c, rate_c, poss_c = {}, {}, {}, {}
            for c in CELLS:
                lc = [m["losses_by_cell"][c] for m in g]
                pc = [m["poss_s_by_cell"][c] for m in g]
                sc = [sum(r["our_shot_15s"] for r in m["L"] if r["cell"] == c) for m in g]
                ic = [m["entries_into_our_third_by_cell"][c] for m in g]
                rate = sum(lc) / max(1e-9, sum(pc) / 60)
                shots_c[c], into_c[c], rate_c[c], poss_c[c] = np.mean(sc), np.mean(ic), rate, np.mean(pc)
                out.append(f"| {c} | {ms(lc)} | {ms(pc)} | {rate:.2f} | {ms(sc)} | {ms(ic)} |")
            out.append("")
            weak[(h, st)] = sorted(CELLS, key=lambda c: -shots_c[c])[:3]
            safe[(h, st)] = (sorted(CELLS, key=lambda c: -into_c[c])[:3],
                             sorted([c for c in CELLS if poss_c[c] > 5], key=lambda c: rate_c[c])[:3])
    out += [SECTIONS[3], "", "| their habit | our style | 1st | 2nd | 3rd |", "|---|---|---|---|---|"]
    out += [f"| {h} | {st} | " + " | ".join(weak[(h, st)]) + " |" for h in HABITS for st in OUR_STYLES]
    out += ["", SECTIONS[4], "", "| their habit | our style | most entries into our third from | lowest loss rate (> 5 s / match there) |", "|---|---|---|---|"]
    out += [f"| {h} | {st} | {', '.join(safe[(h, st)][0])} | {', '.join(safe[(h, st)][1])} |" for h in HABITS for st in OUR_STYLES]
    out += ["", SECTIONS[5], "", "| their habit | our style | top weak spot, odd seeds | even seeds | same? |", "|---|---|---|---|---|"]
    for h in HABITS:
        for st in OUR_STYLES:
            tops = []
            for parity in (1, 0):
                g = [m for m in G[(h, st)] if m["seed"] % 2 == parity]
                sc = {c: np.mean([sum(r["our_shot_15s"] for r in m["L"] if r["cell"] == c) for m in g]) if g else 0 for c in CELLS}
                tops.append(max(CELLS, key=lambda c: sc[c]))
            out.append(f"| {h} | {st} | {tops[0]} | {tops[1]} | {'yes' if tops[0] == tops[1] else 'no'} |")
    rng = np.random.default_rng(0)
    out += ["", SECTIONS[6], "", "Spread = largest minus smallest habit mean of balls lost per match. If the habits really differ, "
            "real spread is well above shuffled.", "", "| our style | real spread | shuffled spread |", "|---|---|---|"]
    for st in OUR_STYLES:
        g = [m for m in M if m["style"] == st]
        lab = np.array([m["habit"] for m in g]); val = np.array([m["losses"] for m in g], float)
        spread = lambda lb: max(val[lb == h].mean() for h in HABITS if (lb == h).any()) - min(val[lb == h].mean() for h in HABITS if (lb == h).any())
        out.append(f"| {st} | {spread(lab):.2f} | {spread(rng.permutation(lab)):.2f} |")
    (root / "report.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[:40]))


if __name__ == "__main__":
    main()
