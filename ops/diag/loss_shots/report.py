import json, sys
from collections import Counter
import numpy as np

NAME = {1: "full-back A", 2: "centre-back A", 3: "centre-back B", 4: "full-back B", 5: "mid A",
        6: "holding mid", 7: "mid B", 8: "winger A", 9: "striker", 10: "winger B"}
rows = [json.loads(l) for l in open(sys.argv[1])]
for arm in ("off", "mind_att", "mind_anchor"):
    R = [r for r in rows if r["arm"] == arm]
    S = [s for r in R for s in r["shots"]]
    L = [l for r in R for l in r["losses"]]
    print(f"\n=== {arm}: {len(R)} matches, {len(S)} shots against, {len(L)} losses in open play")
    t = np.array([s.get("since_loss_s", np.inf) for s in S])
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, np.inf)):
        k = ((t >= lo) & (t < hi))
        xg = sum(s["xg"] for s, m in zip(S, k) if m)
        print(f"  shot {lo:>2}-{hi:<4}s after a loss: {k.sum():3d} shots ({k.mean():.0%}), xG {xg:.2f}")
    per = [sum(1 for s in r["shots"] if s.get("since_loss_s", 99) < 10) for r in R]
    print(f"  shots within 10 s of a loss per match: {np.mean(per):.2f} ± {np.std(per, ddof=1)/np.sqrt(len(per)):.2f}")
    fast = [s for s in S if s.get("since_loss_s", 99) < 10]
    if fast:
        print("  for those shots, who was nearest the shot spot when we lost it:",
              ", ".join(f"{NAME[k]} {v}" for k, v in Counter(s["nearest_at_loss"] for s in fast).most_common(5)))
        print("  ... who was nearest when the shot came:",
              ", ".join(f"{NAME[k]} {v}" for k, v in Counter(s["nearest_now"] for s in fast).most_common(5)))
        print(f"  nearest defender to the shooter at the shot: median {np.median([s['nearest_now_m'] for s in fast]):.1f} m;"
              f" our players goal-side: median {np.median([s['goal_side'] for s in fast]):.0f}")
        ah = Counter(i for s in fast for i in s["ahead_at_loss"])
        print("  caught ahead of the ball at the loss (count over those shots):",
              ", ".join(f"{NAME[k]} {v}" for k, v in ah.most_common(6)))
    allah = Counter(i for l in L for i in l["ahead"])
    print("  ahead of the ball at any loss (share of losses):",
          ", ".join(f"{NAME[k]} {v/len(L):.0%}" for k, v in allah.most_common(6)))
    print(f"  losses that led to a shot within 10 s: {sum(1 for l in L if l['shot_s'] is not None and l['shot_s'] < 10)/max(1,len(L)):.1%}")

print("\n=== our attacks in their final third (per match; frames = 0.1 s)")
for arm in ("off", "mind_att", "mind_anchor"):
    R = [r for r in rows if r["arm"] == arm]
    F = [r["ft"] for r in R]
    fr_ = np.array([f["frames"] for f in F], float)
    def per(k):
        return sum(f[k] for f in F) / max(1, fr_.sum())
    ent = np.array([f["box_entries"] for f in F], float)
    print(f"  {arm:12s} time in their third {fr_.mean()/10:.0f} s | our men in their box {per('us_box'):.2f} vs theirs "
          f"{per('them_box'):.2f} | ours ahead of the ball {per('us_ahead'):.2f} vs theirs goal-side {per('them_goal_side'):.2f} | "
          f"ball into the box {ent.mean():.1f} ± {ent.std(ddof=1)/np.sqrt(len(ent)):.1f} | xG for {np.mean([r.get('xg_for', 0) for r in R]):.2f}")
