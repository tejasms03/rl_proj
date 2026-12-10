# gegen2_wing: pass marks (written 2026-12-09, before any counted match)

Style (manager/style_registry.py): gegen2 + wingers (slots 8, 10) and full-backs (1, 4) on-ball "crosser"
+ full-backs 10 m higher in attack. Defence identical to gegen2. Engine ops/local/engine_jockey7,
RL_OFFSIDE_AWARE=2. Smoke match (seed 11201, not counted): crosses for 4 vs 0.

## 1. Against every habit (manager/wing_screen.py), gegen2_wing minus gegen2, paired by seed
Seeds 11201-11224; 6 habits x gap {equal, weaker}; their habit on all outfield players.
- Signature first: crosses for must be 🟢 (> 2 SE up) pooled over habits in both gaps; if not, the style is
  not wing play and nothing below is read.
- Add-on rule (Tejas, 2026-12-09): no 🔴 beyond 2 SE on points or net xG in any cell -> part of the style
  (candidate to replace gegen2); 🔴 somewhere and 🟢 somewhere (points, net xG or xG against) -> a manager
  option, only where its 🟢 cell is 🟢 again on fresh seeds 11225-11248; no 🟢 anywhere -> out.

## 2. Against the human bot v2 (manager/human_bot_screen.py --mode tactics --tactics gegen2_wing)
Seeds 19201-19240, paired with the gegen2_last rows of runs/human_bot/tactics.jsonl (same seeds, same bot).
Barca goal difference, gegen2_wing minus gegen2_last: better against a human-like opponent if > 2 SE;
worse if < -2 SE; otherwise no difference shown. Win and loss rates reported, not marks.
