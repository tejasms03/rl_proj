# In-match flips vs human bot v2: smoke test (written 2026-12-09, before any match of it)

Why: 8 hand-picked seeds (flip_test, illustration) suggested chase (-> gegen) and protect (-> lowblock_cp) flips help.
This checks on every match of 80 fresh seeds (19301-19380), no picking, whether that is real or noise.
Code: manager/flip_smoke.py (arms base / chase / protect / both, all start on gegen2_last; demo settings, difficulty 1.0).
Read-out per arm minus base, paired by seed, mean ± SE over the 80 matches:
- Barca goal difference and points. Switching helps if > 2 SE; hurts if < -2 SE; else not shown.
- Also: how many matches the rule fired in, and results changed (better / worse).
SMOKE: it decides whether the V3 card manager gets a counted test, not the V3 result itself.

## Addendum 1 (2026-12-10, before any default-AI match; bot run 240/320 done, chase already 🔴 on points)
Same 4 arms, same 80 seeds, same marks, against the engine's default AI as Madrid (`--opp default`,
runs/flip_smoke/matches_default.jsonl). Why: vs the bot gegen2_last wins every match, so points cannot rise;
vs the default AI it wins ~75% (human_bot tactics run), leaving room for a flip to pay.
