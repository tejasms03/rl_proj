# Shot target test: pre-registration (written 2026-12-10, before any match)

Asked for by Tejas, 2026-12-10: "keeper vs attacker mostly always misses ... diagnose, hypothesis, a fix".

## Diagnosis (measured before this test)
- His 24 recorded games: 67 Barca shots with only the keeper to beat: 27 goals, 30 wide, 5 blocked, 1 saved.
  Keeper within 6 m of his line: 10 of 32 scored; keeper rushed out (6 m+): 17 of 25. 28 of 30 wides went
  past the post the shot was aimed at.
- Engine shot log (GRF_LOG_SHOT=1), 12 bot matches (seeds 19701-19712, demo settings): all 112 Barca shots
  aimed at a post (3.5 m from the centre; posts 3.66 m). The aim error (up to +-0.58 m, by shot skill) put
  46 of 112 aims outside the post before the run-direction pull; 60 of 112 after it.
- Shot pull test (docs/v3/SHOT_PULL_PREREG.md): weakening the pull added wide shots (+0.68 +- 0.23), so the
  pull stays as it is.

## Hypothesis and the change (one thing only)
The post target sits 16 cm inside the post, so about 4 in 10 aims leave the frame before the kick.
Switch `RL_SHOT_TARGET` (team bitmask, off by default; 2 = Barca): post target 2.6 m instead of 3.5 m, so
target + the largest aim error (0.58) stays inside the post. Engine pin `ops/local/engine_target`.

## Checks, in order
A. Inert: switch unset, `manager.marking_check --inert-trace` vs `engine_clasico` identical.
B. Matches: Barca = gegenpress V2 (demo) vs the bot, demo settings incl. RL_AI_FINISH=2 in both arms,
   seeds 19801-19840, switch off vs on (paired, n = 40). `manager.target_test`.

## Pass marks (fixed now)
- PASS: Barca goals per match, on minus off, > +2 SE.
- GUARD: bot goals per match, on minus off, not above +2 SE.
- Reported, no mark: Barca shots and wide shots per match, wide share.

## What each outcome means
- PASS and GUARD hold: the demo command gets RL_SHOT_TARGET=2 with engine_target.
- PASS fails: aiming inside the post is not enough on its own (keeper saves may take the gain); the demo stays.

## Result (2026-12-10, n = 40 paired, seeds 19801-19840)
| Per match | Off | On | On − off | Mark |
|---|---|---|---|---|
| Barca goals (want ↑) | 3.52 ± 0.28 (base) | 4.05 ± 0.36 | +0.53 ± 0.45 | ↗🟢? |
| Bot goals (want ↓) | 0.38 ± 0.09 (base) | 0.42 ± 0.09 | +0.05 ± 0.12 | ⚪ |
| Barca shots (want ↑) | 7.42 ± 0.34 (base) | 7.08 ± 0.41 | -0.35 ± 0.45 | ↘🔴? |
| Barca wide shots (want ↓) | 1.90 ± 0.21 (base) | 1.38 ± 0.23 | -0.53 ± 0.26 | 🟢 |

Wide share 26% -> 19%. PASS: FAILS (1.2 SE). GUARD: HOLDS. The demo command stays as it is.
