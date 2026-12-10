# No aim error test: pre-registration (written 2026-12-10, before any match)

Asked for by Tejas, 2026-12-10: "eliminate it or 1/10 it and see effect" (the AI's random aim error on shots).

## The change (one thing only)
Switch `RL_SHOT_NOISE` (team bitmask, off by default; 2 = Barca): Barca players in attacking formation roles
(CF, AM, LM, RM) shoot with zero aim error. The random number is still drawn, so the engine's random sequence
is unchanged. The aim point stays at the post (3.5 m; RL_SHOT_TARGET off). Engine pin `ops/local/engine_noise`.

## Expectation written before the run
A replay of 112 logged shots (runs/shot_diag) put 46 aims outside the post with the error and 46 without,
so I expect a small change in wide shots. Tejas expects a large one. The test decides.

## Checks
A. Inert: switch unset, `manager.marking_check --inert-trace` vs `engine_clasico`: identical (checked before this commit).
B. Barca = gegenpress V2 (demo) vs the bot, demo settings incl. RL_AI_FINISH=2 in both arms,
   seeds 19901-19980, off vs on, paired, n = 80. `manager.noise_test`.

## Pass marks (fixed now)
- PASS: Barca goals per match, on minus off, > +2 SE.
- GUARD: bot goals per match, on minus off, not above +2 SE.
- Reported, no mark: Barca shots, wide shots, wide share.

## Meaning
- PASS and GUARD: the demo command gets RL_SHOT_NOISE=2 with engine_noise.
- PASS fails: the demo stays; the wide-shot row says whether the aim error was a cause of misses at all.

## Result (2026-12-10, n = 80 paired, seeds 19901-19980)
| Per match | Off | On | On − off | Mark |
|---|---|---|---|---|
| Barca goals (want ↑) | 3.15 ± 0.18 (base) | 3.19 ± 0.18 | +0.04 ± 0.19 | ⚪ |
| Bot goals (want ↓) | 0.24 ± 0.05 (base) | 0.30 ± 0.06 | +0.06 ± 0.07 | ↘🔴? |
| Barca shots (want ↑) | 7.28 ± 0.22 (base) | 7.61 ± 0.26 | +0.34 ± 0.23 | ↗🟢? |
| Barca wide shots (want ↓) | 2.10 ± 0.16 (base) | 1.99 ± 0.18 | -0.11 ± 0.17 | ↗🟢? |

Wide share 29% -> 26%. PASS: FAILS. GUARD: HOLDS. The aim error is not what sends Barca's shots wide; the demo stays.
