# Overlapping full-back, whole matches v2 (real pairs): result

Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). overlap - off, paired by seed, mean ± SE over 128 matches.

| measure | off | overlap - off |
|---|---|---|
| shots against / match | 0.695 | +0.156 ± 0.095 |
| xG against / match | 0.266 | +0.056 ± 0.037 |
| xG for / match | 0.816 | +0.010 ± 0.051 |
| goal difference / match | 0.453 | -0.008 ± 0.097 |
| goals against / match | 0.305 | +0.023 ± 0.064 |

Freezes: {'off': 4, 'overlap': 6}. Seeds where overlap differs from off on xG: 109 of 128 (must be most; else the lever leaked into both arms).

- shots against, overlap - off: +0.156 ± 0.095 -> not higher by > 2 SE 🟢

**PASS 🟢** (pass: shots against not higher by more than 2 SE)

## Notes (by hand, 2026-12-08)

- 🟢 Verdict against PREREGISTERED.md: shots against +0.156 ± 0.095 per match (1.6 SE), not
  higher by more than 2 SE. PASS. Real pairs (manager/slots.py): full-back 1 behind winger 8,
  full-back 4 behind winger 10. 128 seeds (7841-7968), both arms played; frozen files OK before
  and after.
- Leans the same way, not significant: xG against +0.056 ± 0.037 (1.5 SE), goals against
  +0.023 ± 0.064. Goal difference −0.008 ± 0.097, xG for +0.010 ± 0.051: no attacking gain shown.
- Freezes 4 (off) vs 6 (overlap). Leak check: overlap differs from off on xG in 109 of 128 seeds.
