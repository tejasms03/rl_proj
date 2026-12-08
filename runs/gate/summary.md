# Gate test: result

Pass mark: `PREREGISTERED.md` (SHA-256 in `frozen.sha256`, written before any match).
GD = our goals - theirs; gains are paired by seed vs compact all match, mean ± SE over matches.

## Main seeds 1-64: gain of each single-state rule vs compact

| style | leading | level | losing |
|---|---|---|---|
| default | +0.12 ± 0.10 | -0.38 ± 0.18 | -0.16 ± 0.08 |
| deep_block | +0.00 ± 0.09 | -0.36 ± 0.16 | -0.03 ± 0.09 |
| narrow | +0.02 ± 0.11 | -0.12 ± 0.19 | -0.08 ± 0.08 |
| wide | -0.27 ± 0.11 | -0.59 ± 0.15 | -0.19 ± 0.09 |
| press_low | -0.05 ± 0.10 | -0.64 ± 0.18 | -0.06 ± 0.07 |
| press_high | -0.03 ± 0.10 | -0.67 ± 0.19 | -0.17 ± 0.08 |

compact all match, GD +0.39 ± 0.11 (n = 64)

## Cross-fitted (picked on one half, scored on the other; per state, diagnostic)
- even -> odd: leading: default -0.09 ± 0.09; level: compact (0); losing: compact (0)
- odd -> even: leading: compact (0); level: compact (0); losing: compact (0)

## Confirmed rule (picked on all main seeds): leading>default

Sealed seeds 65-128: gain -0.062 ± 0.080 (n = 64): **FAIL 🔴** (pass: > 2 SE)
