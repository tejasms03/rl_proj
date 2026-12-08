# Strength test: result

Pass mark: `PREREGISTERED.md`. Columns = gap (our level - their level); one style all match;
GD per match, mean over seeds 7001-7024 (SE ~ shown per column).

| our style | gap -0.45 | gap -0.20 | gap +0.00 | gap +0.20 | gap +0.45 |
|---|---|---|---|---|---|
| default | -1.17 ± 0.21 | -1.12 ± 0.31 | -0.33 ± 0.22 | +0.08 ± 0.23 | +0.25 ± 0.25 |
| deep_block | +0.04 ± 0.09 | +0.21 ± 0.16 | +0.00 ± 0.23 | +0.50 ± 0.17 | +0.67 ± 0.23 |
| compact | +0.00 ± 0.12 | -0.17 ± 0.25 | +0.50 ± 0.29 | +0.42 ± 0.22 | +0.75 ± 0.24 |
| narrow | -0.67 ± 0.18 | -0.50 ± 0.26 | +0.00 ± 0.16 | +0.83 ± 0.21 | +0.88 ± 0.24 |
| wide | -1.83 ± 0.30 | -1.08 ± 0.35 | -0.62 ± 0.25 | -0.42 ± 0.27 | -0.17 ± 0.23 |
| press_low | -1.92 ± 0.31 | -1.29 ± 0.27 | -0.88 ± 0.30 | -0.42 ± 0.28 | +0.29 ± 0.27 |
| press_high | -1.17 ± 0.29 | -0.75 ± 0.27 | -0.04 ± 0.28 | -0.21 ± 0.38 | +0.08 ± 0.18 |

Overall best style (all levels): **compact**

- gap -0.45: best is deep_block, +0.04 ± 0.19 over compact on main seeds; sealed +0.17 ± 0.26 -> FAIL 🔴
- gap -0.20: best is deep_block, +0.38 ± 0.28 over compact on main seeds; sealed +0.00 ± 0.28 -> FAIL 🔴
- gap +0.00: best is compact (no switch candidate)
- gap +0.20: best is narrow, +0.42 ± 0.30 over compact on main seeds; sealed -0.12 ± 0.39 -> FAIL 🔴
- gap +0.45: best is narrow, +0.12 ± 0.34 over compact on main seeds; sealed -0.08 ± 0.45 -> FAIL 🔴

**Verdict: FAIL 🔴 (one style is best at every strength)**

## Where compact's lead shrinks (exploratory, not the pre-registered pass mark)

Each style minus compact, match by match on the same seed (main seeds 7001-7024), mean ± SE over the 24 seeds. Read-only analysis of the main run, added after seeing it; it does not replace the sealed test. Flags: ties = within 1 SE of compact; ahead = 1-2 SE above; beats = more than 2 SE above.

| style − compact | gap -0.45 | gap -0.20 | gap +0.00 | gap +0.20 | gap +0.45 |
|---|---|---|---|---|---|
| default | -1.17 ± 0.25 | -0.96 ± 0.44 | -0.83 ± 0.30 | -0.33 ± 0.32 | -0.50 ± 0.31 |
| deep_block | +0.04 ± 0.19 ties (within 1 SE) | +0.38 ± 0.28 ahead (1-2 SE) | -0.50 ± 0.28 | +0.08 ± 0.23 ties (within 1 SE) | -0.08 ± 0.32 ties (within 1 SE) |
| narrow | -0.67 ± 0.23 | -0.33 ± 0.37 ties (within 1 SE) | -0.50 ± 0.36 | +0.42 ± 0.30 ahead (1-2 SE) | +0.12 ± 0.34 ties (within 1 SE) |
| wide | -1.83 ± 0.34 | -0.92 ± 0.45 | -1.12 ± 0.39 | -0.83 ± 0.24 | -0.92 ± 0.36 |
| press_low | -1.92 ± 0.35 | -1.12 ± 0.34 | -1.38 ± 0.43 | -0.83 ± 0.26 | -0.46 ± 0.28 |
| press_high | -1.17 ± 0.33 | -0.58 ± 0.41 | -0.54 ± 0.38 | -0.62 ± 0.46 | -0.67 ± 0.22 |

- deep_block at gap −0.45 (we're 0.45 weaker): +0.04 ± 0.19 → ties (within 1 SE); does not beat compact (> 2 SE).
- gap +0.20: beats compact by > 2 SE: nothing; tie or ahead within 2 SE: deep_block +0.08 ± 0.23, narrow +0.42 ± 0.30.
- gap +0.45: beats compact by > 2 SE: nothing; tie or ahead within 2 SE: deep_block -0.08 ± 0.32, narrow +0.12 ± 0.34.
