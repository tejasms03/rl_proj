# Strength test: result

Pass mark: `PREREGISTERED.md`. Columns = gap (our level - their level); one style all match;
GD per match, mean over seeds 6001-6024 (SE ~ shown per column).

| our style | gap -0.35 | gap -0.15 | gap +0.00 | gap +0.15 | gap +0.35 |
|---|---|---|---|---|---|
| default | -0.96 ± 0.27 | -0.42 ± 0.29 | -0.12 ± 0.27 | +0.08 ± 0.32 | +0.12 ± 0.29 |
| deep_block | -0.29 ± 0.09 | +0.25 ± 0.18 | +0.04 ± 0.14 | +0.12 ± 0.14 | +0.62 ± 0.18 |
| compact | -0.33 ± 0.16 | +0.42 ± 0.19 | +0.75 ± 0.21 | +0.42 ± 0.25 | +1.00 ± 0.23 |
| narrow | -0.62 ± 0.19 | -0.08 ± 0.22 | +0.25 ± 0.19 | +0.38 ± 0.21 | +0.67 ± 0.24 |
| wide | -1.17 ± 0.20 | -1.04 ± 0.19 | -0.17 ± 0.23 | +0.38 ± 0.25 | +0.25 ± 0.24 |
| press_low | -1.21 ± 0.29 | -0.25 ± 0.22 | -0.08 ± 0.23 | +0.29 ± 0.25 | +0.67 ± 0.30 |
| press_high | -0.83 ± 0.22 | -0.46 ± 0.22 | +0.00 ± 0.27 | +0.00 ± 0.25 | +0.58 ± 0.31 |

Overall best style (all levels): **compact**

- gap -0.35: best is deep_block, +0.04 ± 0.16 over compact on main seeds; sealed +0.12 ± 0.19 -> FAIL 🔴
- gap -0.15: best is compact (no switch candidate)
- gap +0.00: best is compact (no switch candidate)
- gap +0.15: best is compact (no switch candidate)
- gap +0.35: best is compact (no switch candidate)

**Verdict: FAIL 🔴 (one style is best at every strength)**
