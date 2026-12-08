# Which duty leaks shots: result

Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Arm - off, paired by seed, mean ± SE over 128 matches.

| measure | off | press - off | step - off | both - off |
|---|---|---|---|---|
| shots against / match | 0.695 | +0.445 ± 0.117 | +0.000 ± 0.095 | +0.625 ± 0.120 |
| xG against / match | 0.270 | +0.143 ± 0.043 | -0.009 ± 0.036 | +0.210 ± 0.045 |
| xG for / match | 0.664 | -0.218 ± 0.055 | +0.024 ± 0.055 | -0.162 ± 0.057 |
| goal difference / match | 0.250 | -0.172 ± 0.110 | +0.086 ± 0.114 | -0.383 ± 0.105 |
| goals against / match | 0.328 | +0.039 ± 0.078 | -0.016 ± 0.070 | +0.234 ± 0.076 |

Freezes: {'off': 11, 'press': 5, 'step': 7, 'both': 5}

- press alone, shots against: +0.445 ± 0.117 -> LEAKS (> 2 SE) 🔴
- step alone, shots against: +0.000 ± 0.095 -> no leak shown (within 2 SE) 🟢
