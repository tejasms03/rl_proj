# Which duty leaks shots: result

Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Arm - off, paired by seed, mean ± SE over 128 matches.

| measure | off | press - off | step - off | both - off |
|---|---|---|---|---|
| shots against / match | 1.320 | -0.008 ± 0.074 | -0.031 ± 0.037 | +0.000 ± 0.048 |
| xG against / match | 0.480 | -0.001 ± 0.026 | -0.012 ± 0.013 | +0.000 ± 0.018 |
| xG for / match | 0.544 | -0.110 ± 0.038 | -0.041 ± 0.021 | -0.041 ± 0.021 |
| goal difference / match | -0.055 | -0.102 ± 0.060 | -0.070 ± 0.035 | -0.078 ± 0.036 |
| goals against / match | 0.562 | -0.039 ± 0.055 | -0.008 ± 0.036 | +0.000 ± 0.037 |

Freezes: {'off': 5, 'press': 8, 'step': 6, 'both': 5}

- press alone, shots against: -0.008 ± 0.074 -> no leak shown (within 2 SE) 🟢
- step alone, shots against: -0.031 ± 0.037 -> no leak shown (within 2 SE) 🟢
