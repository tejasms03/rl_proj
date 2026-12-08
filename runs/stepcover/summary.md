# Stepping out suspended during the press: result

Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Arm - off, paired by seed, mean ± SE over 128 matches.

| measure | off | step - off | cover - off | cover_step - off |
|---|---|---|---|---|
| shots against / match | 0.750 | +0.102 ± 0.116 | +0.305 ± 0.111 | +0.312 ± 0.119 |
| xG against / match | 0.290 | +0.033 ± 0.045 | +0.099 ± 0.043 | +0.101 ± 0.045 |
| xG for / match | 0.681 | -0.022 ± 0.059 | -0.266 ± 0.059 | -0.214 ± 0.064 |
| goal difference / match | 0.383 | -0.023 ± 0.120 | -0.398 ± 0.109 | -0.367 ± 0.107 |
| goals against / match | 0.188 | +0.164 ± 0.062 | +0.211 ± 0.066 | +0.289 ± 0.071 |

Freezes: {'off': 8, 'step': 7, 'cover': 5, 'cover_step': 0}

- (1) shots against, cover_step - off: +0.312 ± 0.119 -> higher by > 2 SE 🔴
- (2) shots against, cover_step - cover: +0.008 ± 0.127 -> not higher by > 2 SE 🟢

**FAIL 🔴** (pass: both (1) and (2))
