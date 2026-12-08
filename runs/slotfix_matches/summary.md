# Slot-fix re-test, whole matches: each arm vs off

Pre-registration: `PREREGISTERED.md`. Arm - off, paired by seed, mean ± SE over 128 matches. **bold** = more than 2 SE from 0.

| per match | off | press - off | mind_att - off | mind_anchor - off |
|---|---|---|---|---|
| goal difference | 0.453 | -0.148 ± 0.118 | **-0.586 ± 0.132** | **-0.469 ± 0.119** |
| goals for | 0.773 | -0.125 ± 0.105 | **-0.305 ± 0.102** | **-0.383 ± 0.097** |
| goals against | 0.320 | +0.023 ± 0.068 | **+0.281 ± 0.093** | +0.086 ± 0.080 |
| xG for | 0.747 | +0.053 ± 0.070 | **-0.195 ± 0.067** | **-0.225 ± 0.059** |
| xG against | 0.246 | -0.002 ± 0.035 | **+0.260 ± 0.048** | **+0.147 ± 0.044** |
| shots against | 0.656 | -0.008 ± 0.095 | **+0.672 ± 0.124** | **+0.391 ± 0.115** |

Freezes (matches): {'off': 9, 'press': 11, 'mind_att': 20, 'mind_anchor': 18}

## Verdicts (pass marks frozen in PREREGISTERED.md)

- Press (fixed back line): (1) xG for vs off +0.053 ± 0.070 -> not lower by > 2 SE 🟢; (2) shots against vs off -0.008 ± 0.095 -> not higher by > 2 SE 🟢; **PASS 🟢**
- Mindset with anchors: (1) xG for vs off -0.225 ± 0.059 -> lower by > 2 SE 🔴; (2) shots against vs off +0.391 ± 0.115 -> higher by > 2 SE 🔴; **FAIL 🔴**
- Mechanism (no pass mark): xG against, anchors - attack only: -0.112 ± 0.054
- Mechanism (no pass mark): shots against, anchors - attack only: -0.281 ± 0.137
