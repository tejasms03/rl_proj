# Slot-fix re-test, whole matches: each arm vs off

Pre-registration: `PREREGISTERED.md`. Arm - off, paired by seed, mean ± SE over 128 matches. **bold** = more than 2 SE from 0.

| per match | off | roles - off | roles_mind - off |
|---|---|---|---|
| goal difference | 0.312 | +0.086 ± 0.113 | -0.078 ± 0.111 |
| goals for | 0.539 | +0.070 ± 0.099 | -0.109 ± 0.099 |
| goals against | 0.227 | -0.016 ± 0.058 | -0.031 ± 0.055 |
| xG for | 0.676 | -0.016 ± 0.059 | -0.130 ± 0.070 |
| xG against | 0.219 | -0.058 ± 0.032 | -0.011 ± 0.039 |
| shots against | 0.562 | -0.141 ± 0.081 | +0.000 ± 0.102 |
| CB2 - CB3 height, m (they have it) | 7.486 | **-5.679 ± 0.517** | **-7.574 ± 0.465** |

Freezes (matches): {'off': 11, 'roles': 16, 'roles_mind': 21}

## Verdicts (pass marks frozen in PREREGISTERED.md)

- Roles: (1) shots against vs off -0.141 ± 0.081 -> not lower by > 2 SE 🔴; (2) xG for vs off -0.016 ± 0.059 -> not lower by > 2 SE 🟢; **FAIL 🔴**
- Mindset with anchors on roles: (1) xG for vs roles -0.114 ± 0.067 -> not higher by > 2 SE 🔴; (2) shots against vs roles +0.141 ± 0.088 -> not higher by > 2 SE 🟢; **FAIL 🔴**
- Mechanism (no pass mark): CB2 - CB3 height, roles - off: -5.68 ± 0.52 m
