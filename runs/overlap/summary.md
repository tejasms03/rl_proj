# Overlapping full-back, whole matches: result

Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). overlap - off, paired by seed, mean ± SE over 128 matches.

| measure | off | overlap - off |
|---|---|---|
| shots against / match | 0.641 | +0.156 ± 0.095 |
| xG against / match | 0.252 | +0.061 ± 0.037 |
| xG for / match | 0.690 | +0.020 ± 0.053 |
| goal difference / match | 0.242 | +0.094 ± 0.103 |
| goals against / match | 0.305 | +0.055 ± 0.063 |

Freezes: {'off': 14, 'overlap': 3}. Seeds where overlap differs from off on xG: 110 of 128 (must be most; else the lever leaked into both arms).

- shots against, overlap - off: +0.156 ± 0.095 -> not higher by > 2 SE 🟢

**PASS 🟢** (pass: shots against not higher by more than 2 SE)

## Notes (by hand, 2026-12-08)

- 🟢 Verdict against PREREGISTERED.md: shots against +0.156 ± 0.095 per match (1.6 SE), not
  higher by more than 2 SE. PASS. 128 seeds (7401-7528), both arms played; frozen files OK
  before and after.
- Leans the same way, not significant: xG against +0.061 ± 0.037 (1.6 SE), goals against
  +0.055 ± 0.063. The space behind the full-back is a plausible cost; worth watching when the
  overlap is used in styles. Goal difference +0.094 ± 0.103, xG for +0.020 ± 0.053.
- Freezes 14 (off) vs 3 (overlap): not a pass mark; noted only.
- Leak check: overlap differs from off on xG in 110 of 128 seeds.

## Superseded (2026-12-08 13:45)

The slots in this run came from the scrambled role labels (manager/slots.py on attack-run): the "full-backs" were centre-back 3 and holding mid 6. Not a full-back overlap test; see the v2 runs (overlap_v2) with the real pairs.
