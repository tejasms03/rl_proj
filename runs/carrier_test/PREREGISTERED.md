# Pre-registration: piece C, Aggressive_MF as low block's counter carrier (2026-12-08, Rolando)

Frozen before any counted match. Script: `manager/carrier_test.py` (sha256 in `frozen.sha256`).
Brief: `docs/handoff/moment-policies/brief.md` §2.4, pass mark §4 C.

- **Counted run:** seeds 14200-14239 (40 matches), habits rotated by seed (`seed % 5`: short_passer,
  long_baller, dribbler, quick_counter, through_ball; 8 each); our side low block; both teams hard AI 0.95;
  up to 12 deep regains per match, at least 5 s apart. macOS, Rolando's machine, engine built from
  `moment-policies` after merging attack-run 3b9669f.
  `PYTHONPATH=upstream:. python -m manager.carrier_test --seeds $(seq 14200 14239) --jobs 6 --out runs/carrier_test --title "Aggressive_MF as low block's counter carrier: counted run"`
- **Arms, paired per regain (same snapshot):** `ai` (the AI keeps the carrier) vs `amf`
  (`checkpoints/Aggressive_MF/actor.pt`, greedy, carrier only, until 5 s / lost / a team-mate has it /
  ball loose > 5 m from him / play stops; then the AI).
- **Measures (10 s from the regain):** final third reached (one of ours on the ball at raw x > 1/3);
  ball lost (theirs on it). Per regain amf - ai, averaged per match, mean ± SE over the 40 matches.
- **PASS** if final third amf - ai > +2 SE **and** ball lost amf - ai < +2 SE. Otherwise **FAIL**:
  low block keeps the AI carrier and C gets no training (plan step "Phase 4 fails clearly").
- **Harness check (passed before freezing):** a carrier handed to `DeferAI` reproduces the `ai` arm
  exactly (seed 14101, 6/6 regains identical).
- **Seen before freezing:** the screen, seeds 14100-14119 (`runs/carrier_screen/summary.md`): final third
  -0.107 ± 0.031, lost +0.109 ± 0.027 (20 matches), and a diagnosis on 14100-14109. Nothing was tuned on
  it: the checkpoint and the harness are unchanged since the screen.
