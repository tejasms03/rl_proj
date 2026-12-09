# Manager v1 counted test: pass marks (DRAFT, for Tejas to agree; not frozen)

*Drafted 2026-12-08 23:55. Once agreed it is copied to `runs/manager_v1/PREREGISTERED.md`, dated,
hashed (`shasum -a 256`) and committed before any counted match.*

**Seeds.** 15900-15999 (100 seeds), each played under all 15 habit × gap combos (5 habits ×
weaker / equal / stronger): 1500 matches per arm, paired by (seed, habit, gap). Used once, only
after this file is frozen. (Tejas, 2026-12-08: replaces 100 rotated matches, which could not reach
2 SE ≈ 0.32 points against an oracle gain of ≈ 0.13.)

**Arms (4).** `manager` (checkpoint below, greedy), `always_gegen`, `random_choice` (uniform at each
decision), `control_shuffled` (same training, observation from another match; at test time it sees
the manager's observation from the next seed's match with the same combo).

**Checkpoint.** Chosen on 15800-15899 only, before freezing: the checkpoint with the highest mean
points per match among those evaluated (v1b updates 50 and 100), named here with its sha256:
`<filled in when frozen>`.

**Primary measure.** Points per match (win 3, draw 1, loss 0). Mean ± SE over matches, paired.

- **P1 (primary):** manager − always_gegen points > 2 SE.
- **P2:** manager − random_choice points > 2 SE.
- **P3 (no harm):** manager − always_gegen goals against not > +2 SE.
- **Control (must fail):** control_shuffled − always_gegen points must not be > 2 SE. If it passes,
  the gain does not come from reading the match (leak or bug), and P1 is not claimed.

**Reported alongside, not pass marks:** net xG (for − against) per arm and paired differences;
P1 with SE over seeds (each seed's mean over its 15 matches, n = 100) as a check; all tables by gap
and by habit (secondary; 8 groups, so one past 2 SE can be luck). 4 pass marks are tested.

**Run.** `PYTHONPATH=ops/local/engine_mv1:upstream:. nice -n 19 $PY -m manager.v1.eval --ckpt <ckpt>
--control runs/manager_v1/v1b_shuffled/ckpt_<same update>.pt --seeds 15900 15999 --all-combos
--arms manager always_gegen random_choice --out runs/manager_v1/counted` (≈ 6000 matches,
≈ 3.5 h on 6 processes at 2.1 s per match).
