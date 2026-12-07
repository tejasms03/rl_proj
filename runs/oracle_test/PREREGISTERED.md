# Oracle-value test: pass marks (written 2026-12-06, before any oracle data was recorded)

Question: is the game AI's move choice (deterministic in open play, `runs/dice_ceiling`) predictable
once the model gets the AI's own internal values, and which ones? Decides whether imitation /
DAgger of moves is dead (O1's reading) or missing specific inputs.

Data: AI vs AI, 0.95 both, all outfield players AI, shadow 2 (play unchanged), seeds 201-222 train,
223-224 validation (epoch choice), 225-230 test. Labels and rows as O1's (executed command, every
open-play step, left outfield). Same model (MLP 2x256, dropout 0.1, weight decay 1e-4) for every
input set; epoch chosen by validation loss only.

Primary number: top-1 move accuracy near their carrier (<= 15 m), all open-play rows, test
matches (comparable to O1's copy 0.50 and keep-moving 0.49). SE over the 6 test matches; gains
paired by match.

Validity gate: the BASE model (physical state + own-velocity direction) must reach >= 0.47 near
their carrier (keep-moving level). Below that the test is void and nothing is read.

Outcomes (ALL = base + every oracle group):
- ALL >= 0.65 and ALL - BASE > 2 SE: the missing information is found; imitation of moves is not
  a dead end. The single groups say which value carries it.
- ALL < 0.55 or ALL - BASE <= 2 SE: supports O1: the decision depends on something deeper (e.g.
  the support-position force field or controller memory, not exposed here).
- In between: partial; report as such.
These marks are proposals made by the manager's session; not changed after seeing results.
