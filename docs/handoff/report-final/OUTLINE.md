# Final report: outline for the whole team (written 2026-12-10, checked against the repo)

**For:** each teammate and their AI. Fill your part from your own hand-over (listed per section).
**The brief (course):** at most 6 pages, IEEE format; must include the GitHub link and these six
sections: Introduction, AI & Society, Related work, Methodology, Experiments and results, Conclusion.
**Repo link for the report:** https://github.com/tejasms03/rl_proj (branch with the newest work: `attack-run`).

## Rules for whoever fills a section (and their AI)

1. **Every number names its file.** Copy numbers from the file named here; never from memory or an older
   draft. If you can't find the file, write "NOT VERIFIED" and ask the section owner.
2. **Mark the kind of result:** "frozen test" (pass mark written and committed before the run, fresh
   seeds) gives a verdict; "screen" (spare seeds) only picks or diagnoses and must say "screen".
3. **Numbers:** mean ± SE over matches, with n. Paired by seed when two versions are compared.
4. **The current system is not the 2026-11 proposal.** No per-player duties, no RL-trained outfield
   players in the manager's team, no six presets. Full list:
   `docs/handoff/report-manager/manager_context_v3.md` §1 and §8 (12 known inconsistencies).
5. **Failed tests are results.** Report them with what they rule out.
6. **Names:** gegenpress, gegenpress V2 (demo) = `gegen2_last`, compact, low block, low block CP,
   Bait and Break, wing play, the bot (human-like bot), the engine AI. No other names for these.

## Page budget (proposal, an estimate: two-column IEEE ≈ 800-900 words per page with figures)

| Section | Pages | Owner (fills it) | Main source |
|---|---|---|---|
| Abstract + I. Introduction | 0.5 | Tejas | `manager_context_v3.md` §0 |
| II. AI & Society | 0.75 | whoever kept the class readings | class readings (not in the repo) |
| III. Related work | 0.5 | any; each adds 1-2 refs for their part | see list below |
| IV. Methodology | 1.75 | Tejas (engine, levers, styles, manager); others one paragraph each | hand-overs below |
| V. Experiments and results | 1.75 | Tejas (manager); others one paragraph each | result files below |
| VI. Conclusion | 0.25 | Tejas | this outline |
| References | 0.5 | any | |

---

## Abstract + I. Introduction (0.5 page)

- **Goal, as planned (2026-11):** a coach AI (the manager) that changes its team's instructions during
  a match, and the question: does a manager that changes instructions mid-match beat the best fixed
  tactic? (`docs/CONTEXT.md`, "The project in plain words")
- **What the system became (2026-12-07):** all 11 of our players are the game's own AI in our patched
  engine; the manager picks the team's **style**, built from engine **levers** we added.
  One paragraph ready to adapt: `manager_context_v3.md` §0.
- **The game:** Google Research Football (GRF), 11 v 11, patched for realism (physics, ball flight,
  offside, El Clásico look). Patch list: `docs/handoff/patches/engine_patches.pdf`.
- **Demo framing:** one human plays one Madrid player against our Barça (gegenpress V2 (demo)).
- **Contributions (3 bullets, proposal):** (1) a patched GRF engine whose AI team is controllable
  per player from Python (levers), each checked to change nothing when off; (2) team styles built from
  levers and tested with written pass marks; (3) a manager trained with PPO, and the finding that with
  these styles switching gains nothing.

## II. AI & Society (0.75 page) — NOT in the repo

The repo has nothing on this; it must come from the class readings. Prompts to cover (proposal):
- **Positive:** tactical analysis for small clubs and coaches without analysts; training partners that
  adapt to a player; teaching tactics; accessible game AI.
- **Negative:** surveillance and player-tracking data (consent, who owns it); scouting and contract
  decisions by models that copy bias; betting and match-fixing risk from match prediction;
  over-reliance on a model's recommendation; job loss for analysts.
- **Issues seen in our own project (verified, usable as examples):**
  - *A model can look good for the wrong reason:* one 8-seed result (+0.75) was luck
    (`CLAUDE.md` shared standards), and a 10-seed screen's +1.40 ± 0.59 for Bait and Break disappeared
    at 40 seeds (`docs/v3/BAIT_RESULT_PREREG.md`, verdict: no difference shown).
  - *A proxy metric can mislead:* xG in our game is almost a shot count (xG ≈ 0.35 × shots) and missed
    why low block wins (it concedes 28% of shots faced vs 34-41%) (`docs/DECISIONS.md`, 2026-12-03 rows).
  - *A bot fitted to one person:* the bot matches Tejas's play on 12 of 13 measures but scores far less
    (0.23 vs his 0.80 per match) (`docs/human_bot/RESULT_v2.md`): models of people are partial.
- **Remedies:** pre-registered pass marks; reporting failed tests; human in the loop for decisions;
  consent and data minimisation for tracking data; open code (our repo is public).

## III. Related work (0.5 page)

Each item: one or two sentences, then how our project relates. **Check every citation** (authors,
year, venue) before it goes in; the list below gives names to look up, not verified references.
- Google Research Football environment (Kurach et al., 2020): our base game.
- PPO (Schulman et al., 2017): the manager's learning method.
- Multi-agent PPO / MAPPO (Yu et al.): the outfield network plan (O1, branch `mappo-of`).
- Imitation learning / DAgger (Ross et al., 2011): our attempt to copy the engine AI (dead end, below).
- Expected goals (xG) models in football analytics: our xG table (`value/xg.py`).
- Hierarchical RL / options (a high-level policy choosing sub-behaviours): the manager choosing styles.
- **Link to class topics:** agents and environments, search vs learning (rule-based team vs RL),
  reward design and reward hacking (points vs xG), evaluation and statistical testing.

## IV. Methodology (1.75 pages)

**A. The engine (Tejas).** Patched GRF; run with `PYTHONPATH=<engine pin>:upstream:.`; both teams'
difficulty set explicitly (defaults are unequal: left 1.0, right 0.6; difficulty scales every
player's stats by 0.3 + 0.7 × difficulty). Source: `manager_context_v3.md` §2; `docs/DECISIONS.md`
2026-12-03.

**B. Levers and the inert check (Tejas).** One Python function per behaviour (back-line height, how
many press, a player's position offset, on-ball habit, marking, …), list in `manager_context_v3.md`
§3.1. Every lever is off by default and checked to give a step-for-step identical match when off
(`manager.marking_check --inert-trace`, `--compare`).

**C. Styles (Tejas).** Combinations of levers: gegenpress, gegen2, low block, low block CP, compact,
Bait and Break, wing play. Exact definitions: `manager/style_registry.py` (docstring at the top) and
`manager_context_v3.md` §3.2. Demo style: gegenpress V2 (demo) = gegen2 + last man 10 m deeper
without the ball.

**D. Opponents.** (1) the engine AI with one on-ball habit per match (short passer, long ball,
dribbler, quick counter, through ball, crosser), `manager_context_v3.md` §3.3; (2) **the bot**:
a rule-based player fitted to Tejas's recorded games (`docs/human_bot/`).

**E. The manager (Tejas; v1 Aniketh).** PPO, decisions on events (goal, shot against, ball won/lost
in a dangerous area, else every 30 s), 13-15 observation numbers read from play (never the habit's
name). Reward: match points (v1); dense net-xG tried in v2a and stopped at update 14.
`manager_context_v3.md` §5.1-5.2; `docs/manager_v1/REPORT.md` and `docs/manager_v2/` on branches
`manager-v1` / `manager-v2`.

**F. Testing method (all).** Paired seeds; mean ± SE over matches; pass marks written, dated and
committed before the run; frozen tests vs screens.

**G. Other parts of the project (one paragraph each, owner fills from their hand-over):**
- Outfield network / MAPPO and imitation of the engine AI (O1): `docs/handoff/imitation/`; branch `mappo-of`.
- Moment policies and set pieces (Rolando, Rodrigo): `docs/handoff/moment-policies/`; branch `moment-policies`.
- Goalkeeper network (G): `docs/roles/goalkeeper.md`; branch `goalkeeper`.
- Sweeper keeper for the engine's keeper (Bernard): `docs/handoff/bernard-sweeper/`.
- Scout (Aniketh): `docs/handoff/scouting/`; branch `scout` (named in `manager_context_v3.md` §6.2).
State clearly whether each part is in the final system or was explored and left out.

## V. Experiments and results (1.75 pages)

Suggested figures (proposal): one table of frozen tests (below); one bar chart of the plain-AI test.

**Verified results (manager side; copy from the named file):**

| Test (kind) | Result | File |
|---|---|---|
| Gegenpress vs the default team (frozen, n = 40) | PASS: back line +7.97 ± 1.16 m, regains in their half +7.68 ± 1.05, xG against −0.377 ± 0.118 | `runs/gegenpress_test/summary.md` via `manager_context_v3.md` §4.1 |
| Our styles vs GRF's hard AI (frozen, n = 200 per arm) | gegen2: 111 W / 75 D / 14 L, points +0.78 ± 0.11 vs the plain AI, net xG +0.99 ± 0.08: PASS | `runs/vs_plain_ai_test/summary.md`; `manager_context_v3.md` §6.1 |
| Manager v1 (screen) | picks gegen at all 1881 decisions = always-gegen | `docs/manager_v1/REPORT.md` (branch `manager-v1`) |
| Manager v2 (frozen) | always gegen2: no style beats it for any habit | `docs/manager_v2/RESULT.md` (branch `manager-v2`) |
| Picking the style per opponent, engine AI vs engine AI, 7 styles (frozen) | FAIL: no gain; one fixed style (compact) beat the rest | `docs/DECISIONS.md` 2026-12-06 |
| Compact vs gegenpress V2 (demo) head to head (frozen rule, n = 40 seeds × 2 sides) | compact wins: +0.38 ± 0.10 goals per match | `docs/v3/H2H_PREREG.md` |
| The bot vs Tejas's play (frozen marks) | PASS on 12 of 13 measures; scores 0.23 vs his 0.80 per match | `docs/human_bot/RESULT_v2.md` |
| Bait and Break vs the bot (frozen, n = 40) | no difference shown (screen's +1.40 ± 0.59 was luck) | `docs/v3/BAIT_RESULT_PREREG.md` |
| AI finishing v3 (frozen) | PASS: open-goal conversion +0.18 ± 0.03; goals per match unchanged | `docs/ai_finish/RESULT_v3.md` |
| Offside-aware passing (screen, n = 40) | Barça offsides 2.45 → 0.28 per match; goals +0.05 ± 0.20 | `docs/offside_aware/RESULT.md` |
| Shot fixes, 2026-12-10 (four frozen tests vs the bot) | all FAIL on goals; aiming 2.6 m inside cut wides −0.53 ± 0.26 | `docs/v3/SHOT_{PULL,TARGET,NOISE,TURN}_PREREG.md` |
| xG in our game | xG ≈ 0.35 × shots; xG diff vs goal diff r = 0.71 | `docs/DECISIONS.md` 2026-12-03 |

**Other parts:** each owner adds their headline result with its file (or "explored, not used").

**Discussion points (verified):** both managers learned "always one style" because one style dominates
every opponent we built; the research question is answered "not with the styles we have"
(`manager_context_v3.md` §8 item 6). Weakness found in human play: gegenpress V2 (demo) concedes
fast counters into the space behind its high line (Tejas's games, 2026-12-10: 11 of 12 goals in
≤ 3 touches; logs in `logs/`, not committed). Label this "observed in one player's games".

## VI. Conclusion (0.25 page)

- What worked: a controllable engine AI (levers + inert checks); styles that beat GRF's hard AI
  (frozen); a careful testing method that caught lucky results.
- What didn't: learning to switch styles (nothing to gain with current styles); imitation of the
  engine AI (dead end); four shot fixes on 2026-12-10.
- Next (proposal): styles that beat gegen2 somewhere (the scout), a sweeper keeper against counters,
  a final manager test on fresh seeds (`manager_context_v3.md` §8 item 8, §9).

## Open items before submission (owner)

- Section II content from the class readings (team).
- Citations checked (team).
- Each "other part" paragraph and its result file (each owner).
- Final-test seed range and whether to mention it (Tejas, `manager_context_v3.md` §9).
- Length check against 6 pages in the IEEE template (whoever assembles).
