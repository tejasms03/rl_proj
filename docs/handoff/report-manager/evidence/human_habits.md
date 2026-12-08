# Human-habit opponents: scope (2026-12-08, proposal, Tejas's call)

**Why.** The demo opponent is one human controlling one player; the other 10 keep the engine's
default shape (assumption: GRF gives the human no tactics menu). So the opponent varies in **on-ball
habits only**. Training opponents today vary team shape and press (`manager/style_counter.py`
STYLES, picked per match from the seed, `manager/ai_env.py` line 63), an axis a human cannot
change. To learn to read the human, the manager needs opponents that play like humans:
**default shape + one on-ball habit**.

**What exists.** A per-player on-ball style in the engine: `TeamAIController::SetOnBallStyle`
(`teamAIcontroller.cpp` line 1612), used in `ElizaController` when the carrier picks a pass
(`elizacontroller.cpp` ~986) and before the panic clear (~1024). Python:
`set_on_ball_style(side, player, style)`, styles `stopper` (clears long under pressure in his half)
and `ball_player` (never panic-clears; short pass when its odds are ≥ 60% of the best long one).
`ball_player` on all 10 outfield players is already a short-passing habit.

## The habits (one engine on-ball style each, set on all 10 of their outfield players)

| habit | the human does | engine change (proposal) | signature check (vs default, > 2 SE) | our style that should beat it |
|---|---|---|---|---|
| short passer | keeps it, short passes | exists: `ball_player` | pass length ↓, possession ↑ | gegenpress |
| dribbler | carries it at our defence | new: pass only if rating beats keeping it by a margin; else dribble | spell length ↑, passes ↓ | gegenpress |
| long ball | skips midfield to the striker | new: long/high when odds ≥ 60% of the short one | pass length ↑, forward share ↑ | low block |
| crosser | goes wide, crosses | new: wide carrier in final third picks a high ball into the box (reuse the cross race in `overlap-fix`) | crosses ↑ | low block |
| counter | goes forward fast after winning it | new: for 5 s after a regain, forward passes weighted up | time from regain to shot ↓ | low block |

Signatures read from `manager/probe_report.side_metrics` (`pass_len_m`, `pass_forward_share`,
`possession`, `passes`, `regain_x_m` exist; crosses and regain-to-shot time need adding).

## Order (proposal)

1. **Short passer and long ball first.** They are one style each, they split our two styles
   cleanly, and `ball_player` already exists.
2. Signature check for both: 24 spare seeds, game AI 0.95 v 0.95, habit on their side, our side
   default.
3. Then the style duel against habits: gegenpress and low block vs short passer and long ball. The
   manager can only learn if the best style differs by habit (cross-fitted gain > 2 SE, the check-3
   design in `runs/style_duel/PREREGISTERED.md`).
4. Dribbler, crosser and counter after that.

Not in scope: a model of a real human's mistakes, reaction time or player switching. Rule: every
habit must pass its signature check before any training uses it.
