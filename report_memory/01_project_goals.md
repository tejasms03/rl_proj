# 01: Project goals (for the Introduction and Conclusion)

## In one paragraph

We teach computer-controlled footballers to play **11-a-side football as a team, directed by a coach**. Eleven player agents learn through reinforcement learning (RL, learning by trial and error from rewards) to carry out simple jobs ("duties") such as *press the opponent on the ball*, *mark their striker* or *stay wide*. A separate **manager agent** (the coach) watches the match and decides which duty each player gets, changing them during the match when something isn't working. The environment is **Google Research Football (GRF)**, an open-source 3D football game for AI research, which we patched to be more realistic.

## Research question

**Does a coach AI that changes its players' instructions during a match beat sticking to one fixed tactic?**

## Hypotheses

| ID | Hypothesis |
|---|---|
| H1 | Players follow their duties, and switching tactics measurably changes where they play and win the ball. |
| H2 | A manager that changes instructions mid-match beats the best single fixed tactic on goal difference. |
| H3 | A small early bonus for doing your duty (faded to zero later) speeds up learning. |
| H4 (stretch) | Players trained on duty "building blocks" can carry out duty combinations they never saw in training. |

## Comparison ladder (planned; same compute, same opponents, 2-3 seeds, 100+ matches each)

| Version | What it is |
|---|---|
| B0 | No duties: plain multi-agent PPO, rewarded for goals only |
| B1 | Players given named duties |
| B2 | Players given building-block duties |
| M0 | Best fixed tactic (no manager) |
| M1 | Manager picks one of six preset tactics |
| M2 | Manager directs individual players |

**Pass marks fixed in advance:**
- Following duties may cost at most 10% win rate compared with B0.
- B2 is kept only if within about 5% of B1.
- M2 is kept only if it beats M1 against varied opponents.
- The main claim holds if M1 or M2 beats M0.
- Every rung that fails is reported honestly.

## Scope decisions that shape the report

- **11v11 only** for everything submitted (decided 2026-11-17). Small drills are used as training steps only.
- Opponent: the game's built-in rule-based AI (easy → hard), later our own scripted team and self-play. Opponents must **vary in style**, or one tactic just wins and the manager learns nothing.
- Players see what a human would see on screen (full information about positions, no hidden state).

## Why it is interesting (framing for the intro)

- Football is a **multi-agent, partially cooperative, long-horizon** problem with sparse rewards (goals are rare: about 2 per match).
- Real coaching is **hierarchical**: the coach decides slowly (every ~10 s, at restarts), players act every 0.1 s. This is a natural hierarchical-RL / semi-MDP setup (decisions of uneven length).
- Most GRF research trains one team policy for winning. Our twist is **instructable players** plus a **manager that adapts tactics mid-game**, which is closer to how real teams work and makes the agents' behaviour more interpretable (you can read the duty each player was given).
