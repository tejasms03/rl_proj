# Reward audit: can the shape be exploited over a goal?

Run this check on every reward shape **before** a smoke test or a run, and again on the run's
measured numbers after it. Record the result next to the run in `outfield/checkpoint_log.md`.

The principle: a goal is the objective. No behaviour that doesn't try to score may earn more than
one that does, no way of ending an episode without a goal may cost less than a failed attempt, and
every shaping term must stay below the goal and be policy-invariant or capped.

## 1. Enumerate the endings

List every way an episode can end and the best and worst return each can collect, with every term
at its cap (ignore potential-based terms here; they are checked in step 7):

| Ending | Terms that fire | Return R |
|---|---|---|

Typical endings in an attack drill: goal (from inside / outside the shooting range), shot that
misses or is saved, ball lost before any shot, ball out of play (not from a shot), time-out.

## 2. Goal dominance

    max over non-goal endings of R  <  min over intended goal endings of R

The margin is how much a goal is worth over the best thing the policy can do without one. If a
goal ending is deliberately discounted (e.g. `far_goal`), note that it may fall below the
non-goal maximum; that is the intent, but say so.

## 3. No free exit

    R(failed attempt)  >=  R(e)   for every other non-goal ending e (lost ball, out, time-out, stall)

"Failed attempt" = the policy did the thing we want (e.g. a shot from range) and it didn't score.
Every cheaper ending becomes the policy: time-out free -> stalling (no-dribble probe, 65%
time-outs); out of play free -> kick-away (run 4); lost ball expensive -> stalling (`attack_fail`).

## 4. Safe strategy vs trying to score

Let R_safe be the return of the best behaviour that never tries to score (fully reliable), and
R_try(p) = p * R_goal + (1 - p) * R_fail the return of trying, with p the goal rate it achieves.
Break-even goal rate:

    p* = (R_safe - R_fail) / (R_goal - R_fail)

The shape is exploitable if p* is above the goal rate the policy actually reaches (measured, or
honestly expected for the stage). Best is p* <= 0: trying is never worse, because the safe
behaviour's rewards are also collected by the attempt. Example (B_4v4, first full run): two
completed passes then losing the ball = +0.7 - 0.3 = +0.4 with no shot; trying gives the same
passes plus a shot, but missing was worth 0.7 and nothing paid for the shot itself, so the policy
learned to pass twice and lose the ball (goals stayed at ~13%).

## 5. Risky intermediate actions (passes, dribbles past a defender)

For an action that pays G when it succeeds and costs C when it fails (including the cost of the
episode ending it causes), it pays off above the success rate

    c* = C / (G + C)

Compare c* with the success rate early in training (near 0 for a new skill). If c* is high, the
policy learns never to try (runs 2-5: no passing). Keep failure costs small until the skill exists.

## 6. Caps

Every positive per-event term must be capped per episode, and

    sum of all capped bonuses (no goal)  <  goal value

Check also that repeating an action (pass back and forth, re-entering a zone) can't collect more.

## 7. Potential-based terms (chase, approach, duty_pot)

- Shaping gamma = the trainer's `ppo.gamma` (env config `shaping_gamma`). Any mismatch makes a
  potential farmable: standing still pays (gamma_ppo - gamma_shape)-weighted phi every step.
- Terminal phi': phi' = 0 at the end pays -phi for ending (free exit if phi < 0); phi' = real value
  keeps endings neutral. Say which one each term uses.
- Then the term changes no optimal policy (Ng et al. 1999); only its size relative to the goal
  affects learning speed.

## 8. Discount visibility

A reward at step T is worth gamma^T from the start; the horizon is about 1 / (1 - gamma) steps.

    gamma^T for every end-of-episode term at the longest episode length

If an end-of-episode penalty is invisible (gamma^T near 0), the ending it charges is effectively
free (step 3 fails in practice). Compare the horizon with the typical length of the behaviour we
want (an attack: 4-15 s here).

## 9. Signal share (after a run, from the measured per-term returns)

    goal share = p * R_goal / (expected return)

If shaping terms carry most of the return, they decide what is learned: check that what they pay
for leads to goals. Any term whose return grows while goals stay flat is a candidate exploit.

## 10. Report

One table per audit: each check, the numbers, pass / fail, and the margin. Fix any fail before
launching; note any known weak point (pass with a caveat) in the run's log entry.

## Exploits found so far

| Run | Shape | Exploit | Check that catches it |
|---|---|---|---|
| 3v2 early runs | checkpoint bands | collect the first bands, stop | 6 |
| 3v2 early runs | progression | kick the ball out for progress | 3 |
| 214518 | attack_fail -0.1, time-out free | stall to the time limit | 3 |
| run 4 | hold, out of play free | kick the ball out within 4 s | 3 |
| runs 2-5 | pass_fail / ending on interception | never pass | 5 |
| B_4v4 full run (2026-12-08) | pass_done paid at once, no_shot -0.3 | pass twice, lose the ball (+0.4) | 4 |
