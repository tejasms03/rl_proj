# Style search: a style that beats gegen2 somewhere (written 2026-12-09, before the runs)

Score state is the one thing a manager always knows. Two styles, each played only in its game state
(hand rules; everything else gegen2), paired with always_gegen2 on the same seed and combo:
- rule_keep: gegen2_keep (every outfield player on-ball "short_passer") whenever we are ahead.
- rule_chase: gegen2_chase (on-ball "through_ball" on 1-10, full-backs 10 m higher in attack) when we are
  behind from minute 60. Bite (2 smoke matches): our through passes 2-3 -> 10-11 per match.
Seeds 15021-15040 x 18 habit x gap combos, 3 arms (1080 matches). SCREEN.

Read-out (named before the run): points per match, rule minus always_gegen2, in the matches where the rule
fired (until it fires both arms play the same match), plus over all matches. A style counts as an edge for v3
if its fired-match points are 🟢 beyond 2 SE; then confirm on fresh seeds before the manager gets it.
