# Hunters: how the engine's counter-press windows end (DeferAI, gegenpress)

40 matches from `runs/hunters/train/npz`. Share of windows, pooled (n windows in the header). "Close" = a hunter within 2 m of the ball in the window; "loose" = ball free ≥ 3 steps before our regain.

| How the window ends | dribbler (n=359) | long_baller (n=283) | quick_counter (n=281) | short_passer (n=285) | all (n=1208) |
|---|---|---|---|---|---|
| won: hunter, off the carrier | 0.448 | 0.378 | 0.388 | 0.407 | 0.408 |
| won: hunter, loose ball or pass cut | 0.139 | 0.177 | 0.167 | 0.196 | 0.168 |
| won: other outfield player | 0.201 | 0.216 | 0.221 | 0.186 | 0.205 |
| won: our keeper | 0.011 | 0.011 | 0.018 | 0.004 | 0.011 |
| foul: ours | 0.025 | 0.011 | 0.011 | 0.018 | 0.017 |
| foul: theirs | 0.022 | 0.120 | 0.107 | 0.046 | 0.070 |
| time: bypassed (ball behind all 3 hunters) | 0.036 | 0.042 | 0.032 | 0.053 | 0.041 |
| time: a hunter got close, not won | 0.058 | 0.011 | 0.014 | 0.046 | 0.034 |
| time: no hunter got close | 0.003 | 0.007 | 0.000 | 0.000 | 0.002 |
| stopped: ball ours | 0.033 | 0.014 | 0.025 | 0.028 | 0.026 |
| stopped: ball theirs | 0.022 | 0.014 | 0.018 | 0.018 | 0.018 |
| stopped: goal against | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Windows not won in 10 s vs windows won back (all habits)

| | Not won in 10 s | Won back |
|---|---|---|
| n | 93 | 957 |
| Closest a hunter got to the ball, median m | 0.7 | 0.4 |
| Ball's gain toward our goal, median m | 36.6 | 0.3 |
| Ball reached our third | 0.74 | 0.17 |
| Window length, median s | 10.0 | 1.5 |

Play stopped by: goal kick 39, corner 10, throw-in 4.
