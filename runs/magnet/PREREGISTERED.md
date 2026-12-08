# Magnet check: pre-registration (2026-12-07, before any match)

Question: does turning on ball_magnet (lets our network keeper collect loose balls; Bernard's
diagnostic: v3 owned 0/30 through balls with it off, 30/30 with it on) lower what keeper v3
concedes on the manager's team?

Setup: `manager/magnet_check.py`; compact all match, keeper v3, AI outfield 0.95 vs AI 0.95,
seeds 3001-3064, magnet off vs on, paired by seed. Control already passed: with every player AI,
play is identical with the magnet on or off (seeds 1 and 2, 1500 steps).

Pass mark: goals against with the magnet on is lower than off by more than 2 SE (paired, mean ±
SE over the 64 matches).

Decision: PASS -> manager training runs with ball_magnet on (keeper v3 unchanged). FAIL ->
training runs as is (magnet off). The gate result (magnet off) stands as measured either way.
