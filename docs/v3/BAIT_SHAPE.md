# "Bait and Break" (style `bait`): shape check (written 2026-12-10, before any match of it)

Design: manager/style_registry.py docstring (`bait`). Every number in it is a proposal (Tejas's call).
Check: manager/bait_shape.py, against the human bot v2, seeds 19201-19210, arms bait / lowblock_cp / gegen2_last.
A SCREEN of whether the levers fire; it counts nothing about results.

Each lever fires if (mean over the 10 matches):
1. Mid block: bait's back line is >= 5 m higher (farther from our goal) than lowblock_cp's and >= 5 m deeper than gegen2_last's.
2. Compact: bait's team length <= 30 m while they have the ball.
3. Wingers high: wingers ahead of the back line by >= 5 m more than in gegen2_last.
4. Mids slide wide: mids' distance from the centre line >= 2 m more than in gegen2_last.
5. Rest defence: outfield players behind the ball while we have it >= 0.5 more than gegen2_last.
6. Win it in midfield: regains in the middle third >= lowblock_cp's, and regains on average closer to their goal than lowblock_cp's.
A lever that misses gets diagnosed (where it breaks and why) before any result test.
Next, if the shape holds: as the protect flip (minute 60, ahead) vs lowblock_cp on flip_smoke's 80 seeds, marks written first.
