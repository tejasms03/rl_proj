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

## Addendum 1 (2026-12-10, after a partial first run: 4 seeds per arm, runs/bait/shape_v1_partial.jsonl)
Seen: bait's back line 36.7 m vs lowblock_cp 38.7 (mark 1 failed: the 35 m cap pulled the block below the low
block, which averages ~39 m because the bot keeps the ball in its own half); team 29.0 m long vs 25 (the length
cap does not limit the winger offsets added on top); regains in midfield 25.8 vs 30.2 (follows from the deep line).
Changes (Tejas approved "fix it"): line cap 35 -> 45 m; striker (9) 5 m deeper without the ball.
Same marks, rerun from scratch on the same 10 seeds, all three arms.

## Result of the rerun (2026-12-10, 10 seeds, paired; runs/bait/shape.jsonl, not committed)
| mark | bait minus | measured | verdict |
|---|---|---|---|
| 1 mid block | lowblock_cp / gegen2_last | back line -4.7 ± 1.6 m / -14.5 ± 1.6 m | MISSED (deeper than the low block; the 45 m cap changed nothing: 35.8 m vs 36.7 before) |
| 2 compact | - | 27.0 m long (cap 30) | met |
| 3 wingers high | gegen2_last | +2.7 ± 0.4 m (mark +5) | fired, short |
| 4 mids wide | gegen2_last | +1.5 ± 0.3 m (mark +2) | fired, short |
| 5 rest defence | gegen2_last | +0.33 ± 0.17 (mark +0.5) | short (8 of 10 already behind the ball) |
| 6 midfield regains | lowblock_cp | -1.3 ± 4.1 regains; 2.8 ± 2.9 m farther from their goal | missed (no difference) |
Not a mark, screen only: Barca goals vs the bot, bait minus gegen2_last +1.40 ± 0.59 (3.2 vs 1.8); bot goals -0.09 ± 0.17.
Likely cause of mark 1 (hypothesis, not checked): the measure is the deepest outfield player, and bait drops a
centre-back 10 m as last man by design; the cap is not what sets the line. Check next: back-four mean height without the last man.
