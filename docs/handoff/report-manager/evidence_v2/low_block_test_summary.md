# Low-block test: verdicts (pass marks frozen in PREREGISTERED.md)

## Pass mark 3: low block vs default, their default (40 seeds)
- xG against lower (xg_against): -0.601 ± 0.109 (n=40) -> 🟢
- xG for not lower (xg_for): -0.090 ± 0.126 (n=40) -> 🟢
- back line deeper (line_height_def_m): -8.427 ± 0.682 (n=40) -> 🟢
- front three's lead on the ball at a regain higher (front_lead_m): -8.785 ± 0.570 (n=40) -> 🔴
- reported, not a pass mark: team_length_def_m -6.670 ± 0.279 (n=40)
- reported, not a pass mark: gd +0.825 ± 0.208 (n=40)
- reported, not a pass mark: possession -0.100 ± 0.019 (n=40)
- reported, not a pass mark: regain_x_m -5.832 ± 1.387 (n=40)

**Pass mark 3: FAIL 🔴**

## Pass mark 4: cycle (edge = low block's xG difference minus gegenpress's, 40 seeds)
- edge vs long ball minus edge vs short passer: +0.292 ± 0.182 (n=40) -> 🔴
- reported: edge vs short passer -0.254 ± 0.143 (n=40); better: neither by > 2 SE
- reported: edge vs long ball +0.038 ± 0.153 (n=40); better: neither by > 2 SE
- control (default vs short, seeds 10945-10984 minus 10985-11024 by order): +0.243 ± 0.160 (n=40) -> within 2 SE 🟢

**Pass mark 4: FAIL 🔴: no cycle with these two habits**
