"""Style x habit x strength table for the current styles (2026-12-09): PYTHONPATH=upstream:. python manager/v2/style_table.py -> runs/style_table_v2/summary.md"""
import json, numpy as np, collections
R=[json.loads(l) for l in open('runs/manager_v2/habit_data/matches.jsonl')]
D={(r['arm'].replace('always_',''),r['theirs'],r['gap'],r['seed']):r for r in R}
H=("short_passer","long_baller","dribbler","quick_counter","through_ball","crosser"); G=("weaker","equal","stronger"); S=("gegen2","lowblock_cp","default")
SEEDS=sorted({r['seed'] for r in R})
se=lambda v: np.std(v,ddof=1)/np.sqrt(len(v))
def c(v,w):
    v=np.asarray(v,float); m,s=v.mean(),se(v)
    mk='⚪' if abs(m)<0.5*s else ('🟢' if m*w>0 else '🔴') if abs(m)>2*s else ('↗🟢?' if m*w>0 else '↘🔴?')
    return f"{mk} {m:+.2f} ± {s:.2f}"
out=["# Our styles vs every human habit at every strength (SCREEN, seeds 15001-15020, 1080 matches; data runs/manager_v2/habit_data)","",
"Strength = ours v theirs AI difficulty: weaker 0.5 v 0.95, equal 0.95 v 0.95, stronger 0.95 v 0.5. n = 20 matches per cell.","",
"## 1. Each style's own record (points per match, W / D / L, net xG)","",
"| their habit | strength | gegen2 (V2) | low block + counter-press | default (plain AI) |","|---|---|---|---|---|"]
for h in H:
    for g in G:
        cells=[]
        for s in S:
            m=[D[(s,h,g,sd)] for sd in SEEDS if (s,h,g,sd) in D]
            p=[r['points'] for r in m]; gd=[r['goals_for']-r['goals_against'] for r in m]
            cells.append(f"{np.mean(p):.2f} pts, {sum(x>0 for x in gd)}/{sum(x==0 for x in gd)}/{sum(x<0 for x in gd)}, net xG {np.mean([r['xg_for']-r['xg_against'] for r in m]):+.2f}")
        out.append(f"| {h} | {g} | "+" | ".join(cells)+" |")
out+=["","## 2. Other styles minus gegen2, paired by seed (want ↑ on points and net xG, ↓ on xG against)","",
"| their habit | strength | low block+cp: points | low block+cp: net xG | low block+cp: xG against | default: points | default: net xG |","|---|---|---|---|---|---|---|"]
for h in H:
    for g in G:
        row=[]
        for s in ("lowblock_cp","default"):
            pr=[(D[(s,h,g,sd)],D[("gegen2",h,g,sd)]) for sd in SEEDS if (s,h,g,sd) in D and ("gegen2",h,g,sd) in D]
            row+=[c([a['points']-b['points'] for a,b in pr],1), c([(a['xg_for']-a['xg_against'])-(b['xg_for']-b['xg_against']) for a,b in pr],1)]
            if s=="lowblock_cp": row.append(c([a['xg_against']-b['xg_against'] for a,b in pr],-1))
        out.append(f"| {h} | {g} | "+" | ".join(row)+" |")
out+=["","## 3. Pooled over strengths (n = 60 per habit)","","| their habit | low block+cp − gegen2 points | default − gegen2 points | gegen2 points per match |","|---|---|---|---|"]
for h in H:
    pr={s:[(D[(s,h,g,sd)],D[("gegen2",h,g,sd)]) for g in G for sd in SEEDS if (s,h,g,sd) in D] for s in ("lowblock_cp","default")}
    g2=[D[("gegen2",h,g,sd)]['points'] for g in G for sd in SEEDS]
    out.append(f"| {h} | {c([a['points']-b['points'] for a,b in pr['lowblock_cp']],1)} | {c([a['points']-b['points'] for a,b in pr['default']],1)} | {np.mean(g2):.2f} |")
open('runs/style_table_v2/summary.md','w').write("\n".join(out)+"\n"); print("\n".join(out))
