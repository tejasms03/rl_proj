import json,numpy as np
by={}
for l in open("runs/roles_matches/matches.jsonl"):
    r=json.loads(l); by[(r["seed"],r["arm"])]=r
A=("off","roles","roles_mind")
S=sorted({s for s,_ in by if all((s,a) in by for a in A)})
print(f"{len(S)} matches per arm")
# name, getter, good direction (+1 higher is better, -1 lower is better)
f=[("xG for (want ↑)",lambda r:r["xg"][0],1),("xG against (want ↓)",lambda r:r["xg"][1],-1),("shots against (want ↓)",lambda r:r["shots_against"],-1),("goal diff (want ↑)",lambda r:r["gd"],1),("CB2 standing higher than CB3, m (want ↓)",lambda r:r["cb_gap_m"],-1)]
def cell(d,good):
    m,se=d.mean(),d.std(ddof=1)/np.sqrt(len(d))
    z=m*good/se if se>0 else 0
    mark="🟢" if z>2 else "🔴" if z<-2 else ("↗🟢?" if z>0 else "↘🔴?")
    return f"{mark} {m:+.2f} ± {se:.2f}"
print("| compared | "+" | ".join(n for n,_,_ in f)+" |"); print("|---"*(len(f)+1)+"|")
LBL={("roles","off"):"FIX: everyone plays his real position, vs normal",("roles_mind","roles"):"YOUR IDEA on top of the fix: attackers push up + holding mid & full-backs stay back, vs fix alone"}
for a,b in (("roles","off"),("roles_mind","roles")):
    print(f"| {LBL[(a,b)]} | "+" | ".join(cell(np.array([g(by[(s,a)])-g(by[(s,b)]) for s in S],float),gd) for _,g,gd in f)+" |")
for a in ("off","roles","roles_mind"):
    g=np.array([by[(s,a)]["cb_gap_m"] for s in S if by[(s,a)]["cb_gap_m"] is not None])
    print(f"CB2 still too high ({ {'off':'normal','roles':'fix','roles_mind':'fix + your idea'}[a] }): CB2 >3 m above CB3 in {np.mean(g>3):.0%} of matches (median {np.median(g):+.1f} m)")
