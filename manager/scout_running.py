"""Scout readability re-scored (2026-12-08, exploratory): 3 pressing styles merged into "open", and a
running read (mean of the windows so far). Usage: python manager/scout_running.py <matches.jsonl>
(data on origin/scouting: runs/readability_ai/matches.jsonl, runs/readability_ai_600/matches.jsonl).
Needs scikit-learn (in ~/miniconda3/bin/python, not in the grf env)."""
import json, sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
STY=("default","deep_block","compact","narrow","wide","press_low","press_high")
MERGE={"default":"open","press_low":"open","press_high":"open"}
rows=[json.loads(l) for l in open(sys.argv[1])]
tr,te=set(),set()
for st in STY:
    s=sorted(r["seed"] for r in rows if r["theirs"]==st); n=int(round(.7*len(s))); tr|=set(s[:n]); te|=set(s[n:])
def data(seeds, running, merge):
    X,y,m,k=[],[],[],[]
    for r in rows:
        if r["seed"] not in seeds: continue
        lab=MERGE.get(r["theirs"],r["theirs"]) if merge else r["theirs"]
        acc=[]
        for w in sorted(r["windows"],key=lambda w:w["index"]):
            if not w["valid"]: continue
            acc.append(w["features"])
            X.append(np.mean(acc,0) if running else w["features"]); y.append(lab); m.append(r["seed"]); k.append(len(acc))
    return np.array(X),np.array(y),np.array(m),np.array(k)
for merge in (False,True):
  for running in (False,True):
    Xa,ya,_,_=data(tr,running,merge); Xb,yb,mb,kb=data(te,running,merge)
    sc=StandardScaler().fit(Xa); clf=LogisticRegression(C=100,max_iter=5000).fit(sc.transform(Xa),ya)
    ok=clf.predict(sc.transform(Xb))==yb
    pm=[ok[mb==s].mean() for s in np.unique(mb)]
    by={}
    for kk in (1,2,3,5,8):
        sel=kb==kk
        if sel.any(): by[kk]=f"{ok[sel].mean():.0%}"
    last=[ok[(mb==s)&(kb==kb[mb==s].max())][0] for s in np.unique(mb)]
    print(f"{'5-class' if merge else '7-class'} {'running' if running else 'per-window'}: all {np.mean(pm):.1%} ± {np.std(pm,ddof=1)/np.sqrt(len(pm)):.1%} | by window # {by} | end of match {np.mean(last):.0%}")
