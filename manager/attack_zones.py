"""Where each style wins the ball and which regains its shots follow (2026-12-08, diagnosis, counts nothing).
    PYTHONPATH=upstream:. python -m manager.attack_zones   (output: runs/attack_chain/zones.md by hand)"""
import glob,re,numpy as np
from pathlib import Path
from manager.probe_report import frame
from manager.attack_chain import SRC,HABITS
def zones(d):
    ot,gm=d["owned_team"],d["game_mode"]; ball=frame(d["ball"][:,:2],0)
    shots=sorted(int(s[0]) for s in d["shots"] if int(s[1])==0)
    T,last=len(ot),-1; reg=[]
    for t in range(T):
        if gm[t]!=0: last=-1; continue
        if ot[t]==0 and last==1: reg.append((t,ball[t,0]))
        if ot[t] in (0,1): last=ot[t]
    z=lambda x:0 if x<35 else 1 if x<70 else 2
    r={f"reg{i}":0 for i in range(3)}|{f"shot{i}":0 for i in range(3)}|{"shot_other":0,"shots":len(shots),"poss":float((ot==0).sum()/max(1,(ot>=0).sum()))}
    for t,x in reg: r[f"reg{z(x)}"]+=1
    for s in shots:
        prev=[(t,x) for t,x in reg if s-150<=t<=s]
        if prev: r[f"shot{z(prev[-1][1])}"]+=1
        else: r["shot_other"]+=1
    return r
def main():
    rows={}
    for gap,f0 in SRC.items():
        for f in glob.glob(f"{f0}/m_*.npz"):
            m=re.match(r"m_(\w+?)-(\w+)_(\d+)\.npz",Path(f).name)
            if m.group(2) in HABITS and m.group(1) in("gegen","lowblock","default"): rows[(gap,m.group(1),m.group(2),int(m.group(3)))]=zones(dict(np.load(f)))
    K=[("reg0","regains in our third"),("reg1","regains in the middle third"),("reg2","regains in their third"),("shot0","shots within 15 s of an own-third regain"),("shot1","shots within 15 s of a middle-third regain"),("shot2","shots within 15 s of a final-third regain"),("shot_other","shots from longer possessions / set pieces"),("shots","shots, all"),("poss","possession share")]
    for gap in SRC:
        ks=[k for k in rows if k[0]==gap and k[1]=="lowblock" and (gap,"gegen",k[2],k[3]) in rows]
        print(f"\n## {gap}, n={len(ks)} pairs, per match: gegen | low block | low block − gegen")
        for key,lab in K:
            a=np.array([rows[(gap,"gegen",k[2],k[3])][key] for k in ks]); b=np.array([rows[k][key] for k in ks]); d=b-a
            print(f"{lab:45s} {a.mean():6.2f} | {b.mean():6.2f} | {d.mean():+.2f} ± {d.std(ddof=1)/np.sqrt(len(d)):.2f}")


if __name__ == "__main__":
    main()
