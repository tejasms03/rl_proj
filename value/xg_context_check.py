"""One-off check (2026-12-03): does xG improve with defender / keeper positions? Logistic fits on
matches 0-499, judged on 500-599. Result in docs/DECISIONS.md."""
import glob,numpy as np,math
from pathlib import Path
MX,MY=54.4,83.6
def feats(path):
    d=np.load(path); x=d["x"].astype(np.float32); shot=d["shot"]; score=d["score"].astype(int)
    owner=x[:,6:9].argmax(1)-1; out=[]
    for t,s in np.argwhere(shot):
        back=np.nonzero(owner[:t+1]==s)[0]
        if len(back)==0: continue
        b=back[-1]; sg=1.0 if s==0 else -1.0
        bx,by=sg*x[b,0]*MX, sg*x[b,1]*MY
        P=x[b,9:9+88].reshape(22,4)
        defn=P[11:] if s==0 else P[:11]
        dx,dy=sg*defn[:,0]*MX, sg*defn[:,1]*MY
        gx=55.0; dist=math.hypot(gx-bx,by)
        ang=abs(math.atan2(by+3.66,gx-bx)-math.atan2(by-3.66,gx-bx)) if gx>bx else 0
        cone=0; near=99
        for px,py in zip(dx[1:],dy[1:]):
            near=min(near,math.hypot(px-bx,py-by))
            if bx<px<gx:
                f=(px-bx)/(gx-bx); lo=by+f*(-3.66-by); hi=by+f*(3.66-by)
                if lo-1<=py<=hi+1: cone+=1
        kd=math.hypot(gx-dx[0],dy[0])
        kshot=math.hypot(dx[0]-bx,dy[0]-by)
        prev=score[t-1,s] if t>0 else 0; goal=0
        for u in range(t,min(len(score),t+60)):
            if score[u,s]>prev: goal=1;break
            if u>t and owner[u]!=-1: break
        out.append([dist,math.degrees(ang),cone,min(near,15),kd,kshot,goal])
    return out
per={int(Path(f).stem[1:]):feats(f) for f in sorted(glob.glob("runs/value_data/m*.npz"))}
tr=np.array([s for k,v in per.items() if k<500 for s in v]); te=np.array([s for k,v in per.items() if k>=500 for s in v])
names=["dist","angle","defenders_in_cone","nearest_defender","keeper_from_goal","keeper_to_shooter"]
def fit(X,y,l2=1.0):
    X=np.c_[np.ones(len(X)),X]; w=np.zeros(X.shape[1])
    for _ in range(50):
        p=1/(1+np.exp(-X@w)); g=X.T@(p-y)+l2*np.r_[0,w[1:]]
        H=(X*(p*(1-p))[:,None]).T@X+l2*np.diag(np.r_[0,np.ones(len(w)-1)])
        w-=np.linalg.solve(H,g)
    return w
pred=lambda w,X:1/(1+np.exp(-np.c_[np.ones(len(X)),X]@w))
mu,sd=tr[:,:6].mean(0),tr[:,:6].std(0)
def ll(p,y): p=np.clip(p,1e-4,1-1e-4); return -(y*np.log(p)+(1-y)*np.log(1-p))
base=np.full(len(te),tr[:,6].mean())
for cols,lab in [([0,1],"position only"),([0,1,2,3],"+defenders"),([0,1,2,3,4,5],"+defenders+keeper")]:
    w=fit((tr[:,cols]-mu[cols])/sd[cols],tr[:,6]); p=pred(w,(te[:,cols]-mu[cols])/sd[cols])
    g=ll(base,te[:,6])-ll(p,te[:,6])
    print(f"{lab:20s} test log-loss {ll(p,te[:,6]).mean():.4f} gain over flat {g.mean():+.4f} ± {g.std(ddof=1)/np.sqrt(len(g)):.4f}  p 10%={np.percentile(p,10):.2f} 90%={np.percentile(p,90):.2f}")
    print("   coefs (per SD)", dict(zip([names[c] for c in cols],np.round(w[1:],2))))
print("flat test log-loss %.4f"%ll(base,te[:,6]).mean())
print("defenders in cone (train):", np.bincount(tr[:,2].astype(int)), "goal rate by count:", [round(tr[tr[:,2]==c,6].mean(),2) for c in range(int(tr[:,2].max())+1)])
