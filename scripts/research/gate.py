# Research script (2026-09-30 study): confidence-gating analysis of ens_pred.py output (descriptive + walk-forward thresholds)
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
import numpy as np, pandas as pd, math, sys, warnings
from _common import WORK
warnings.filterwarnings("ignore")
H=21
ASSETS=["BTC","ETH","GOLD","GOOGL","JPY_USD","MSTR","NVDA","SP500","BRK_B"]
GRID=[0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
def wilson(w,n,z=1.96):
    if n<=0: return (0,0)
    p=w/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (c-h)*100,(c+h)*100
def load(a, pred_dir=str(WORK / "preds"), members=None):
    z=np.load(f"{pred_dir}/{a}.npz")
    V=z["V"].astype(float)
    if members is not None: V=V[members]
    s=V.mean(0); fwd=z["fwd"]; dates=pd.to_datetime(z["dates"])
    act=np.sign(fwd); k=(act!=0)&~np.isnan(fwd)
    return pd.DataFrame(dict(date=dates[k],s=s[k],act=act[k]))
def describe(a, df):
    out=[]
    for th in [0.0]+GRID:
        m=df[df.s.abs()>th+1e-9] if th>0 else df[df.s!=0]
        n=len(m); w=int((np.sign(m.s)==m.act).sum())
        en=max(1,n/H); lo,hi=wilson(round(w/max(n,1)*en),round(en)) if n else (0,0)
        out.append((th,n,round(w/max(n,1)*100,1),round(en),round(lo,1)))
    return out
def walk_forward(df, starts=(0.30,0.44,0.58,0.72,0.86), min_eff=8, min_lb=52, grid=GRID, use_dir=False):
    n=len(df); b=[int(n*x) for x in starts]+[n]
    applied=[]; chosen=[]
    for f in range(len(starts)):
        cal=df.iloc[:max(0,b[f]-H)]
        best=None
        for th in grid:
            m=cal[cal.s.abs()>th]
            if len(m)/H<min_eff: continue
            w=(np.sign(m.s)==m.act).sum(); en=len(m)/H
            lb=wilson(w/len(m)*en,en)[0]
            if best is None or lb>best[0]: best=(lb,th)
        te=df.iloc[b[f]:b[f+1]]
        if best is None or best[0]<min_lb:
            chosen.append((te.date.iloc[0].date(),None)); continue
        chosen.append((te.date.iloc[0].date(),best[1]))
        applied.append(te[te.s.abs()>best[1]])
    if not applied: return None,chosen
    return pd.concat(applied),chosen
def summarize(a, df, ap, base_up):
    if ap is None or len(ap)==0: return dict(asset=a, signals=0)
    n=len(ap); w=int((np.sign(ap.s)==ap.act).sum()); en=max(1,n/H)
    lo,hi=wilson(w/n*en,en)
    ls=(ap.s>0).mean()
    yrs=(ap.date.max()-ap.date.min()).days/365.25 if n>1 else 1
    span=(df.date.iloc[-1]-df.date.iloc[int(len(df)*0.30)]).days/365.25
    return dict(asset=a,signals=n,acc=round(w/n*100,1),eff_trades=round(en),ci_lo=round(lo,1),ci_hi=round(hi,1),
                trades_per_month=round(en/(span*12),2),long_share=round(ls*100),
                same_mix_base=round((ls*base_up+(1-ls)*(1-base_up))*100,1))
if __name__=="__main__":
    print("== descriptive: accuracy by |ensemble score| threshold (ALL predictions, not tuned) ==")
    for a in ASSETS:
        df=load(a)
        print(a, "up-rate %.1f%%"%((df.act>0).mean()*100), [(t,acc,en) for t,n,acc,en,lo in describe(a,df)])
    print("\n== walk-forward gated (threshold chosen on earlier data only) ==")
    rows=[]
    for a in ASSETS:
        df=load(a); ap,ch=walk_forward(df)
        r=summarize(a,df,ap,(df.act>0).mean()); rows.append(r); print(r, [c[1] for c in ch])
    print(pd.DataFrame(rows).to_string())
