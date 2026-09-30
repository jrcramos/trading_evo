# Research script (2026-09-30 study): pooled gradient boosting: asset-id only vs price indicators vs market context; needs export_features.m and core/market_context.py
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
import numpy as np, pandas as pd, warnings, math, sys
warnings.filterwarnings("ignore")
import feat_sweep as F
from _common import ROOT, WORK
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
H=21
def build_dataset():
    data={}; common=None
    for a in F.ASSETS:
        X,names,px,dts,fwd=F.load(a); data[a]=(X,names,dts,fwd)
        common=set(names) if common is None else common&set(names)
    common=[n for n in data["BTC"][1] if n in common and n!="GARCH_Proxy_Vol"]
    ext=pd.read_csv(ROOT / "data_cache" / "market_context_1d.csv", index_col=0, parse_dates=True)
    ext=ext[[c for c in ext.columns if not c.startswith("hy_oas")]]
    rows=[]
    for a,(X,names,dts,fwd) in data.items():
        ix=[names.index(n) for n in common]
        d=pd.DataFrame(X[:,ix],columns=["b_"+c for c in common]); d["date"]=pd.to_datetime(dts); d["fwd"]=fwd; d["asset"]=a
        rows.append(d)
    D=pd.concat(rows,ignore_index=True).sort_values("date")
    D=pd.merge_asof(D,ext.rename_axis("date").reset_index().sort_values("date"),on="date",direction="backward")
    D=D[~D.fwd.isna()&(D.fwd!=0)].reset_index(drop=True)
    D["y"]=(D.fwd>0).astype(int)
    for a in F.ASSETS: D["is_"+a]=(D.asset==a).astype(int)
    return D.sort_values("date").reset_index(drop=True),["b_"+c for c in common],list(ext.columns)
def walk(D,cols,name,years=range(2013,2027),**kw):
    out=[]
    for Y in years:
        t0=pd.Timestamp(f"{Y}-01-01"); t1=pd.Timestamp(f"{Y+1}-01-01")
        tr=D[D.date<=t0-pd.Timedelta(days=32)]; te=D[(D.date>=t0)&(D.date<t1)]
        if len(te)==0 or len(tr)<5000: continue
        m=HistGradientBoostingClassifier(max_depth=kw.get("depth",3),learning_rate=0.03,max_iter=kw.get("iters",250),
             min_samples_leaf=kw.get("leaf",300),l2_regularization=5.0,random_state=0)
        m.fit(tr[cols],tr.y)
        t=te[["date","asset","y","fwd"]].copy(); t["p"]=m.predict_proba(te[cols])[:,1]; out.append(t)
    P=pd.concat(out); P.to_csv(WORK / f"pred_{name}.csv", index=False); return P
def report(P,name):
    auc=roc_auc_score(P.y,P.p)
    per=[roc_auc_score(g.y,g.p) for _,g in P.groupby("asset")]
    yr=[roc_auc_score(g.y,g.p) for _,g in P.groupby(P.date.dt.year) if g.y.nunique()>1]
    s=P[(P.p>=0.65)|(P.p<=0.35)]; s7=P[(P.p>=0.70)|(P.p<=0.30)]
    acc=lambda s:((s.p>=.5).astype(int)==s.y).mean()*100 if len(s) else float('nan')
    print(f"{name:14s} AUC pooled {auc:.3f} | mean within-asset {np.mean(per):.3f} | years>0.5: {sum(x>0.5 for x in yr)}/{len(yr)} | ungated acc {acc(P):.1f} (base {P.y.mean()*100:.1f}) | p>=.65: acc {acc(s):.1f} n~{len(s)/H:.0f} | p>=.70: acc {acc(s7):.1f} n~{len(s7)/H:.0f}",flush=True)
if __name__=="__main__":
    D,base,ext=build_dataset(); ids=["is_"+a for a in F.ASSETS]
    print("rows",len(D),"base",len(base),"ext",len(ext))
    for name,cols in [("asset_id_only",ids),("ext_only+id",ext+ids),("base_only",base),("base+ext+id",base+ext+ids)]:
        P=walk(D,cols,name); report(P,name)
