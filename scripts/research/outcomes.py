# Research script (2026-09-30 study): does the market-context filter improve risk-adjusted outcomes (Sharpe, drawdown) vs buy-and-hold? Needs improve_test.py first
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
import sys, warnings
warnings.filterwarnings("ignore")
from _common import ROOT, WORK
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from core import regime_model as rm
from core.timesfm_backtest import ASSETS, load_closes
H = 21
P = pd.read_csv(WORK / "improve_test_preds.csv", parse_dates=["date"])
P = P[P.variant == "V0 shipped"].rename(columns={"p": "p_up"})
S = rm.add_favorable(P[["date", "asset_id", "p_up", "y"]], q=0.70)      # favorable = top 30% of the asset's own past predictions
S30 = rm.add_favorable(P[["date", "asset_id", "p_up", "y"]], q=0.30).rename(columns={"favorable": "not_bottom"})
S = S.merge(S30[["date", "asset_id", "not_bottom"]], on=["date", "asset_id"])
S["not_bottom"] = S["not_bottom"]          # p >= past 30th percentile  => "not in the worst 30%"

def stats(ret):
    ret = ret.dropna()
    if len(ret) < 200: return None
    eq = (1 + ret).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    yrs = len(ret) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = ret.std() * np.sqrt(252)
    return dict(cagr=cagr * 100, vol=vol * 100, sharpe=(ret.mean() * 252) / vol if vol > 0 else np.nan, maxdd=dd * 100)

rows = []
for a in ASSETS:
    s = S[S.asset_id == a].set_index("date").sort_index()
    if s.empty: continue
    c = load_closes(a); c = c[c.index >= s.index.min() - pd.Timedelta(days=5)]
    r = c.pct_change().shift(-1)                      # return earned from close t to close t+1
    idx = r.index.intersection(s.index)
    fav = s["favorable"].astype(float).reindex(r.index).fillna(0)
    nb = s["not_bottom"].astype(float).reindex(r.index).fillna(0)
    active = r.index.isin(s.index)
    pos_fav = fav.rolling(H, min_periods=1).mean()    # staggered 21-day tranches
    pos_nb = nb.rolling(H, min_periods=1).mean()
    win = r[active]
    variants = {"buy&hold": win * 1.0, "favorable only": (r * pos_fav)[active], "skip worst 30%": (r * pos_nb)[active]}
    for name, ser in variants.items():
        st = stats(ser)
        if st: rows.append(dict(asset=a, strat=name, expo=round(float({"buy&hold": 1.0, "favorable only": pos_fav[active].mean(), "skip worst 30%": pos_nb[active].mean()}[name]) * 100), **{k: round(v, 2) for k, v in st.items()}, period=f"{s.index.min().year}-{s.index.max().year}"))
R = pd.DataFrame(rows)
pv = R.pivot(index="asset", columns="strat", values="sharpe")
print("SHARPE"); print(pv.round(2).to_string()); print(pv.mean().round(2).to_string())
print("\nMAX DRAWDOWN %"); print(R.pivot(index="asset", columns="strat", values="maxdd").round(1).to_string()); print(R.pivot(index="asset", columns="strat", values="maxdd").mean().round(1).to_string())
print("\nCAGR %"); print(R.pivot(index="asset", columns="strat", values="cagr").round(1).to_string())
print("\nTime invested %"); print(R.pivot(index="asset", columns="strat", values="expo").to_string())
R.to_csv(WORK / "outcomes.csv", index=False)
