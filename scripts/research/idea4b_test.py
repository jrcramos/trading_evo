# Research script (2026-09-30 study): idea 4b: a model trained directly on the bracket outcome (primary +-0.5 sigma; the TP 1.0/SL 0.5 result is a lead, not adopted)
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import exp_common as E
from idea4_test import bracket_outcomes, block_ratio
from core import regime_model as rm
from core.timesfm_backtest import ASSETS

D = E.dataset()
results = []
for label, ktp, ksl in (("PRIMARY symmetric 0.5 sigma", .5, .5), ("robustness: symmetric 1.0 sigma", 1., 1.), ("robustness: TP 1.0 / SL 0.5", 1., .5)):
    BO = pd.concat([bracket_outcomes(a, ktp, ksl) for a in ASSETS]); BO = BO[BO.sig_ok]
    D2 = D.merge(BO[["date", "asset_id", "win", "R"]], on=["date", "asset_id"], how="inner")
    D2 = D2.assign(y=D2["win"].round().astype(int))
    p_up_base = E.walk(D, E.CTX)                                   # direction model (shipped)
    base = p_up_base.drop(columns="y").merge(D2[["date", "asset_id", "y", "R"]], on=["date", "asset_id"], how="inner")
    cand = E.walk(D2, E.CTX)                                        # trained directly on the bracket-win label
    r = E.compare(base[["date", "asset_id", "y", "fwd", "p"]], cand, label)
    # gating comparison: top 30% of each asset's own past scores, expectancy in R
    for nm, pr in (("p_up gate", base), ("p_win gate", cand.merge(D2[["date", "asset_id", "R"]], on=["date", "asset_id"]))):
        s = rm.add_favorable(pr.rename(columns={"p": "p_up"})[["date", "asset_id", "p_up", "y"]], q=0.70).merge(D2[["date", "asset_id", "R"]], on=["date", "asset_id"])
        d, lo, hi = block_ratio(s, s.favorable, "R")
        print(f"     {nm:10s}: expectancy fav {s.loc[s.favorable,'R'].mean():+.3f} vs all {s.R.mean():+.3f}  gap {d:+.3f} [{lo:+.3f},{hi:+.3f}]  win-rate fav {s.loc[s.favorable,'y'].mean()*100:.1f}% vs {s.y.mean()*100:.1f}%", flush=True)
