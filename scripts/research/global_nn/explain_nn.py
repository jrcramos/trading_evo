# Research script (2026-10-01): is the pretrained network just trend-following? Compare it with a 5-feature logistic model.
# Run from the repo root after train_eval.py:  python scripts/research/global_nn/explain_nn.py preds_A_gru_s0.npz [more preds ...]
"""
Baseline ("simple"): logistic regression on [vol-scaled momentum over 21/63/126/252 bars, ln annualised vol], fitted on the SAME
training windows as the network (label ended before 2009-10-15) and applied unchanged to the same 2013+ test windows.
Also: the AUC of each single feature, and the rank correlation between the network and the baseline.
If the network is no better than the baseline, the deep model adds nothing beyond a textbook trend rule.
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "research" / "global_nn"))

import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
from scipy.stats import rankdata                     # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score            # noqa: E402

from train_eval import APP, H, T, Universe, WORK, block_auc   # noqa: E402

KS = (21, 63, 126, 252)


def features(U, cs, idx):
    cols = []
    sd = np.zeros(len(idx))
    for j, g in enumerate(idx):
        pass
    # volatility over the last 63 returns (vectorised through cumulative sums of squares)
    cs2 = U.cs2
    n = 63
    var = (cs2[idx] - cs2[idx - n]) / n - ((cs[idx] - cs[idx - n]) / n) ** 2
    sd = np.sqrt(np.maximum(var, 1e-10))
    for k in KS:
        mom = cs[idx] - cs[idx - k]
        cols.append(mom / (sd * np.sqrt(k)))              # momentum as a t-stat
    cols.append(np.log(sd * np.sqrt(252)))
    return np.column_stack(cols)


def main(files):
    U = Universe()
    U.cs = np.cumsum(U.rets.astype(np.float64))
    U.cs2 = np.cumsum(U.rets.astype(np.float64) ** 2)
    tr_m, va_m, te_m = U.splits()
    parts = [np.load(WORK / f) for f in files]
    idx = parts[0]["idx"]
    p_nn = np.mean([rankdata(q["p"]) / len(idx) for q in parts], axis=0) if len(parts) > 1 else parts[0]["p"]
    y = U.up[idx]
    D = U.dates[idx]
    sid = U.sid[idx]

    rng = np.random.default_rng(0)
    tr = np.nonzero(tr_m)[0]
    tr = rng.choice(tr, size=min(len(tr), 1_500_000), replace=False)
    tr = tr[U.pos[tr] >= 252]
    Xtr, ytr = features(U, U.cs, tr), U.up[tr]
    mu, sdv = Xtr.mean(0), Xtr.std(0) + 1e-9
    clf = LogisticRegression(C=1.0, max_iter=500).fit((Xtr - mu) / sdv, ytr)
    ok = U.pos[idx] >= 252
    p_lin = np.full(len(idx), np.nan)
    p_lin[ok] = clf.predict_proba((features(U, U.cs, idx[ok]) - mu) / sdv)[:, 1]
    print("logistic baseline coefficients (momentum t-stats 21/63/126/252, ln vol):", np.round(clf.coef_[0], 3))

    app_ids = {a: int(np.where(U.names == n)[0][0]) for a, n in APP.items() if n in set(U.names)}
    groups = {
        "9 app assets": np.isin(sid, list(app_ids.values())),
        "survivor-free French": np.char.startswith(U.names[sid].astype(str), "FF"),
        "S&P 500/400 members": np.isin(U.kinds[sid], ["stock", "stock400"]),
        "crypto": U.kinds[sid] == "crypto",
        "commodity": U.kinds[sid] == "commodity",
        "etf": U.kinds[sid] == "etf",
    }
    print(f"\n{'group':24} {'network':>8} {'5-feature logistic':>19} {'12-mo momentum':>15} {'21d reversal':>13} {'low-vol':>8}   rank corr(network, logistic)")
    for name, m in groups.items():
        m = m & ok
        if m.sum() < 1000 or y[m].min() == y[m].max():
            continue
        f = features(U, U.cs, idx[m])
        a_nn = roc_auc_score(y[m], p_nn[m])
        a_lin = roc_auc_score(y[m], p_lin[m])
        a_mom = roc_auc_score(y[m], f[:, 3])
        a_rev = roc_auc_score(y[m], -f[:, 0])
        a_vol = roc_auc_score(y[m], -f[:, 4])
        rc = pd.Series(p_nn[m]).corr(pd.Series(p_lin[m]), method="spearman")
        print(f"{name:24} {a_nn:8.4f} {a_lin:19.4f} {a_mom:15.4f} {a_rev:13.4f} {a_vol:8.4f}   {rc:+.3f}")
    # within-asset time-series AUC (the 9 app assets)
    print("\nwithin-asset AUC, the 9 app assets (each asset's own time series):")
    print(f"{'asset':8} {'network':>8} {'logistic':>9} {'12-mo momentum':>15}")
    rows = []
    for a, s in app_ids.items():
        m = (sid == s) & ok
        if m.sum() > 500 and y[m].min() != y[m].max():
            f = features(U, U.cs, idx[m])
            r = (roc_auc_score(y[m], p_nn[m]), roc_auc_score(y[m], p_lin[m]), roc_auc_score(y[m], f[:, 3]))
            rows.append(r)
            print(f"{a:8} {r[0]:8.3f} {r[1]:9.3f} {r[2]:15.3f}")
    r = np.mean(rows, axis=0)
    print(f"{'mean':8} {r[0]:8.3f} {r[1]:9.3f} {r[2]:15.3f}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["preds_A_gru_s0.npz"])
