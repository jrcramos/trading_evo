# Research script (2026-09-30 study): indicator-window analog sweep over (indicator count, window length, stride); needs export_features.m first
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
"""Indicator-window analog search (flattened window, Spearman = rank + dot), 21d outcome.
Causal walk-forward: features chosen on data before TEST_START only; each query uses only analogs whose
outcome was known at query time. Sweeps (n_features, window L, stride)."""
import sys, re, warnings
from _common import ROOT, WORK, FEAT_DIR
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, scipy.io as sio
from scipy.stats import rankdata

H, SEP, K = 21, 14, 8
TEST_START = "2018-10-01"
FEAT = str(FEAT_DIR / "{}_feat.mat")
ASSETS = ["BTC", "ETH", "GOLD", "GOOGL", "JPY_USD", "MSTR", "NVDA", "SP500", "BRK_B"]
NONDIR = re.compile("NATR|Vol_Compression|ulcer|Ulcer|IQR_Vol|Choppiness|Entropy|Realized_Vol|Vol_EMA_Ratio|GARCH|SampEn|Hurst|"
                    "Kurtosis|T2Min|T2Max|Autocorr|FFT_Ratio|Drawdown_Dur|Vol_Surprise|Vol_Ratio|ATR_Ratio|VWMA_Vol|Vol_Asymmetry|"
                    "Skewness|DFA_Alpha|Regime_Persistence")
VOLF = re.compile("CMF|OBV|PVT|MFI|Chaikin|Volume|VWAP")


def load(a):
    m = sio.loadmat(FEAT.format(a))
    X = m["X_raw"].astype(np.float64)
    c = m["close_px"].ravel().astype(float)
    df = pd.read_csv(str(ROOT / "matlab_engine" / "data" / f"{a}_1d.csv"), usecols=[0, 4])
    cl = df.iloc[:, 1].values.astype(float)
    for back in range(0, 40):            # the CSV may have gained bars since the features were exported
        end = len(cl) - back
        if end - len(c) >= 0 and np.allclose(cl[end - len(c):end - 2], c[:-2]):   # last bar is a live price: ignore it
            seg = df.iloc[end - len(c):end]
            break
    else:
        raise AssertionError("csv/mat mismatch: re-run export_features.m")
    dates = pd.to_datetime(seg.iloc[:, 0].str[:10]).values
    names = [str(x[0]) if hasattr(x, "__len__") and not isinstance(x, str) else str(x) for x in m["feature_names"].ravel()]
    off = len(c) - X.shape[0]
    px = c[off:]
    dts = dates[off:]
    fwd = np.full(len(px), np.nan)
    fwd[:-H] = px[H:] / px[:-H] - 1.0
    return X, names, px, dts, fwd


def select_features(X, names, fwd, train_end, nf, a):
    """top-nf directional features by |Spearman IC vs sign(fwd)| on train rows, greedy de-correlation."""
    rows = np.arange(0, train_end - H)  # embargo: outcomes fully inside train
    y = np.sign(fwd[rows])
    ok_names = [i for i, n in enumerate(names)
                if not NONDIR.search(n) and np.std(X[:train_end, i]) > 1e-9 and not (a in ("JPY_USD", "SP500") and VOLF.search(n))]
    ics = []
    ry = rankdata(y)
    for i in ok_names:
        col = X[rows, i]
        if np.std(col) < 1e-12:
            ics.append(0.0); continue
        ics.append(abs(np.corrcoef(rankdata(col), ry)[0, 1]))
    order = [ok_names[j] for j in np.argsort(ics)[::-1]]
    chosen = []
    for i in order:
        if all(not (abs(np.corrcoef(X[rows, i], X[rows, j])[0, 1]) >= 0.85) for j in chosen):
            chosen.append(i)
            if len(chosen) == nf:
                break
    return chosen


def build_windows(X, feats, L, stride):
    """row j = flattened window ending at bar j: offsets 0,stride,...; feature-major like the engine."""
    N = len(X)
    offs = np.arange(0, L, stride)  # days back
    m = len(offs)
    W = np.full((N, len(feats) * m), np.nan, dtype=np.float32)
    for fi, f in enumerate(feats):
        for k, o in enumerate(offs):
            W[o:, fi * m + k] = X[: N - o, f]
    R = np.full_like(W, np.nan)
    valid = ~np.isnan(W).any(1)
    Rv = rankdata(W[valid], axis=1).astype(np.float32)
    Rv -= Rv.mean(1, keepdims=True)
    Rv /= np.linalg.norm(Rv, axis=1, keepdims=True) + 1e-9
    R[valid] = Rv
    return R, valid, len(feats) * m


def predict(R, valid, fwd, test_rows, L):
    N = len(R)
    votes, agree = [], []
    keep = []
    for t in test_rows:
        if not valid[t]:
            continue
        max_end = t - H
        cand = np.where(valid[: max_end + 1])[0]
        if len(cand) < 200:
            continue
        S = R[cand] @ R[t]
        order = np.argsort(-S)[:300]
        chosen = []
        for o in order:
            if all(abs(cand[o] - c) >= SEP for c in chosen):
                chosen.append(cand[o])
                if len(chosen) == K:
                    break
        r = fwd[np.array(chosen)]
        med = np.median(r)
        votes.append(1 if med > 0 else -1)
        agree.append(max((r > 0).mean(), (r < 0).mean()))
        keep.append(t)
    return np.array(keep), np.array(votes), np.array(agree)


def nonoverlap(actual, pred):
    accs = []
    for off in range(H):
        a, d = actual[off::H], pred[off::H]
        m = d != 0
        if m.sum():
            accs.append((a[m] == d[m]).mean() * 100)
    return float(np.mean(accs)) if accs else float("nan")


CONFIGS = [  # (nf, L, stride)
    (16, 28, 1), (16, 64, 2), (16, 128, 4), (16, 128, 1),
    (8, 128, 2), (4, 128, 1), (32, 28, 1), (32, 128, 4), (64, 28, 1), (8, 28, 1),
    (32, 64, 2),
]


def run(a, configs=CONFIGS):
    X, names, px, dts, fwd = load(a)
    test_start = max(np.searchsorted(dts, np.datetime64(TEST_START)), len(px) // 2)
    test_rows = np.arange(test_start, len(px) - H)
    out = []
    for nf, L, s in configs:
        feats = select_features(X, names, fwd, test_start, nf, a)
        R, valid, dim = build_windows(X, feats, L, s)
        t, v, ag = predict(R, valid, fwd, test_rows, L)
        actual = np.sign(fwd[t]).astype(int)
        k = actual != 0
        t, actual, v, ag = t[k], actual[k], v[k], ag[k]
        base = nonoverlap(actual, np.ones_like(actual))
        acc = nonoverlap(actual, v)
        tier = np.where(ag >= 0.75, v, 0)
        res = dict(asset=a, nf=nf, L=L, stride=s, dim=dim, n=len(t), acc=round(acc, 1), always_long=round(base, 1),
                   edge=round(acc - base, 1), acc_ag75=round(nonoverlap(actual, tier), 1), cov75=round((tier != 0).mean() * 100),
                   long_share=round((v == 1).mean() * 100))
        print(res, flush=True)
        out.append(res)
    return out


if __name__ == "__main__":
    assets = sys.argv[1:] or ASSETS
    rows = []
    for a in assets:
        rows += run(a)
    pd.DataFrame(rows).to_csv(WORK / "feat_sweep.csv", index=False)
