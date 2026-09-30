# Research script (2026-09-30 study): raw price-shape analog lookback sweep (14-256d), honest walk-forward vs always-long
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
"""Honest lookback sweep: rank-correlation analog search, 21d outcome, causal walk-forward, no tuning."""
import sys, json, numpy as np, pandas as pd
from _common import ROOT, WORK
from scipy.stats import rankdata

H = 21
SEP = 14
K = 8
DATA = str(ROOT / "data_cache" / "{}_1d.csv")
ASSETS = ["BTC", "ETH", "GOLD", "GOOGL", "JPY_USD", "MSTR", "NVDA", "SP500", "BRK_B"]
TEST_START = "2018-10-01"
MAXBARS = 5000


def load(a):
    df = pd.read_csv(DATA.format(a), index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.tail(MAXBARS)
    return df["Close"].astype(float)


def analog_preds(p, L, test_idx):
    """For each t in test_idx: top-K rank-corr analogs among i<=t-H (outcome known). Returns dict arrays."""
    N = len(p)
    lp = np.log(p)
    # windows ending at i (i>=L-1)
    idx = np.arange(L - 1, N)
    W = np.lib.stride_tricks.sliding_window_view(lp, L)  # row j -> window ending at j+L-1
    R = rankdata(W, axis=1).astype(np.float32)
    R -= R.mean(1, keepdims=True)
    R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    fwd = np.full(N, np.nan)
    fwd[: N - H] = p[H:] / p[:-H] - 1.0
    out = {"t": [], "vote": [], "agree": [], "sim": [], "med": []}
    for t in test_idx:
        if t < L - 1 + 60:
            continue
        q = R[t - L + 1]
        max_end = t - H
        if max_end < L - 1:
            continue
        S = R[: max_end - L + 2] @ q  # candidates ending at L-1..max_end
        order = np.argsort(-S)
        chosen = []
        for o in order[:400]:
            if all(abs(o - c) >= SEP for c in chosen):
                chosen.append(o)
                if len(chosen) == K:
                    break
        ends = np.array(chosen) + L - 1
        r = fwd[ends]
        out["t"].append(t)
        out["med"].append(np.median(r))
        out["vote"].append(1 if np.median(r) > 0 else -1)
        out["agree"].append(max((r > 0).mean(), (r < 0).mean()))
        out["sim"].append(S[chosen].mean())
    return {k: np.array(v) for k, v in out.items()}


def score(actual, pred, offsets=H):
    """non-overlapping accuracy averaged over phase offsets"""
    accs = []
    for off in range(offsets):
        a = actual[off::offsets]; d = pred[off::offsets]
        m = d != 0
        if m.sum():
            accs.append((a[m] == d[m]).mean() * 100)
    return float(np.mean(accs)) if accs else float("nan")


def run(a, lbs):
    p = load(a)
    dates = p.index
    pv = p.values
    N = len(pv)
    test_idx = np.array([i for i in range(N - H) if dates[i] >= pd.Timestamp(TEST_START)])
    fwd = pv[H:] / pv[:-H] - 1.0
    rows = []
    for L in lbs:
        o = analog_preds(pv, L, test_idx)
        t = o["t"]
        actual = np.sign(fwd[t]).astype(int)
        keep = actual != 0
        t, actual, vote, agree = t[keep], actual[keep], o["vote"][keep], o["agree"][keep]
        base = score(actual, np.ones_like(actual))
        acc = score(actual, vote)
        # agreement tier chosen a priori (>=75% of analogs agree), not tuned
        tier = np.where(agree >= 0.75, vote, 0)
        acc_t = score(actual, tier)
        cov_t = (tier != 0).mean() * 100
        rows.append(dict(asset=a, L=L, n=len(t), acc=round(acc, 1), always_long=round(base, 1),
                         edge=round(acc - base, 1), acc_agree75=round(acc_t, 1), cov75=round(cov_t, 0),
                         long_share=round((vote == 1).mean() * 100, 0)))
        print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    lbs = [14, 21, 28, 42, 64, 96, 128, 192, 256]
    assets = sys.argv[1:] or ASSETS
    allrows = []
    for a in assets:
        allrows += run(a, lbs)
    pd.DataFrame(allrows).to_csv(
        WORK / "lb_sweep.csv", index=False)
