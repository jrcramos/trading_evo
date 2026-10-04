# Research script: Idea 3 - Symbolic Aggregate ApproXimation (SAX) Shape Bins
# Converts 28-day windows into 4-letter symbolic words (w=4 segments, a=3/4 bins).
# Matches queries only against historical bars that produced the identical symbolic shape.
# Tests both unconditional prediction and conviction-gated prediction (abstaining when uncertain).

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, load_closes

H = 21           # 21-bar forecast horizon
L = 28           # 28-bar lookback window
W_SEGS = 4       # 4 segments (7 bars each: 4 weeks)
SEG_LEN = L // W_SEGS
TEST_START = pd.Timestamp("2016-01-01")

# Standard normal breakpoints for alphabet size 3 (equal-probability terciles: ~33% each)
# P(Z < -0.4307) = 1/3, P(Z > 0.4307) = 1/3
BREAKPOINTS_3 = [-0.4307, 0.4307]


def window_to_sax_word(window_28: np.ndarray, breakpoints=BREAKPOINTS_3) -> str:
    """Z-scores the window, averages across 4 segments, maps to letter string."""
    m = np.mean(window_28)
    s = np.std(window_28) + 1e-9
    z = (window_28 - m) / s
    
    letters = []
    for seg_idx in range(W_SEGS):
        seg = z[seg_idx * SEG_LEN : (seg_idx + 1) * SEG_LEN]
        seg_mean = np.mean(seg)
        # Alphabet 3: 0='A', 1='B', 2='C'
        if seg_mean < breakpoints[0]:
            letters.append("A")
        elif seg_mean < breakpoints[1]:
            letters.append("B")
        else:
            letters.append("C")
    return "".join(letters)


def run_sax_for_asset(aid: str):
    s = load_closes(aid)
    dates = s.index
    p = s.values.astype(float)
    N = len(p)

    # Pre-generate SAX words for all valid windows
    lp = np.log(p)
    W = np.lib.stride_tricks.sliding_window_view(lp, L)  # (N - L + 1, L)
    
    words = [window_to_sax_word(W[i]) for i in range(len(W))]
    
    # Forward 21-bar returns
    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= L + 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    preds_sax_all = []
    preds_sax_gated = []
    gated_active = []
    actual_dir = []
    actual_ret = []
    trade_dates = []

    for t in test_indices:
        q_idx = t - L + 1
        q_word = words[q_idx]
        max_cand_end = t - H  # causal embargo: 21-bar outcome must be known before bar t

        # Candidate pool: all past windows ending at <= max_cand_end
        max_cand_idx = max_cand_end - L + 1
        if max_cand_idx < 10:
            continue

        cand_words = words[: max_cand_idx + 1]
        cand_ends = np.arange(L - 1, max_cand_end + 1)
        cand_returns = fwd[cand_ends]

        # Find historical matches with identical SAX word
        match_mask = np.array([cw == q_word for cw in cand_words])
        match_returns = cand_returns[match_mask]

        # 1. Unconditional SAX call
        if len(match_returns) >= 3:
            up_share = (match_returns > 0).mean()
            med_ret = np.median(match_returns)
            pred_uncond = 1 if med_ret >= 0 else -1
        else:
            # Fallback to general history
            med_ret = np.median(cand_returns)
            up_share = (cand_returns > 0).mean()
            pred_uncond = 1 if med_ret >= 0 else -1

        preds_sax_all.append(pred_uncond)

        # 2. Gated SAX call: only take trade if >= 8 samples and up_share >= 0.60 (or <= 0.40)
        # Otherwise abstain (0)
        if len(match_returns) >= 8 and (up_share >= 0.60 or up_share <= 0.40):
            pred_gated = 1 if up_share >= 0.50 else -1
            is_active = True
        else:
            pred_gated = 0
            is_active = False

        preds_sax_gated.append(pred_gated)
        gated_active.append(is_active)

        realized_ret = fwd[t]
        actual_ret.append(realized_ret)
        actual_dir.append(1 if realized_ret >= 0 else -1)
        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "sax_all": preds_sax_all,
        "sax_gated": preds_sax_gated,
        "gated_active": gated_active,
        "actual": actual_dir,
        "actual_ret": actual_ret,
        "always_long": 1,
    })

    # Thin across all 21 offsets
    def get_thin_acc(col, active_only=False):
        accs = []
        for off in range(H):
            sub = df_res.iloc[off::H]
            if active_only:
                sub = sub[sub["gated_active"]]
            if len(sub) > 0:
                accs.append((sub[col] == sub["actual"]).mean() * 100.0)
        return float(np.mean(accs)) if accs else 0.0

    acc_all = get_thin_acc("sax_all")
    acc_gated = get_thin_acc("sax_gated", active_only=True)
    acc_long = get_thin_acc("always_long")
    share_active = df_res["gated_active"].mean() * 100.0

    n_indep = len(df_res) / H

    return {
        "asset": aid,
        "n_indep": round(n_indep, 1),
        "acc_sax_all": round(acc_all, 2),
        "acc_sax_gated": round(acc_gated, 2),
        "share_active": round(share_active, 1),
        "acc_long": round(acc_long, 2),
        "diff_vs_long": round(acc_all - acc_long, 2),
        "diff_gated_vs_long": round(acc_gated - acc_long, 2),
    }


def main():
    print("=" * 80)
    print("IDEA 3: SYMBOLIC AGGREGATE APPROXIMATION (SAX) SHAPE BINS BENCHMARK")
    print("Testing 4-letter symbolic words (w=4 segments, a=3 bins), 2016-present walk-forward")
    print("Non-overlapping 21-bar trade evaluation (averaged over all 21 offsets)")
    print("=" * 80)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_sax_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | SAX All: {res['acc_sax_all']:5.1f}% | "
              f"SAX Gated: {res['acc_sax_gated']:5.1f}% (active {res['share_active']:4.1f}%) | "
              f"Always-Long: {res['acc_long']:5.1f}% ({res['diff_vs_long']:+5.1f}) | Trades: {res['n_indep']}")

    df_summary = pd.DataFrame(results)
    print("-" * 80)
    mean_sax_all = df_summary["acc_sax_all"].mean()
    mean_sax_gated = df_summary[df_summary["acc_sax_gated"] > 0]["acc_sax_gated"].mean()
    mean_long = df_summary["acc_long"].mean()

    print(f"AVERAGE  | SAX All: {mean_sax_all:5.1f}% | SAX Gated: {mean_sax_gated:5.1f}% | "
          f"Always-Long: {mean_long:5.1f}% ({mean_sax_all - mean_long:+5.1f})")
    print("=" * 80)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
