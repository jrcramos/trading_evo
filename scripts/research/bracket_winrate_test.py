# Research script (2026-10-01): how high can a "win rate" go with NO skill, just by choosing the take-profit / stop distances?
# Run from the repo root: python scripts/research/bracket_winrate_test.py
"""
Always-long, entered on every bar, exited at the first of +k_tp sigma, -k_sl sigma (sigma = the asset's trailing 63-day
volatility scaled to 21 bars, known at entry) or the 21st bar's close. Net of the app's trading costs (core/trade_costs.py:
0.05% fee + 0.03% slippage per side, 0.03%/day funding for longs). A trade "wins" when its NET result is positive, as in the
journal. Reports win rate AND expectancy: a win rate means nothing without the reward:risk it was bought with.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.timesfm_backtest import ASSETS, load_closes   # noqa: E402

H, VOLW = 21, 63
FEE_SLIP_RT = 2 * (0.05 + 0.03) / 100.0
FUND_DAY = 0.03 / 100.0
BRACKETS = [(0.25, 2.0), (0.5, 1.0), (0.5, 2.0), (1.0, 1.0), (1.0, 0.5), (2.0, 1.0)]
SINCE = "2012-01-01"


def run(aid, k_tp, k_sl):
    c = load_closes(aid)
    c = c[~c.index.duplicated()].dropna()
    p = c.values.astype(float)
    r = np.zeros(len(p))
    r[1:] = np.diff(np.log(p))
    sig = pd.Series(r).rolling(VOLW, min_periods=VOLW).std().values * np.sqrt(H)
    cal_per_bar = 1.0 if aid in ("BTC", "ETH") else 7.0 / 5.0
    rows = []
    for i in range(VOLW, len(p) - H):
        if c.index[i] < pd.Timestamp(SINCE) or not np.isfinite(sig[i]) or sig[i] <= 0:
            continue
        path = p[i + 1: i + H + 1] / p[i] - 1.0
        tp, sl = k_tp * sig[i], -k_sl * sig[i]
        hit_tp = np.nonzero(path >= tp)[0]
        hit_sl = np.nonzero(path <= sl)[0]
        i_tp = hit_tp[0] if len(hit_tp) else 99
        i_sl = hit_sl[0] if len(hit_sl) else 99
        if i_sl <= i_tp and i_sl < 99:                 # the stop first, or the same bar: the pessimistic order
            gross, held = sl, i_sl + 1
        elif i_tp < 99:
            gross, held = tp, i_tp + 1
        else:
            gross, held = path[-1], H
        net = gross - FEE_SLIP_RT - FUND_DAY * held * cal_per_bar
        rows.append((c.index[i], net, path[-1]))
    return pd.DataFrame(rows, columns=["date", "net", "hold21"]).assign(asset=aid)


def main():
    print("always-long, every bar since 2012, net of costs; win = net result > 0")
    print(f"{'bracket (TP / SL in sigma)':28} {'win rate':>9} {'expectancy/trade':>17} {'break-even win rate':>20} {'years with positive expectancy':>31}")
    base = pd.concat([run(a, 99, 99) for a in ASSETS])   # no bracket: buy and hold 21 bars
    print(f"{'none (hold 21 bars)':28} {(base['net'] > 0).mean() * 100:8.1f}% {base['net'].mean() * 100:+16.2f}%")
    for k_tp, k_sl in BRACKETS:
        df = pd.concat([run(a, k_tp, k_sl) for a in ASSETS])
        win = (df["net"] > 0).mean() * 100
        exp = df["net"].mean() * 100
        yr = df.groupby(df["date"].dt.year)["net"].mean()
        # break-even win rate for this bracket = SL / (TP + SL) before costs
        be = k_sl / (k_tp + k_sl) * 100
        print(f"TP {k_tp:4.2f} / SL {k_sl:4.2f}{'':13} {win:8.1f}% {exp:+16.2f}% {be:19.1f}% {int((yr > 0).sum()):>14d} of {len(yr)}")
    print("\nper-asset win rate, TP 0.5 / SL 2.0 (a 'high win rate' bracket):")
    df = pd.concat([run(a, 0.5, 2.0) for a in ASSETS])
    for a, g in df.groupby("asset"):
        print(f"  {a:8} win {(g['net'] > 0).mean() * 100:5.1f}%  expectancy {g['net'].mean() * 100:+6.2f}%  buy-and-hold 21d mean {g['hold21'].mean() * 100:+5.2f}%")


if __name__ == "__main__":
    main()
