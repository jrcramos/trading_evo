"""Per-asset evolved strategies (run_evo_assets.m, 2026-11-10): what each winner does on train / validation / test years.

Reads runs/peras_<ASSET>_daily.csv and runs/peras_winners.csv (evo_asset_export.m). Writes runs/peras_report.csv (one row per asset
and year set: growth a year, the asset's own 1x spot hold, worst drawdown inside one calendar year for both, share of days long /
short / flat, average position size, position flips a year, days liquidated, years beating hold) and peras_report.png (growth of
1 on the TEST years only, strategy against spot hold, one panel per asset).
"""
import glob, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "..", "_work", "evo")
RUNS = os.path.join(WORK, "runs")
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "peras"
ROLES = {1: "train", 2: "validation", 3: "test"}


def year_dd(logs, years):
    worst = 0.0
    for _, g in logs.groupby(years):
        c = g.cumsum().values
        peak = np.maximum.accumulate(np.concatenate([[0.0], c]))[1:]
        worst = min(worst, float((np.exp(c - peak) - 1).min()))
    return 100 * worst


def main():
    W = pd.read_csv(os.path.join(RUNS, PREFIX + "_winners.csv")).set_index("asset")
    rows, daily = [], {}
    for f in sorted(glob.glob(os.path.join(RUNS, PREFIX + "_*_daily.csv"))):
        a = os.path.basename(f)[len(PREFIX) + 1:-10]
        if a not in W.index:                      # a daily file left by an earlier run of other assets
            continue
        d = pd.read_csv(f, parse_dates=["date"])
        d["hold"] = np.log(np.maximum(1 + d.asset_return, 0.01))
        d["year"] = d.date.dt.year
        daily[a] = d
        for r, name in ROLES.items():
            m = d[d.role == r]
            yrs = W.loc[a, "yrs_" + name]
            sgn = np.sign(m.position.values)
            by = m.groupby("year")[["log_growth", "hold"]].sum()
            pm = m.position.mean()
            same = np.log(np.maximum(1 + pm * m.asset_return - m.funding * m.calendar_days * max(pm, 0), 0.01)) if "funding" in m else m.hold * np.nan
            cs, ch = m.log_growth.cumsum().values, m.hold.cumsum().values
            dd = lambda c: 100 * (np.exp(-(np.maximum.accumulate(np.concatenate([[0.0], c])) - np.concatenate([[0.0], c])).max()) - 1)
            rows.append(dict(
                same_size_hold=100 * (np.exp(same.sum() / yrs) - 1), drawdown=dd(cs), hold_drawdown=dd(ch),
                asset=a, years=name, max_leverage=W.loc[a, "max_leverage"],
                growth=100 * (np.exp(m.log_growth.sum() / yrs) - 1), hold=100 * (np.exp(m.hold.sum() / yrs) - 1),
                worst_year_drawdown=year_dd(m.log_growth, m.year), hold_worst_year_drawdown=year_dd(m.hold, m.year),
                long_pct=100 * (sgn > 0).mean(), short_pct=100 * (sgn < 0).mean(), flat_pct=100 * (sgn == 0).mean(),
                avg_size=np.abs(m.position).mean(), flips_per_year=(np.diff(sgn) != 0).sum() / yrs,
                liquidated_days=int((m.log_growth < -4).sum()),
                years_beating_hold=int((by.log_growth > by.hold).sum()), years_total=len(by),
                worst_year=100 * (np.exp(by.log_growth.min()) - 1)))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(RUNS, PREFIX + "_report.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
    print(R.round(1).to_string(index=False))

    assets = list(daily)
    ncol = 4
    nrow = max(1, -(-len(assets) // ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 2.75 * nrow), dpi=110, squeeze=False)
    for ax in axes.ravel()[len(assets):]:
        ax.axis("off")
    for ax, a in zip(axes.ravel(), assets):
        m = daily[a][daily[a].role == 3].reset_index(drop=True)
        ax.plot(np.exp(m.hold.cumsum()), color="#8a8f98", lw=1.6, label="Spot hold")
        ax.plot(np.exp(m.log_growth.cumsum()), color="#2563eb", lw=2, label="Evolved strategy")
        ax.set_yscale("log")
        ax.set_title("%s (up to %.1fx)" % (a, W.loc[a, "max_leverage"]), fontsize=11, loc="left")
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Test years only: growth of 1 (log scale), each asset's evolved strategy against its own spot hold\n"
                 "x axis: trading days of the test years, joined end to end", fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(WORK, PREFIX + "_report.png")
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
