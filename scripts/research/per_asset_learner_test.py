# Research script (2026-10-01, night): "long at the right time is great, especially with compounding, for someone with little to invest.
# Why not have a bot that learns for each asset what beats buy and hold?"  Both, on the user's nine assets.
# Run from the repo root:  python scripts/research/per_asset_learner_test.py        (writes scripts/research/_work/per_asset_learner.json)
"""
PRE-REGISTERED (before any result).

Costs are a SMALL INVESTOR's at 1x (no leverage): 0.05% fee + 0.03% slippage per side (0.16% a round trip), no funding (spot, not perpetuals), idle
cash earns the US risk-free rate. Everything compounds: $1,000 at the start, one position at a time per asset.

PART 1 - COMPOUNDING. For each asset, from the first week the tools' combined vote exists (2018-2021 depending on the asset) to the end of the data:
  BH            buy and hold
  TOOLS_LF      hold the asset while the combined vote (KNN + TimesFM + network + market context) is LONG, cash otherwise (weekly)
  TOOLS_LF_BR   the "long at the right time" trade: when flat at a week-end and the vote is LONG, buy with a 0.25-sigma target / 2-sigma stop / 21-bar expiry, one trade at a time
  ALWAYS_BR     the same bracket trade every time it is flat, whatever the vote says
  TOOLS_LS      long when the vote is LONG, short when SHORT (weekly)
Final value of $1,000, CAGR, worst drawdown.

PART 2 - A BOT THAT LEARNS PER ASSET WHAT BEATS BUY AND HOLD. A menu of strategies per asset. On the first trading day of each year the bot looks back over the
last L years of that asset only, picks the strategy with the highest compounded return there (alternative criterion: highest Sharpe), and runs it for that
year. Nothing it uses is from the future. Switching strategy costs 0.16%.
  A. Classic menu over each asset's whole history, L = 3 years: BH, SMA200 (long above the 200-day average), TSMOM12 (long when the 12-month return is
     positive), VM15 (volatility target 15%), TREND3xVM15.
  B. Full menu where the tools exist, L = 2 years: A's menu plus TOOLS_LF, TOOLS_LS, TOOLS_LF_BR, ALWAYS_BR.
The bot "beats buy and hold" only if its compounded result is above buying and holding in at least 6 of the 9 assets over the out-of-sample years, in both A and B.
For scale, the HINDSIGHT bot (the strategy that turned out best each year) is also shown: that is what perfect knowledge of "what beats buy and hold" would give.
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))
sys.path.insert(0, str(ROOT / "scripts" / "research" / "global_nn"))

import numpy as np                    # noqa: E402
import pandas as pd                   # noqa: E402

import all_tools_longshort_test as AT                                   # noqa: E402
from better_brain_test import french_factors, run_rule, signals, stats   # noqa: E402
from bracket_longshort_test import entries_for, load, prepare            # noqa: E402
from core.timesfm_backtest import ASSETS                                 # noqa: E402

OUT = ROOT / "scripts" / "research" / "_work" / "per_asset_learner.json"
K_TP, K_SL, H = 0.25, 2.0, 21
SPOT_RT = 2 * (0.05 + 0.03) / 100.0
SWITCH_COST = SPOT_RT


def bracket_daily(d, decisions, rf_d):
    """One bracket trade at a time. decisions: {bar index: +1 / -1 / 0} at week-ends. Daily marked-to-market returns, cash at the risk-free rate."""
    n = len(d["C"])
    ret = np.full(n, np.nan)
    first = min(decisions) if decisions else n
    ret[first:] = rf_d[first:]                          # flat days earn cash
    busy_until = -1
    for b in sorted(decisions):
        if b < busy_until or b + H >= n:
            continue
        direction = decisions[b]
        if direction == 0:
            continue
        p0, s = d["C"][b], d["sig"][b]
        if not np.isfinite(s) or s <= 0:
            continue
        tp = p0 * (1 + direction * K_TP * s)
        sl = p0 * (1 - direction * K_SL * s)
        exit_bar, exit_px = b + H, d["C"][b + H]
        for j in range(1, H + 1):
            t = b + j
            o, hi, lo = d["O"][t], d["H"][t], d["L"][t]
            stop = (lo <= sl) if direction == 1 else (hi >= sl)
            target = (hi >= tp) if direction == 1 else (lo <= tp)
            if stop:
                exit_bar, exit_px = t, (min(sl, o) if direction == 1 else max(sl, o))
                break
            if target:
                exit_bar, exit_px = t, (max(tp, o) if direction == 1 else min(tp, o))
                break
        for t in range(b + 1, exit_bar):
            ret[t] = direction * (d["C"][t] / d["C"][t - 1] - 1)
        ret[exit_bar] = direction * (exit_px / d["C"][exit_bar - 1] - 1) - SPOT_RT
        busy_until = exit_bar
    return pd.Series(ret, index=d["idx"])


def final_value(r, start=1000.0):
    r = r.dropna()
    return float(start * (1 + r).prod()) if len(r) else float("nan")


def learner(cands, years, lookback_years, criterion, rf):
    """Walk-forward: at each year start pick the candidate with the best trailing compounded return (or Sharpe) over `lookback_years`."""
    out, picks, prev = [], {}, None
    for y in years:
        y0, y1 = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31")
        lb0 = y0 - pd.DateOffset(years=lookback_years)
        best, best_score = None, -np.inf
        for name, r in cands.items():
            hist = r.loc[lb0: y0 - pd.Timedelta(days=1)]
            if hist.notna().sum() < 0.9 * len(hist) or len(hist) < 150:
                continue
            h = hist.fillna(0.0)
            if criterion == "cagr":
                score = float((1 + h).prod())
            else:
                score = float(h.mean() / (h.std() + 1e-12))
            if score > best_score:
                best, best_score = name, score
        if best is None:
            continue
        yr = cands[best].loc[y0:y1].fillna(0.0).copy()
        if len(yr) == 0:
            continue
        if prev is not None and best != prev:
            yr.iloc[0] -= SWITCH_COST
        picks[y] = best
        prev = best
        out.append(yr)
    return (pd.concat(out) if out else pd.Series(dtype=float)), picks


def hindsight(cands, years):
    out, picks = [], {}
    for y in years:
        y0, y1 = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31")
        best, best_v = None, -np.inf
        for name, r in cands.items():
            yr = r.loc[y0:y1]
            if len(yr) == 0 or yr.isna().mean() > 0.1:
                continue
            v = float((1 + yr.fillna(0.0)).prod())
            if v > best_v:
                best, best_v = name, v
        if best is not None:
            out.append(cands[best].loc[y0:y1].fillna(0.0))
            picks[y] = best
    return (pd.concat(out) if out else pd.Series(dtype=float)), picks


PNG = ROOT / "scripts" / "research" / "_work" / "right_longs_compounding.png"
STYLE = {"BH": ("Buy and hold", "#111827", 2.2), "TOOLS_LF": ("Hold only when the tools say LONG", "#2563EB", 1.6),
         "TOOLS_LF_BR": ("'Right long' bracket trades (tools LONG)", "#F59E0B", 1.4), "ALWAYS_BR": ("Bracket trades, always long", "#9CA3AF", 1.2),
         "TOOLS_LS": ("Tools long/short", "#DC2626", 1.2)}


def plot_part1(curves):
    """Growth of $1,000 per asset, log scale, one panel per asset."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fig, axes = plt.subplots(3, 3, figsize=(16, 12.5))
    for ax, (a, cv) in zip(axes.ravel(), curves.items()):
        for name, (label, color, lw) in STYLE.items():
            s = cv[name].dropna()
            ax.plot(s.index, s.values, color=color, lw=lw, label=label)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
        finals = {k: cv[k].dropna().iloc[-1] for k in STYLE}
        ax.set_title(f"{a}   hold ${finals['BH']:,.0f}  |  tools LONG ${finals['TOOLS_LF']:,.0f}  |  right longs ${finals['TOOLS_LF_BR']:,.0f}", fontsize=9.5)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=10, frameon=False)
    fig.suptitle("Your nine assets: $1,000 compounded from the first week all the tools vote (1x, small-investor costs, cash earns the risk-free rate)", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG, dpi=110)
    plt.close(fig)
    print("chart saved to", PNG)


def main():
    fac = french_factors()
    rf = fac["RF"].dropna()
    rets_cal = AT.calendar_returns()
    sig = AT.raw_signals(rets_cal)
    results = {"part1": {}, "part2A": {}, "part2B": {}}

    print("PART 1 - COMPOUNDING, $1,000 at 1x, small-investor costs (0.16% a round trip, no funding), cash earns the risk-free rate")
    print(f"{'asset':8} {'from':10} | {'buy & hold':>12} {'TOOLS_LF':>12} {'TOOLS_LF_BR':>12} {'ALWAYS_BR':>12} {'TOOLS_LS':>12}   (final value of $1,000; CAGR / worst drawdown below)")
    cand_all = {}
    part1_curves = {}
    for a in ASSETS:
        d = prepare(load(a), a)
        r = pd.Series(d["C"], index=d["idx"]).pct_change()
        rfd = rf.reindex(rf.index.union(r.index)).ffill().reindex(r.index).fillna(0.0)
        years = (r.index[-1] - r.index[0]).days / 365.25
        bpy = (len(r) - 1) / years
        rf_bar = (rfd * 252.0 / bpy).values
        votes = AT.weekly_votes(sig[a], rets_cal[a])
        score, unanimous = AT.combine(votes)
        score = score.dropna()
        # classic rules on the same series
        sg = signals(r.dropna())
        cands = {"BH": r}
        for name in ("SMA200", "TSMOM12", "VM15", "TREND3xVM15"):
            cands[name] = run_rule(sg[name], r.dropna(), rf)[0].reindex(r.index)
        # the tools: weekly holding rules
        cands["TOOLS_LF"] = AT.run_positions(AT.positions(score, None, "LF", 1), r.dropna(), rf).reindex(r.index)
        cands["TOOLS_LS"] = AT.run_positions(AT.positions(score, None, "LS", 1), r.dropna(), rf).reindex(r.index)
        # the bracket trades, one at a time
        wk = entries_for(d, weekly=True, since=score.index[0])
        pos_of = {d["idx"][i]: i for i in wk}
        dec_lf = {pos_of[t]: (1 if score.get(t, 0) > 0 else 0) for t in pos_of if t in score.index}
        dec_ls = {pos_of[t]: (1 if score.get(t, 0) > 0 else (-1 if score.get(t, 0) < 0 else 0)) for t in pos_of if t in score.index}
        dec_al = {pos_of[t]: 1 for t in pos_of if t in score.index}
        cands["TOOLS_LF_BR"] = bracket_daily(d, dec_lf, rf_bar)
        cands["ALWAYS_BR"] = bracket_daily(d, dec_al, rf_bar)
        cands["TOOLS_LS_BR"] = bracket_daily(d, dec_ls, rf_bar)
        cand_all[a] = cands
        start = score.index[0] + pd.Timedelta(days=3)
        row = {}
        line1 = f"{a:8} {str(start.date()):10} |"
        line2 = f"{'':8} {'':10} |"
        for name in ("BH", "TOOLS_LF", "TOOLS_LF_BR", "ALWAYS_BR", "TOOLS_LS"):
            rr = cands[name].loc[start:].dropna()
            m = stats(rr, rf)
            fv = final_value(rr)
            row[name] = {"final": fv, "cagr": m["cagr"], "max_dd": m["max_dd"]}
            line1 += f" {fv:12,.0f}"
            line2 += f" {m['cagr']*100:5.1f}%/{m['max_dd']*100:4.0f}%"
        results["part1"][a] = {"from": str(start.date()), **row}
        part1_curves[a] = {name: (1000 * (1 + cands[name].loc[start:].fillna(0.0)).cumprod()) for name in ("BH", "TOOLS_LF", "TOOLS_LF_BR", "ALWAYS_BR", "TOOLS_LS")}
        print(line1)
        print(line2)
    plot_part1(part1_curves)

    def run_part(label, menu, lookback, key, start_year=None):
        print(f"\n{label}")
        print(f"{'asset':8} {'years':>11} | {'buy & hold':>12} {'bot (CAGR pick)':>16} {'bot (Sharpe pick)':>18} {'hindsight bot':>14} | picks of the CAGR bot")
        wins_c = wins_s = 0
        n = 0
        for a in ASSETS:
            cands = {k: v for k, v in cand_all[a].items() if k in menu}
            first_avail = min(v.dropna().index[0] for v in cands.values())
            if start_year is not None:
                # the full menu only makes sense once the tools exist: start when the tools have `lookback` years of history
                tool_first = min(cand_all[a][k].dropna().index[0] for k in ("TOOLS_LF", "TOOLS_LS", "TOOLS_LF_BR", "ALWAYS_BR"))
                y_first = (tool_first + pd.DateOffset(years=lookback)).year + 1
            else:
                y_first = (first_avail + pd.DateOffset(years=lookback)).year + 1
            last = cand_all[a]["BH"].index[-1].year
            years = list(range(y_first, last + 1))
            if not years:
                continue
            bot_c, picks_c = learner(cands, years, lookback, "cagr", rf)
            bot_s, _ = learner(cands, years, lookback, "sharpe", rf)
            hs, _ = hindsight(cands, years)
            bh = cand_all[a]["BH"].loc[pd.Timestamp(f"{years[0]}-01-01"):].fillna(0.0)
            fv_bh, fv_c, fv_s, fv_h = final_value(bh), final_value(bot_c), final_value(bot_s), final_value(hs)
            wins_c += int(fv_c > fv_bh)
            wins_s += int(fv_s > fv_bh)
            n += 1
            results[key][a] = {"years": [years[0], years[-1]], "bh": fv_bh, "bot_cagr": fv_c, "bot_sharpe": fv_s, "hindsight": fv_h, "picks": picks_c}
            pk = ", ".join(f"{y % 100:02d}:{p}" for y, p in picks_c.items())
            print(f"{a:8} {years[0]}-{years[-1]} | {fv_bh:12,.0f} {fv_c:16,.0f} {fv_s:18,.0f} {fv_h:14,.0f} | {pk[:120]}")
        print(f"  the learning bot beat buy and hold in {wins_c} of {n} assets (CAGR pick) and {wins_s} of {n} (Sharpe pick); the pre-registered bar is 6 of 9")
        results[key]["summary"] = {"wins_cagr": wins_c, "wins_sharpe": wins_s, "n": n}

    run_part("PART 2A - the learning bot, classic menu, each asset's whole history, 3-year look-back (final value of $1,000 invested at the start of the out-of-sample years)",
             {"BH", "SMA200", "TSMOM12", "VM15", "TREND3xVM15"}, 3, "part2A")
    run_part("PART 2B - the learning bot, full menu incl. every tool, 2-year look-back, from the first year the tools have two years of history",
             {"BH", "SMA200", "TSMOM12", "VM15", "TREND3xVM15", "TOOLS_LF", "TOOLS_LS", "TOOLS_LF_BR", "ALWAYS_BR"}, 2, "part2B", start_year=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
