"""
Kelly leverage test (2026-10-26). Does sizing each trade's leverage by Kelly (mu / sigma^2 of the asset's trade returns) beat the fixed
default leverage on held-out years?

Setup (the user's): the app's own calls replayed by core/gate_tuner.prepare (entry at the anchor close, fan TP P95 / SL P5, first touch
on daily highs / lows, else close of bar 21; Hyperliquid fee + slippage, funding on longs; both directions; global gates from Settings:
confidence check, fan min R:R, 6-of-7 agreement, no take-profit cap); one position per asset at a time; margin = Settings 30% (crypto 10%)
x trend sizing 1.5 with / 0.5 against the 200-day average of closes up to the anchor; compounding per asset.

Baseline: leverage = Settings default (4x), auto-reduced to the highest whole leverage whose liquidation lies beyond the stop.
Kelly: per asset, mu and sigma of the net unleveraged trade return (%) on its TRAIN-year trades -> Kelly exposure f* = mu / sigma^2
(notional as a fraction of capital). Candidates: k in {1, 1/2, 1/4} of f*, turned into a whole leverage at
  'card'  - this trade's margin (trend multiplier included), so the notional is k f*;
  'base'  - the base margin (30% / 10%), so the trend multiplier still scales the notional;
floored, at least 1x, at most the trade's max safe leverage (ceiling 20x); f* <= 0 -> the asset is not traded.
The trade sequence is the same in every variant (sizing only), so only the growth per trade changes.

Pre-registered rule: pick the candidate with the highest summed log growth over the assets on VALIDATION years; PASS if it beats the
baseline on BOTH the validation and the TEST years (summed log growth). Anything else: drop.

RESULT 2026-10-26: FAIL, not implemented. 13 assets, per-asset average from $100: fixed 4x $179 validation / $104 test; full Kelly
$143 / $102, half $127 / $103, quarter $120 / $103 (picked on validation: full Kelly at the base margin, below 4x on both). Cause: the mean
trade return per asset does not carry from one set of years to another (6 of 13 assets lost per trade on their train years but made money
on validation; NVDA +3.6% per trade on validation, -3.2% on test), and mu / sigma^2 amplifies that. Check with mu / sigma fitted on the
validation years instead: full Kelly $93 on test, half $103, quarter $104 vs 4x $104 (only a quarter Kelly at the base margin, $108,
was above; post hoc, not adopted).

    python -m scripts.research.kelly_leverage_test
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import app_settings, gate_tuner                     # noqa: E402
from core.risk_limits import CLUSTERS                         # noqa: E402
from core.year_splits import split_years                      # noqa: E402

OUT = ROOT / "scripts" / "research" / "_work" / "kelly_leverage"
LEV_CEILING = 20
FRACTIONS = [1.0, 0.5, 0.25]
BASES = ["card", "base"]


def trend_side_at(close: np.ndarray, j: np.ndarray) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(close)])
    out = np.zeros(len(j), int)
    for i, jj in enumerate(j):
        if jj + 1 >= 200:
            sma = (cs[jj + 1] - cs[jj + 1 - 200]) / 200
            out[i] = int(np.sign(close[jj] - sma))
    return out


def trades(asset: str, s: dict) -> pd.DataFrame:
    p = gate_tuner.prepare(asset, caps=[0.0], leverage=int(s["default_leverage"]))
    base = gate_tuner.base_params(s)
    gate_on = np.asarray(base["conf_gate_by_regime"], bool)
    reg = np.clip(p["regime"], 1, 3) - 1
    elig = (p["active"] | ~gate_on[reg]) & (p["rr"] >= base["min_rr"] - 1e-12) & (p["agree"] >= base["min_agree"])
    ex, net, j, d = p["exit"][0], p["net"][0], p["j"], p["dir"]
    rows, busy = [], -1
    for i in np.flatnonzero(elig):
        if j[i] < busy:
            continue
        rows.append(i)
        busy = ex[i]
    rows = np.array(rows, int)
    df = pd.DataFrame({"date": p["dates"][rows], "dir": d[rows], "net_pct": net[rows], "lev_base": p["lev"][rows], "j": j[rows]})
    m = gate_tuner.load_rows(asset)   # stop % for the max safe leverage at the ceiling
    px = gate_tuner._prices(asset, gate_tuner.DATA_DIR)
    idx = pd.Series(np.arange(len(m)), index=m["anchor_date"].values)
    mm = m.iloc[idx.reindex(df["date"].values).to_numpy().astype(int)]
    p5 = np.mean([mm[f"{k}_p5_pct"].to_numpy(float) for k in gate_tuner.SLOW], axis=0)
    p95 = np.mean([mm[f"{k}_p95_pct"].to_numpy(float) for k in gate_tuner.SLOW], axis=0)
    sl = np.where(df["dir"] > 0, np.minimum(p5, -1.0), np.maximum(p95, 1.0))
    df["max_safe"] = [gate_tuner._max_safe_leverage(sl[i] / 100, int(df["dir"].iloc[i]), LEV_CEILING) for i in range(len(df))]
    crypto = asset in CLUSTERS["crypto"]
    m_base = (s["crypto_margin_pct_per_trade"] if crypto else s["margin_pct_per_trade"]) / 100
    side = trend_side_at(px["Close"].to_numpy(float), df["j"].to_numpy())
    mult = np.where(side == 0, 1.0, np.where(df["dir"].to_numpy() * side > 0, s["trend_size_up"], s["trend_size_down"]))
    if not s["trend_sizing_enabled"]:
        mult[:] = 1.0
    df["m_base"], df["margin"] = m_base, m_base * mult
    yrs = split_years(asset)
    y = pd.to_datetime(df["date"]).dt.year
    df["role"] = np.where(y.isin(yrs["test"]), "test", np.where(y.isin(yrs["validation"]), "validation", "train"))
    return df


def log_growth(r_pct: np.ndarray, expo: np.ndarray) -> float:
    return float(np.sum(np.log(np.maximum(1 + expo * r_pct / 100, 1e-9))))


def kelly_lev(f: float, k: float, margin: np.ndarray, max_safe: np.ndarray) -> np.ndarray:
    if not np.isfinite(f) or f <= 0:
        return np.zeros(len(margin))
    return np.minimum(np.maximum(np.floor(k * f / margin), 1), max_safe)


def exact_kelly(r: np.ndarray) -> float:
    grid = np.linspace(0, 30, 3001)
    lo = 1 / max(-(r.min()) / 100, 1e-9) if r.min() < 0 else 30
    g = [np.sum(np.log(np.maximum(1 + f * r / 100, 1e-12))) if f < lo else -np.inf for f in grid]
    return float(grid[int(np.argmax(g))])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = app_settings.load()
    cands = [(k, b) for b in BASES for k in FRACTIONS]
    per_asset, tot = [], {r: {"baseline": 0.0, **{f"{b}_{k:g}": 0.0 for k, b in cands}} for r in ("validation", "test")}
    for a in app_settings.asset_ids():
        try:
            df = trades(a, s)
        except Exception as e:
            print(f"{a}: skipped ({type(e).__name__}: {e})")
            continue
        tr = df[df.role == "train"]["net_pct"].to_numpy()
        mu, sd = (float(tr.mean()), float(tr.std(ddof=1))) if len(tr) > 2 else (np.nan, np.nan)
        f = (mu / 100) / (sd / 100) ** 2 if np.isfinite(sd) and sd > 0 else np.nan
        row = {"asset": a, "n_train": int(len(tr)), "mu_train_pct": round(mu, 3), "sigma_train_pct": round(sd, 3),
               "kelly_f": round(f, 3), "exact_kelly_f_train": round(exact_kelly(tr), 3) if len(tr) else None}
        for role in ("validation", "test"):
            sub = df[df.role == role]
            r = sub["net_pct"].to_numpy()
            row[f"n_{role}"] = int(len(sub))
            row[f"mu_{role}_pct"] = round(float(r.mean()), 3) if len(r) else None
            g = log_growth(r, sub["margin"].to_numpy() * sub["lev_base"].to_numpy())
            row[f"{role}_baseline"] = round(100 * np.exp(g), 1)
            tot[role]["baseline"] += g
            for k, b in cands:
                mg = sub["margin"].to_numpy() if b == "card" else sub["m_base"].to_numpy()
                L = kelly_lev(f, k, mg, sub["max_safe"].to_numpy())
                gk = log_growth(r, sub["margin"].to_numpy() * L)
                row[f"{role}_{b}_{k:g}"] = round(100 * np.exp(gk), 1)
                row[f"{role}_{b}_{k:g}_avg_lev"] = round(float(L.mean()), 2) if len(L) else None
                tot[role][f"{b}_{k:g}"] += gk
        per_asset.append(row)
        print(f"{a}: train n={len(tr)} mu={mu:+.2f}% sd={sd:.2f}% f*={f:.2f} | val base {row['validation_baseline']} "
              f"half-card {row['validation_card_0.5']} | test base {row['test_baseline']} half-card {row['test_card_0.5']}")
    best = max(tot["validation"], key=lambda c: tot["validation"][c] if c != "baseline" else -np.inf)
    verdict = {"picked_on_validation": best,
               "validation": {c: round(v, 3) for c, v in tot["validation"].items()},
               "test": {c: round(v, 3) for c, v in tot["test"].items()},
               "pass": bool(tot["validation"][best] > tot["validation"]["baseline"] and tot["test"][best] > tot["test"]["baseline"])}
    pd.DataFrame(per_asset).to_csv(OUT / "per_asset.csv", index=False)
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
