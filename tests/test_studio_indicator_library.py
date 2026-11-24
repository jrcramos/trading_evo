"""The Studio indicator library (web/js/studio_indicators.js) against independent references.

Each reference below is written separately in numpy / pandas from the published formula, so a wrong JS formula and a
wrong reference would have to make the same mistake. Hand-made cases check exact known values (SMA of 1..10, RSI of a
straight rise, Stochastic at the top of its range, ...). The JS runs under Node; skipped when Node is not installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "web" / "js" / "studio_indicators.js"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def run_js(requests, ohlcv):
    """Compute [(id, params), ...] on one OHLCV dict in Node; returns a list of {output: [values]}."""
    script = (
        "const I = require(process.argv[1]);"
        "let raw = ''; process.stdin.on('data', c => raw += c); process.stdin.on('end', () => {"
        " const q = JSON.parse(raw);"
        " const out = q.requests.map(([id, p]) => I.compute(id, q.ohlcv, p));"
        " process.stdout.write(JSON.stringify({ out, n: I.LIBRARY.length, ids: I.LIBRARY.map(s => s.id) }));"
        "});"
    )
    res = subprocess.run(
        [NODE, "-e", script, str(LIB)],
        input=json.dumps({"requests": requests, "ohlcv": ohlcv}),
        capture_output=True, text=True, timeout=120,
    )
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def arr(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(20261124)
    n = 400
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n)))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.01, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.01, n)))
    vol = rng.uniform(1e5, 5e5, n)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol})
    return df


def ohlcv_of(df):
    return {k: df[k].tolist() for k in ("open", "high", "low", "close", "volume")}


# ---------------------------------------------------------------- references (pandas / numpy, written separately)
def ref_sma(s, n):
    return s.rolling(n).mean()


def ref_ema_sma_seed(s, n, alpha=None):
    """EMA with the first value = SMA of the first n values (Pine v5 ta.ema / ta.rma, TA-Lib)."""
    alpha = 2 / (n + 1) if alpha is None else alpha
    out = np.full(len(s), np.nan)
    vals = s.to_numpy()
    start = np.argmax(~np.isnan(vals))
    seed_end = start + n - 1
    out[seed_end] = vals[start:seed_end + 1].mean()
    for i in range(seed_end + 1, len(vals)):
        out[i] = alpha * vals[i] + (1 - alpha) * out[i - 1]
    return pd.Series(out, index=s.index)


def ref_rma(s, n):
    return ref_ema_sma_seed(s, n, 1 / n)


def ref_wma(s, n):
    w = np.arange(1, n + 1)
    return s.rolling(n).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)


def ref_tr(df):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    tr.iloc[0] = df["high"].iloc[0] - df["low"].iloc[0]
    return tr


def ref_rsi(s, n):
    d = s.diff()
    up = ref_rma(d.clip(lower=0).iloc[1:], n).reindex(s.index)
    dn = ref_rma((-d).clip(lower=0).iloc[1:], n).reindex(s.index)
    return 100 - 100 / (1 + up / dn)


def close_enough(js, ref, rtol=1e-9, atol=1e-9, min_points=50):
    js = arr(js)
    ref = np.asarray(ref, dtype=float)
    both = ~np.isnan(js) & ~np.isnan(ref)
    assert both.sum() >= min_points, f"only {both.sum()} comparable points"
    # where the reference has a value the JS must have one too (and the other way round)
    assert np.array_equal(np.isnan(js), np.isnan(ref)), "warm-up / missing values differ"
    np.testing.assert_allclose(js[both], ref[both], rtol=rtol, atol=atol)


# ---------------------------------------------------------------- tests
def test_library_has_dozens_of_unique_indicators(market):
    res = run_js([], ohlcv_of(market))
    assert res["n"] >= 80
    assert len(set(res["ids"])) == len(res["ids"])
    assert all(i.startswith("lib_") for i in res["ids"]), "library ids must not collide with make_inputs features"


def test_every_indicator_computes_finite_values_of_the_right_length(market):
    ids = run_js([], ohlcv_of(market))["ids"]
    res = run_js([[i, {}] for i in ids], ohlcv_of(market))["out"]
    n = len(market)
    for ind_id, out in zip(ids, res):
        assert out, f"{ind_id} returned nothing"
        for key, values in out.items():
            assert len(values) == n, f"{ind_id}.{key} has {len(values)} values for {n} bars"
            a = arr(values)
            if ind_id in ("lib_fractals", "lib_zigzag", "lib_atr_stop"):
                continue  # sparse by design
            assert np.isfinite(a).sum() >= n * 0.3, f"{ind_id}.{key} is mostly empty"


def test_moving_averages_match_reference(market):
    c = market["close"]
    reqs = [["lib_sma", {"length": 20}], ["lib_ema", {"length": 20}], ["lib_wma", {"length": 15}],
            ["lib_rma", {"length": 14}], ["lib_hma", {"length": 16}], ["lib_dema", {"length": 10}],
            ["lib_trima", {"length": 20}], ["lib_lsma", {"length": 25}], ["lib_vwma", {"length": 20}]]
    out = run_js(reqs, ohlcv_of(market))["out"]
    close_enough(out[0]["ma"], ref_sma(c, 20))
    close_enough(out[1]["ma"], ref_ema_sma_seed(c, 20))
    close_enough(out[2]["ma"], ref_wma(c, 15))
    close_enough(out[3]["ma"], ref_rma(c, 14))
    hma = ref_wma(2 * ref_wma(c, 8) - ref_wma(c, 16), 4)
    close_enough(out[4]["ma"], hma)
    e1 = ref_ema_sma_seed(c, 10)
    close_enough(out[5]["ma"], 2 * e1 - ref_ema_sma_seed(e1.dropna(), 10).reindex(c.index))
    close_enough(out[6]["ma"], ref_sma(ref_sma(c, 10), 11))
    lsma = c.rolling(25).apply(lambda y: np.polyval(np.polyfit(np.arange(25), y, 1), 24), raw=True)
    close_enough(out[7]["ma"], lsma, rtol=1e-7)
    close_enough(out[8]["ma"], (c * market["volume"]).rolling(20).mean() / market["volume"].rolling(20).mean())


def test_bands_match_reference(market):
    c = market["close"]
    out = run_js([["lib_bbands", {"length": 20, "mult": 2}], ["lib_envelope", {"length": 10, "pct": 3}],
                  ["lib_chandelier", {"length": 22, "mult": 3}]], ohlcv_of(market))["out"]
    m = c.rolling(20).mean()
    sd = c.rolling(20).std(ddof=0)
    close_enough(out[0]["basis"], m)
    close_enough(out[0]["upper"], m + 2 * sd)
    close_enough(out[0]["lower"], m - 2 * sd)
    close_enough(out[1]["upper"], c.rolling(10).mean() * 1.03)
    a = ref_rma(ref_tr(market), 22)
    close_enough(out[2]["long"], market["high"].rolling(22).max() - 3 * a)
    close_enough(out[2]["short"], market["low"].rolling(22).min() + 3 * a)


def test_oscillators_match_reference(market):
    c, h, lo = market["close"], market["high"], market["low"]
    reqs = [["lib_rsi", {"length": 14}], ["lib_stoch", {"k": 14, "smoothK": 3, "d": 3}],
            ["lib_macd", {"fast": 12, "slow": 26, "signal": 9}], ["lib_cci", {"length": 20}],
            ["lib_willr", {"length": 14}], ["lib_roc", {"length": 9}], ["lib_cmo", {"length": 9}],
            ["lib_trix", {"length": 18, "signal": 9}], ["lib_ao", {}]]
    out = run_js(reqs, ohlcv_of(market))["out"]

    close_enough(out[0]["rsi"], ref_rsi(c, 14))

    raw_k = 100 * (c - lo.rolling(14).min()) / (h.rolling(14).max() - lo.rolling(14).min())
    k = raw_k.rolling(3).mean()
    close_enough(out[1]["k"], k)
    close_enough(out[1]["d"], k.rolling(3).mean())

    macd = ref_ema_sma_seed(c, 12) - ref_ema_sma_seed(c, 26)
    sig = ref_ema_sma_seed(macd.dropna(), 9).reindex(c.index)
    close_enough(out[2]["macd"], macd)
    close_enough(out[2]["signal"], sig)
    close_enough(out[2]["hist"], macd - sig)

    tp = (h + lo + c) / 3
    md = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    close_enough(out[3]["cci"], (tp - tp.rolling(20).mean()) / (0.015 * md))

    close_enough(out[4]["r"], -100 * (h.rolling(14).max() - c) / (h.rolling(14).max() - lo.rolling(14).min()))
    close_enough(out[5]["roc"], 100 * (c / c.shift(9) - 1))

    d = c.diff()
    su, sd_ = d.clip(lower=0).rolling(9).sum(), (-d).clip(lower=0).rolling(9).sum()
    close_enough(out[6]["cmo"], 100 * (su - sd_) / (su + sd_))

    e3 = ref_ema_sma_seed(ref_ema_sma_seed(ref_ema_sma_seed(c, 18).dropna(), 18).dropna(), 18).reindex(c.index)
    close_enough(out[7]["trix"], 100 * e3.pct_change(fill_method=None))

    hl2 = (h + lo) / 2
    close_enough(out[8]["ao"], hl2.rolling(5).mean() - hl2.rolling(34).mean())


def test_trend_volatility_and_volume_match_reference(market):
    c, h, lo, v = market["close"], market["high"], market["low"], market["volume"]
    reqs = [["lib_atr", {"length": 14}], ["lib_adx", {"length": 14, "adx": 14}], ["lib_obv", {}],
            ["lib_cmf", {"length": 20}], ["lib_mfi", {"length": 14}], ["lib_aroon", {"length": 14}],
            ["lib_zscore", {"length": 20}], ["lib_hv", {"length": 20, "annual": 365}]]
    out = run_js(reqs, ohlcv_of(market))["out"]

    tr = ref_tr(market)
    close_enough(out[0]["atr"], ref_rma(tr, 14))

    up, dn = h.diff(), -lo.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=c.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=c.index)
    pdm[0] = mdm[0] = np.nan
    atr14 = ref_rma(tr, 14)
    plus = 100 * ref_rma(pdm.iloc[1:], 14).reindex(c.index) / atr14
    minus = 100 * ref_rma(mdm.iloc[1:], 14).reindex(c.index) / atr14
    dx = 100 * (plus - minus).abs() / (plus + minus)
    close_enough(out[1]["plus"], plus)
    close_enough(out[1]["minus"], minus)
    close_enough(out[1]["adx"], ref_rma(dx.dropna(), 14).reindex(c.index))

    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    close_enough(out[2]["obv"], obv, rtol=1e-9, atol=1e-3)

    mfv = ((c - lo) - (h - c)) / (h - lo) * v
    close_enough(out[3]["cmf"], mfv.rolling(20).sum() / v.rolling(20).sum())

    tp = (h + lo + c) / 3
    rmf = tp * v
    pos = rmf.where(tp.diff() > 0, 0.0).rolling(14).sum()
    neg = rmf.where(tp.diff() < 0, 0.0).rolling(14).sum()
    mfi = 100 - 100 / (1 + pos / neg)
    mfi[:14] = np.nan  # the first bar has no change
    close_enough(out[4]["mfi"], mfi)

    bars_since_high = h.rolling(15).apply(lambda x: np.argmax(x[::-1]), raw=True)  # 0 = the high is on this bar
    close_enough(out[5]["up"], 100 * (14 - bars_since_high) / 14)

    close_enough(out[6]["z"], (c - c.rolling(20).mean()) / c.rolling(20).std(ddof=0))
    close_enough(out[7]["hv"], 100 * np.log(c / c.shift(1)).rolling(20).std(ddof=0) * np.sqrt(365))


def test_known_values_by_hand():
    ten = list(range(1, 11))
    flat = {"open": ten, "high": ten, "low": ten, "close": ten, "volume": [1] * 10}
    out = run_js([["lib_sma", {"length": 3}], ["lib_rsi", {"length": 3}], ["lib_wma", {"length": 3}],
                  ["lib_ema", {"length": 3}], ["lib_mom", {"length": 2}]], flat)["out"]
    assert out[0]["ma"] == [None, None, 2, 3, 4, 5, 6, 7, 8, 9]
    # a straight rise has no losses: RSI = 100 once warmed up
    assert [v for v in out[1]["rsi"] if v is not None] == [100.0] * 7
    # WMA(3) of 1,2,3 = (1 + 4 + 9) / 6
    assert out[2]["ma"][2] == pytest.approx(14 / 6)
    # EMA(3): seed = SMA(1,2,3) = 2, then 0.5 x 4 + 0.5 x 2 = 3
    assert out[3]["ma"][2] == pytest.approx(2) and out[3]["ma"][3] == pytest.approx(3)
    assert out[4]["mom"][2:] == [2] * 8

    # Stochastic: a close at the top of its 3-bar range is 100, at the bottom 0
    bars = {"open": [1, 2, 3, 2, 1], "high": [1, 2, 3, 3, 3], "low": [0, 0, 0, 1, 0], "close": [1, 2, 3, 2, 0], "volume": [1] * 5}
    st = run_js([["lib_stoch", {"k": 3, "smoothK": 1, "d": 1}]], bars)["out"][0]["k"]
    assert st[2] == pytest.approx(100) and st[4] == pytest.approx(0)

    # Bollinger Bands of a constant series collapse onto the basis; CCI of a constant series is undefined
    const = {"open": [5] * 30, "high": [5] * 30, "low": [5] * 30, "close": [5] * 30, "volume": [1] * 30}
    bb, cci = run_js([["lib_bbands", {"length": 20}], ["lib_cci", {"length": 20}]], const)["out"]
    assert bb["upper"][-1] == bb["lower"][-1] == 5
    assert cci["cci"][-1] is None


def test_missing_values_do_not_poison_the_series(market):
    o = ohlcv_of(market)
    o["close"][100] = None
    out = run_js([["lib_sma", {"length": 10}], ["lib_rsi", {"length": 14}]], o)["out"]
    sma = out[0]["ma"]
    # the window restarts after the gap: bars 101..110 are the first 10 complete values again
    assert all(v is None for v in sma[100:110])
    assert sma[110] is not None and sma[-1] is not None
    assert out[1]["rsi"][-1] is not None


# ---------------------------------------------------------------------------
# Warm-up history: indicators run on the bars before the window + the window, then are cut back to the window
# ---------------------------------------------------------------------------
WARM_JS = r"""
const fs = require('fs'); const vm = require('vm'); const path = require('path');
const root = process.argv[1];
const doc = { readyState: 'complete', getElementById: () => null, querySelector: () => null, querySelectorAll: () => [],
  addEventListener() {}, createElement: () => ({ style: {}, classList: { add() {}, remove() {} }, appendChild() {}, addEventListener() {} }),
  body: { appendChild() {} } };
const store = { getItem: () => null, setItem() {} };
const win = { StudioIndicators: require(path.join(root, 'web/js/studio_indicators.js')), localStorage: store, addEventListener() {} };
win.window = win;
const ctx = vm.createContext(Object.assign(win, { document: doc, console, localStorage: store }));
for (const f of ['web/js/app/14_studio_scales_types.js', 'web/js/app/18_studio_indicator_library.js'])
  vm.runInContext(fs.readFileSync(path.join(root, f), 'utf8'), ctx);
let raw = ''; process.stdin.on('data', c => raw += c); process.stdin.on('end', () => {
  const q = JSON.parse(raw);
  const W = win.StudioWarmHistory; const L = win.StudioIndicators;
  const cut = (o, a, b) => ({ open: o.open.slice(a, b), high: o.high.slice(a, b), low: o.low.slice(a, b), close: o.close.slice(a, b), volume: o.volume.slice(a, b) });
  const k = q.split;
  const full = { dates: q.dates, ohlcv: q.ohlcv };
  const hist = Object.assign({ dates: q.dates.slice(0, k) }, cut(q.ohlcv, 0, k));
  const win1 = { dates: q.dates.slice(k), ohlcv: cut(q.ohlcv, k), history: hist };
  const out = {};
  // daily
  const w = W.get(win1);
  out.daily = { offset: w.offset, n: w.n, close: w.ohlcv.close, dates: w.dates,
    ema: W.sliceToWindow(L.compute('lib_ema', w.ohlcv, { length: 200 }), w.offset, w.n).ma,
    emaWindowOnly: L.compute('lib_ema', win1.ohlcv, { length: 200 }).ma };
  // weekly: the window resampled like the chart does, with the history kept on it
  const fullW = win.aggregateStudioData(full, '1w');
  const winW = win.aggregateStudioData(win1, '1w');
  const ww = W.get(winW);
  out.weekly = { offset: ww.offset, dates: ww.dates, close: ww.ohlcv.close, fullDates: fullW.dates, fullClose: fullW.ohlcv.close, winDates: winW.dates };
  // replay: the window cut to its first 30 bars
  const rep = Object.assign({}, win1, { dates: win1.dates.slice(0, 30), ohlcv: cut(win1.ohlcv, 0, 30) });
  const wr = W.get(rep);
  out.replay = { n: wr.n, last: wr.dates[wr.dates.length - 1], repLast: rep.dates[29] };
  // no history ("all" horizon) -> null, indicators fall back to the window
  out.none = W.get({ dates: win1.dates, ohlcv: cut(win1.ohlcv, 0) }) === null;
  process.stdout.write(JSON.stringify(out));
});
"""


def test_warm_history_joins_history_and_window(market):
    dates = pd.bdate_range("2023-01-02", periods=len(market)).strftime("%Y-%m-%d").tolist()
    split = 250
    payload = {"dates": dates, "ohlcv": ohlcv_of(market), "split": split}
    res = subprocess.run([NODE, "-e", WARM_JS, str(ROOT)], input=json.dumps(payload), capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)

    # Daily: history + window is the whole series, and a 200-bar EMA is settled from the first visible bar
    d = out["daily"]
    assert d["offset"] == split and d["n"] == len(market)
    assert d["dates"] == dates
    assert np.allclose(arr(d["close"]), market["close"].to_numpy())
    c = market["close"].to_numpy()
    ema_full = np.full(len(c), np.nan)
    ema_full[199] = c[:200].mean()  # Pine: seeded with the SMA of the first 200 bars
    for i in range(200, len(c)):
        ema_full[i] = c[i] * 2 / 201 + ema_full[i - 1] * 199 / 201
    ema_win = arr(d["ema"])
    assert len(ema_win) == len(market) - split
    assert not np.isnan(ema_win).any()                       # no blank warm-up inside the window
    assert np.isnan(arr(d["emaWindowOnly"])[:199]).all()     # what the window alone used to give
    assert np.allclose(ema_win, ema_full[split:], rtol=1e-9)  # exactly the whole-history EMA

    # Weekly: same weeks as resampling the whole series; only the window's first (possibly partial) week may differ
    w = out["weekly"]
    assert w["dates"] == w["fullDates"]
    assert w["dates"][w["offset"]:] == w["winDates"]
    fc, wc = arr(w["fullClose"]), arr(w["close"])
    assert np.allclose(np.delete(wc, w["offset"]), np.delete(fc, w["offset"]))

    # Replay: nothing after the replay bar is used
    assert out["replay"]["last"] == out["replay"]["repLast"]
    assert out["replay"]["n"] == split + 30
    assert out["none"] is True
