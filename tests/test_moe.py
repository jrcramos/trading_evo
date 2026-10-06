"""Mixture-of-experts analog forecaster: causality (the property that matters most), scoring maths, persistence, ledger scoring."""

import numpy as np
import pandas as pd
import pytest
import torch

from core import forward_ledger as fl
from core import moe_data as md
from core import moe_engine as me
from core import moe_models as mm
from core import moe_pool as mp
from core import moe_views as mv
from core.regime_labels import matlab_volatility


def _have(*assets):
    return all((md.DATA_DIR / f"{a}_1d.csv").exists() for a in assets) and md.CONTEXT_PATH.exists()


needs_data = pytest.mark.skipif(not _have("GOLD", "SP500", "NVDA"), reason="price files / market context not present")


def _sp_rank(sp):
    return pd.Series(md.rolling_rank(matlab_volatility(sp["close"].to_numpy(float))), index=sp.index)


# ---------------------------------------------------------------------------------------------------
# Causality: truncating the history must not change anything computed for earlier bars
# ---------------------------------------------------------------------------------------------------
@needs_data
def test_panel_features_do_not_depend_on_future_bars():
    ctx = md.load_context()
    oh = md.load_ohlcv("GOLD", drop_last=True)
    sp = md.load_ohlcv("SP500", drop_last=True)
    full = md.build_panel("GOLD", oh, ctx, _sp_rank(sp))
    for cut in (1800, len(oh) - 300):
        d = oh.index[cut]
        sp_c = sp[sp.index <= d]
        part = md.build_panel("GOLD", oh.iloc[:cut + 1], ctx[ctx.index <= d], _sp_rank(sp_c))
        for name in ("s", "vol21", "asset_pct", "global_pct", "ind", "ctx_pct", "qfeat"):
            a = np.asarray(getattr(full, name)[:cut + 1], float)
            b = np.asarray(getattr(part, name), float)
            assert np.array_equal(np.isfinite(a), np.isfinite(b)), name
            m = np.isfinite(a)
            assert np.allclose(a[m], b[m], atol=1e-6), f"{name} changed when later bars were removed (cut {cut})"


@needs_data
def test_analog_retrieval_is_causal_and_candidates_have_known_outcomes():
    ctx = md.load_context()
    oh = md.load_ohlcv("GOLD", drop_last=True)
    sp = md.load_ohlcv("SP500", drop_last=True)
    p = md.build_panel("GOLD", oh, ctx, _sp_rank(sp))
    q = mv.eligible_queries(p, lo=int(np.searchsorted(p.dates.values, np.datetime64("2010-01-01"))), stride=400)[:4]
    full = mv.retrieve(p, q)
    ok = full.c_idx >= 0
    assert (full.c_idx[ok] <= (q[:, None] - md.HORIZON).repeat(full.c_idx.shape[1], 1)[ok]).all()      # whole 21-bar outcome known at the query bar
    t = int(q[-1])
    d = oh.index[t]
    pt = md.build_panel("GOLD", oh.iloc[:t + 1], ctx[ctx.index <= d], _sp_rank(sp[sp.index <= d]))
    part = mv.retrieve(pt, np.array([t]))
    assert np.array_equal(part.c_idx[0], full.c_idx[-1])
    assert np.abs(part.pair[0] - full.pair[-1]).max() < 1e-6


@needs_data
def test_pooled_candidates_are_at_least_32_days_older_than_the_query():
    panels = md.build_all(["GOLD", "SP500", "NVDA"])
    lib = mp.build_library(panels)
    rows = np.array([lib.seg["GOLD"][0] + 4000, lib.seg["NVDA"][0] + 5000, lib.seg["SP500"][0] + 20000])
    c = mp.retrieve_pooled(lib, rows)
    ok = c.c_row >= 0
    age = (lib.date[rows][:, None] - lib.date[np.where(ok, c.c_row, 0)]).astype("timedelta64[D]").astype(int)
    assert (age[ok] >= mp.KNOWN_DAYS).all()
    assert ok.sum(1).min() > 30
    # a pair feature never contains the candidate's outcome: the outcome columns differ from every feature column
    assert "fwd" not in " ".join(mp.POOL_PAIR_FEATURES) and "outcome" not in " ".join(mp.POOL_PAIR_FEATURES)


def _gap_library(n=300, gap_after=100, gap_days=40):
    """Two assets on one daily calendar with a gap_days hole after bar gap_after. Rows 80..gap_after are the query's closest analogs and
    are older than KNOWN_DAYS, but their 21-bar outcomes run across the hole and end on/after the query bar gap_after + 1."""
    dates = np.datetime64("2010-01-01") + np.r_[np.arange(gap_after + 1), np.arange(gap_after + 1, n) + gap_days].astype("timedelta64[D]")
    pad = (-n) % md.SEP
    G = 2 * (n + pad)
    out_end = np.full(n + pad, mp.NEVER, "datetime64[D]")
    out_end[:n - md.HORIZON] = dates[md.HORIZON:]                         # by definition: the date of bar t+21
    close = np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.5, np.sqrt(0.75), 0.0, 0.0])
    one = np.zeros((n + pad, 4))
    one[:n] = close[1]
    one[80:gap_after + 1] = close[0]
    one[gap_after + 1] = close[0]                                         # the query itself
    desc = {v: (np.r_[one, one], np.r_[one, one]) for v in mp.VIEWS}
    real = np.r_[np.ones(n, bool), np.zeros(pad, bool)]
    seg = lambda k: np.r_[np.full(n, k, np.int8), np.full(pad, -1, np.int8)]
    f32 = lambda x: np.full(G, x, np.float32)
    lib = mp.Library(["A", "B"], np.r_[seg(0), seg(1)], np.tile(np.r_[np.arange(n), np.full(pad, -1)], 2).astype(np.int32),
                     np.r_[dates, np.full(pad, mp.NEVER), dates, np.full(pad, mp.NEVER)].astype("datetime64[D]"), desc,
                     np.repeat(np.r_[real, real][:, None], 3, 1), np.zeros((G, md.HORIZON), np.float32), f32(1.0), f32(0.5), f32(0.5), f32(0.0),
                     f32(0.0), {"A": (0, n), "B": (n + pad, 2 * n + pad)}, np.r_[out_end, out_end])
    return lib, gap_after + 1


def test_pooled_candidates_outcome_ends_strictly_before_the_query_date_synthetic():
    from dataclasses import replace
    lib, q = _gap_library()
    rows = np.array([q])
    c = mp.retrieve_pooled(lib, rows)
    ok = c.c_row >= 0
    assert ok.sum() > 10
    cj = c.c_row[ok]
    assert (lib.out_end[cj] < lib.date[q]).all(), "a candidate's 21-bar outcome ends on/after its query date"
    assert ((lib.date[q] - lib.date[cj]).astype(int) >= mp.KNOWN_DAYS).all()
    assert set(lib.row_asset[cj]) == {0, 1}                              # both the own-asset and the pooled branch were exercised
    # non-vacuous: with the outcome rule switched off (KNOWN_DAYS only), the closest analogs ARE the leaky rows
    old = mp.retrieve_pooled(replace(lib, out_end=np.full_like(lib.out_end, np.datetime64("1900-01-01"))), rows)
    oj = old.c_row[old.c_row >= 0]
    assert (lib.out_end[oj] >= lib.date[q]).any()



def test_pooled_pair_features_raise_no_numpy_warnings():
    """Padding slots and a missing third view (no global context yet) must not produce log1p / All-NaN warnings."""
    import warnings
    from dataclasses import replace
    lib, q = _gap_library()
    lo, hi = lib.seg["B"]
    shift = np.timedelta64(3 * 365, "D")                                  # asset B lives 3 years before asset A: B's padding slots point at A's row 0
    date, out_end = lib.date.copy(), lib.out_end.copy()
    date[lo:hi] -= shift
    out_end[lo:hi] = np.where(out_end[lo:hi] < mp.NEVER, out_end[lo:hi] - shift, mp.NEVER)
    valid = lib.valid.copy()
    valid[:, 2] = False                                                   # third view missing everywhere
    lib = replace(lib, date=date, out_end=out_end, valid=valid)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        c = mp.retrieve_pooled(lib, np.array([lo + q]))
    ok = c.c_row >= 0
    assert 0 < ok.sum() < c.c_row.shape[1]                                # some padding slots exist
    assert np.isfinite(c.pair).all()
    assert (c.pair[~ok] == 0).all()

@needs_data
def test_pooled_candidates_outcome_ends_strictly_before_the_query_date():
    from dataclasses import replace
    panels = md.build_all(["GOLD", "SP500", "NVDA"])
    lib = mp.build_library(panels)
    for a, p in panels.items():                                           # out_end is the date of the row's own bar t+21
        lo, hi = lib.seg[a]
        dd = p.dates.values.astype("datetime64[D]")
        assert (lib.out_end[lo:hi - md.HORIZON] == dd[md.HORIZON:]).all() and (lib.out_end[hi - md.HORIZON:hi] == mp.NEVER).all()
        assert (lib.out_end[lo:hi][np.isfinite(lib.zpath[lo:hi, -1])] < mp.NEVER).all()
    # queries where the 32-day rule alone admits rows whose outcome is unfinished: right after each long 21-bar span (data gaps, holidays)
    real = lib.row_asset >= 0
    span = (lib.out_end - lib.date).astype("timedelta64[D]").astype(int)
    rows = []
    for ai in range(len(lib.assets)):
        g = np.where(real & (lib.row_asset == ai) & (lib.out_end < mp.NEVER) & (span > mp.KNOWN_DAYS) & lib.valid.all(1))[0]
        for gi in g[np.linspace(0, len(g) - 1, 8).astype(int)]:
            lo, hi = lib.seg[lib.assets[ai]]
            q = lo + int(np.searchsorted(lib.date[lo:hi], lib.date[gi] + np.timedelta64(mp.KNOWN_DAYS, "D")))
            if q < hi and lib.date[q] <= lib.out_end[gi]:
                rows.append(q)
    rows = np.unique(rows)
    assert len(rows) >= 12
    leaky_eligible = (lib.date[None, :] <= lib.date[rows][:, None] - np.timedelta64(mp.KNOWN_DAYS, "D")) & (lib.out_end[None, :] >= lib.date[rows][:, None])
    assert leaky_eligible.any(1).all()                                    # every chosen query really has leaky rows inside the 32-day rule
    c = mp.retrieve_pooled(lib, rows)
    ok = c.c_row >= 0
    cj = np.where(ok, c.c_row, 0)
    assert ok.sum(1).min() > 30
    assert (lib.out_end[cj][ok] < np.broadcast_to(lib.date[rows][:, None], ok.shape)[ok]).all(), "a candidate's outcome ends on/after its query date"
    # non-vacuous: the 32-day rule alone picks at least one such candidate on these queries
    old = mp.retrieve_pooled(replace(lib, out_end=np.full_like(lib.out_end, np.datetime64("1900-01-01"))), rows)
    ok0 = old.c_row >= 0
    late = lib.out_end[np.where(ok0, old.c_row, 0)] >= lib.date[rows][:, None]
    assert (late & ok0).any()
    # the dataset carries each query row's own outcome end date (used to embargo training rows)
    from core.moe_dataset import _assemble
    a_idx = np.array([md.ASSETS.index(lib.assets[k]) for k in lib.row_asset[rows[:3]]])
    ds = _assemble(panels, lib, a_idx, lib.row_bar[rows[:3]])
    assert (ds.y_end == lib.out_end[rows[:3]]).all()


def test_training_rows_need_their_outcome_finished_before_the_test_year():
    from types import SimpleNamespace
    from core import moe_train as mt
    d = lambda s: np.datetime64(s)
    ds = SimpleNamespace(date=np.array([d("2018-11-20"), d("2018-11-28"), d("2018-11-29"), d("2018-12-15")]),
                         y_end=np.array([d("2018-12-20"), d("2018-12-31"), d("2019-01-02"), mp.NEVER]),
                         known=np.array([True, True, True, False]))
    start = d("2019-01-01")
    # the 32-day embargo alone admits the 2018-11-29 row although its outcome ends inside 2019 (market closed 2018-12-05)
    assert ((ds.date < start - mt.EMBARGO) & ds.known).tolist() == [True, True, True, False]
    assert mt.finished_before(ds, start).tolist() == [True, True, False, False]
    del ds.y_end                                                          # an old dataset without end dates falls back to the embargo
    assert mt.finished_before(ds, start).tolist() == [True, True, True, False]


def test_closed_bar_rule_drops_a_bar_dated_today_or_a_thin_snapshot():
    idx = pd.date_range("2026-01-01", periods=40, freq="D")
    df = pd.DataFrame({"close": 100.0, "volume": 1000.0}, index=idx)
    assert md._is_forming(df, "GOLD", now=pd.Timestamp("2026-02-09 12:00", tz="UTC"))          # newest bar is dated today (2026-02-09)
    assert not md._is_forming(df, "GOLD", now=pd.Timestamp("2026-02-12", tz="UTC"))
    thin = df.copy()
    thin.iloc[-1, thin.columns.get_loc("volume")] = 100.0                                    # 10% of the recent median: an unfinished snapshot
    assert md._is_forming(thin, "GOLD", now=pd.Timestamp("2026-02-12", tz="UTC"))
    assert md._is_forming(thin, "SP500", now=pd.Timestamp("2026-02-12", tz="UTC"))            # MATLAB applies the same test to every asset


# ---------------------------------------------------------------------------------------------------
# Scoring maths
# ---------------------------------------------------------------------------------------------------
def test_weighted_quantiles_follow_the_apps_percentile_rule():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(3, 7, 4)).astype(np.float32)
    W = rng.random((3, 7)).astype(np.float32)
    q = mm.weighted_quantiles(torch.tensor(Z), torch.tensor(W), torch.tensor(mm.TAUS)).numpy()

    def app(y, w, p):                                      # matlab_engine/future_forecast_knn.m weighted_prctile
        o = np.argsort(y)
        c = np.cumsum(w[o])
        c = np.r_[0.0, c / c[-1]]
        return np.interp(p, c, np.r_[y[o][0], y[o]])

    for i in range(3):
        for h in range(4):
            for k in range(len(mm.TAUS)):
                assert abs(q[i, h, k] - app(Z[i, :, h], W[i], mm.TAUS[k])) < 1e-5


def test_crps_of_a_weighted_sample_matches_brute_force():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(2, 6, 4)).astype(np.float32)
    w = rng.random((2, 6)).astype(np.float32)
    w = w / w.sum(1, keepdims=True)
    y = rng.normal(size=(2, 4)).astype(np.float32)
    c = mm.crps_weighted(torch.tensor(Z), torch.tensor(w), torch.tensor(y)).numpy()
    for i in range(2):
        for h in range(4):
            z, ww = Z[i, :, h], w[i]
            ref = (ww * abs(z - y[i, h])).sum() - 0.5 * (ww[:, None] * ww[None, :] * abs(z[:, None] - z[None, :])).sum()
            assert abs(c[i, h] - ref) < 1e-5


def test_neural_experts_emit_monotone_curves_and_start_at_the_base_curve():
    net = mm.QuantileNet(10)
    out = net(torch.randn(5, 10))
    assert bool((out[:, :, 1:] >= out[:, :, :-1]).all())
    base = np.sort(np.random.default_rng(2).normal(size=(mm.NH, mm.NT)), axis=1).astype(np.float32)
    sn = mm.ScaleNet(6, base)
    sn.eval()
    assert np.allclose(sn(torch.randn(3, 6)).detach().numpy(), np.broadcast_to(base, (3, mm.NH, mm.NT)), atol=1e-5)     # zero head = the base curve


def test_har_vol_scales_with_predicted_volatility_and_round_trips():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(2000, 4))
    rv = np.exp(0.5 * X[:, 0] + rng.normal(0, 0.1, 2000))
    y = (rng.normal(size=(2000, 4)) * rv[:, None]) * np.array([2.0, 3.0, 4.0, 4.6])
    m = mm.HarVol().fit(X, rv, y)
    lo, hi = m.predict(np.array([[-2.0, 0, 0, 0]]))[0], m.predict(np.array([[2.0, 0, 0, 0]]))[0]
    assert (hi[:, -1] - hi[:, 0] > lo[:, -1] - lo[:, 0]).all()                       # wider band when the volatility feature is high
    m2 = mm.HarVol.from_state(m.state())
    assert np.allclose(m.predict(X[:5]), m2.predict(X[:5]), atol=1e-6)


def test_gate_starts_uniform_and_mixture_is_a_convex_combination():
    gate = mm.Gate(8, 5).to(mm.DEV)
    g = mm.gate_weights(gate, np.zeros((3, 8), dtype=np.float32))
    assert np.allclose(g, 0.2)
    rng = np.random.default_rng(4)
    EQ = np.sort(rng.normal(size=(50, 5, 4, mm.NT)), axis=3).astype(np.float32)
    y = rng.normal(size=(50, 4)).astype(np.float32)
    fitted = mm.fit_gate(rng.normal(size=(50, 8)).astype(np.float32), EQ, y, steps=30)
    w = mm.gate_weights(fitted, rng.normal(size=(10, 8)).astype(np.float32))
    assert np.allclose(w.sum(1), 1.0, atol=1e-5) and (w >= 0).all()


def test_trust_net_prefers_the_informative_candidate():
    """Candidates carry an outcome; feature 0 marks the one whose outcome equals the truth. The network must learn to weight it."""
    rng = np.random.default_rng(5)
    Q, C = 600, 8
    truth = rng.normal(size=Q).astype(np.float32)
    Zc = rng.normal(size=(Q, C, 4)).astype(np.float32) * 2
    best = rng.integers(0, C, Q)
    Zc[np.arange(Q), best, :] = truth[:, None]
    pair = np.zeros((Q, C, 3), dtype=np.float32)
    pair[np.arange(Q), best, 0] = 1.0
    pair[:, :, 1] = rng.normal(size=(Q, C))
    qry = np.zeros((Q, 2), dtype=np.float32)
    mask = np.ones((Q, C), bool)
    net, _ = mm.fit_trust(pair, qry, mask, Zc, np.repeat(truth[:, None], 4, 1), epochs=25, lr=1e-2, batch=64)
    w = mm.trust_weights(net, pair, qry, mask)
    assert w[np.arange(Q), best].mean() > 0.5                                         # far above the uniform 1/8


# ---------------------------------------------------------------------------------------------------
# Live-reading helpers and persistence
# ---------------------------------------------------------------------------------------------------
def test_path_quantiles_are_ordered_anchored_and_grow_with_time():
    base = np.sort(np.random.default_rng(6).normal(size=(4, mm.NT)), axis=1) * np.sqrt(np.array(md.H_GRID))[:, None]
    z = me.path_quantiles(base)
    assert z.shape == (5, md.HORIZON)
    assert (np.diff(z, axis=0) >= -1e-9).all()                                        # p5 <= p25 <= p50 <= p75 <= p95 at every bar
    assert (z[4] - z[0])[-1] > (z[4] - z[0])[0]                                       # the band widens
    for k, ti in enumerate(me.BAND_TAUS.values()):
        assert np.allclose(z[k][[4, 9, 14, 20]], base[:, ti], atol=1e-9)             # passes exactly through the horizon anchors


def test_prob_up_is_bounded_and_monotone_in_the_median():
    from scipy.stats import norm
    curve = norm.ppf(np.linspace(0.05, 0.95, 19))
    assert abs(me.prob_up(curve) - 0.5) < 0.02
    assert me.prob_up(curve + 1.0) > me.prob_up(curve) > me.prob_up(curve - 1.0)
    assert 0.0 < me.prob_up(curve + 50.0) <= 0.95


def test_regime_names_follow_the_matlab_terciles():
    assert [me.regime_name(x) for x in (0.1, 0.5, 0.9)] == ["LOW", "MEDIUM", "HIGH"]
    assert me.regime_name(None) == "n/a"


def test_moe_bundle_round_trips_through_disk(tmp_path):
    from core import moe_train as mt
    b = mt.Bundle(n_rows=10)
    b.sp, b.sq, b.sh = (mm.Standardizer().fit(np.random.default_rng(i).normal(size=(30, k))) for i, k in ((0, len(mp.POOL_PAIR_FEATURES)), (1, 5), (2, len(mt.HAR_COLS))))
    b.trust = {"g": [mm.TrustNet(len(mp.POOL_PAIR_FEATURES), 5)]}
    base = np.sort(np.random.default_rng(7).normal(size=(mm.NH, mm.NT)), axis=1).astype(np.float32)
    b.scale = {"g": [mm.ScaleNet(len(mt.HAR_COLS), base)]}
    b.b_curve = {"g": base}
    b.b_asset = {0: base}
    b.har = {"g": mm.HarVol().fit(np.random.default_rng(8).normal(size=(200, 3)), np.exp(np.random.default_rng(9).normal(0, 0.1, 200)),
                                  np.random.default_rng(10).normal(size=(200, 4)))}
    gate = mm.Gate(8, 3)
    moe = mt.MoEBundle(b, gate, ["T_g", "N_g", "V_g"], {"trained_through": "2026-01-01", "assets": list(md.ASSETS)})
    mt.save_moe(moe, tmp_path)
    back = mt.load_moe(tmp_path)
    assert back is not None and back.gate_experts == ["T_g", "N_g", "V_g"] and back.meta["trained_through"] == "2026-01-01"
    x = torch.randn(4, len(mt.HAR_COLS)).to(mm.DEV)
    assert torch.allclose(moe.bundle.scale["g"][0].to(mm.DEV)(x), back.bundle.scale["g"][0](x), atol=1e-6)
    p = torch.randn(2, 6, len(mp.POOL_PAIR_FEATURES)).to(mm.DEV)
    q = torch.randn(2, 5).to(mm.DEV)
    mask = torch.ones(2, 6, dtype=torch.bool).to(mm.DEV)
    assert torch.allclose(moe.bundle.trust["g"][0].to(mm.DEV)(p, q, mask), back.bundle.trust["g"][0](p, q, mask), atol=1e-6)


def test_moe_trained_on_another_asset_list_is_refused_not_misindexed(tmp_path):
    import json
    from core import moe_train as mt
    b = mt.Bundle(n_rows=1)
    mt.save_moe(mt.MoEBundle(b, mm.Gate(8, 1), ["V_g"], {"trained_through": "2026-01-01", "assets": list(md.ASSETS)}), tmp_path)
    assert mt.load_moe(tmp_path) is not None
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    for assets in (None, mt.LEGACY_ASSETS, list(md.ASSETS) + ["XYZ"]):         # None: a model saved before the asset list was recorded
        if assets is None:
            meta["meta"].pop("assets", None)
        else:
            meta["meta"]["assets"] = assets
        (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ValueError, match="retrain"):
            mt.load_moe(tmp_path)
    assert me.MoEEngine(tmp_path)._load() is False                           # the app falls back to the KNN band


def test_engine_is_absent_without_trained_models(tmp_path):
    eng = me.MoEEngine(tmp_path)
    assert not eng.available()
    assert eng.report() == {} or isinstance(eng.report(), dict)


# ---------------------------------------------------------------------------------------------------
# Forward ledger: the band scorecard
# ---------------------------------------------------------------------------------------------------
def test_ledger_scores_coverage_and_pinball_of_both_bands():
    df = pd.DataFrame({f"{s}_{lv}_pct": [v] for s, vals in (("moe", [-10, -4, 1, 6, 14]), ("knn", [-3, -1, 2, 5, 9])) for lv, v in zip(fl.RANGE_LEVELS, vals)})
    for c in ("moe_in90", "moe_in50", "moe_pinball", "knn_in90", "knn_in50", "knn_pinball"):
        df[c] = np.nan
    fl._score_ranges(df, 0, 12.0)
    assert df.at[0, "moe_in90"] == 1.0 and df.at[0, "knn_in90"] == 0.0
    assert df.at[0, "moe_in50"] == 0.0 and df.at[0, "knn_in50"] == 0.0
    assert df.at[0, "moe_pinball"] < df.at[0, "knn_pinball"]
    res = df.assign(resolved=1)
    card = fl.range_scorecard(res)
    assert card["moe"]["coverage90_pct"] == 100.0 and card["verdict"].startswith("withheld")
    assert card["pinball_gain_vs_knn_pct"] > 0


def test_ledger_logs_the_range_columns_without_overwriting(tmp_path):
    ctx = {"p_up_context": 0.6, "favorable_threshold": 0.62, "context": "NEUTRAL", "tier": "NONE", "trained_through": "2026-09-01"}
    path = tmp_path / "led.csv"
    closes = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0.001, 0.01, 60))), index=pd.date_range("2026-01-01", periods=60, freq="D"))
    import core.forward_ledger as L
    orig = L.load_closes
    L.load_closes = lambda aid: closes
    try:
        extras = {"moe_p05_pct": -9.0, "moe_p25_pct": -3.0, "moe_p50_pct": 1.0, "moe_p75_pct": 5.0, "moe_p95_pct": 10.0, "moe_trained_through": "2026-09-10"}
        assert L.record("GOLD", ctx, 1, True, path=path, extras=extras)
        assert not L.record("GOLD", ctx, 1, True, path=path, extras={**extras, "moe_p05_pct": -50.0})
        row = L._load(path).iloc[0]
        assert row["moe_p05_pct"] == -9.0 and row["moe_trained_through"] == "2026-09-10"
    finally:
        L.load_closes = orig


# ---------------------------------------------------------------------------------------------------
# The range feeds the card: override file, closed-bar tag, the pipeline's view of the KNN band
# ---------------------------------------------------------------------------------------------------
class _FakeEngine:
    def __init__(self, readings, available=True):
        self._r, self._a = readings, available

    def available(self):
        return self._a

    def readings(self):
        return self._r


def _reading():
    base = np.linspace(100.0, 101.0, md.HORIZON)
    return {"GOLD": {"as_of": "2026-10-01", "anchor_price": 100.0, "horizon_bars": md.HORIZON, "trained_through": "2026-09-10",
                     "bands": {"p5": (base * 0.9).tolist(), "p25": (base * 0.97).tolist(), "p50": base.tolist(), "p75": (base * 1.03).tolist(),
                               "p95": (base * 1.1).tolist()}, "terminal_pct": {"p5": -10.0, "p50": 1.0, "p95": 10.0}}}


def test_range_override_is_written_for_matlab_and_removed_when_not_wanted(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(md, "DATA_DIR", tmp_path)
    monkeypatch.setattr(me, "get_engine", lambda: _FakeEngine(_reading()))
    path = me.write_range_override("gold")
    assert path == tmp_path / "GOLD_range_override.json"
    o = json.loads(path.read_text())
    assert o["asset"] == "GOLD" and o["as_of"] == "2026-10-01" and o["anchor_price"] == 100.0 and o["source"] == "moe"
    for k in ("p5", "p25", "p75", "p95"):
        assert len(o[k]) == md.HORIZON
    assert all(a <= b <= c <= d for a, b, c, d in zip(o["p5"], o["p25"], o["p75"], o["p95"]))      # what apply_range_override.m insists on
    assert me.write_range_override("GOLD", enabled=False) is None and not path.exists()             # switched off: a stale file must not survive
    me.write_range_override("GOLD")
    assert path.exists()
    monkeypatch.setattr(me, "get_engine", lambda: _FakeEngine({}, available=False))               # models missing: the KNN band stays
    assert me.write_range_override("GOLD") is None and not path.exists()
    monkeypatch.setattr(me, "get_engine", lambda: _FakeEngine(_reading()))
    assert me.write_range_override("NVDA") is None                                                  # no reading for the asset


def test_closed_bar_tag_ignores_the_forming_bar_and_live_price_rewrites(tmp_path, monkeypatch):
    monkeypatch.setattr(md, "DATA_DIR", tmp_path)
    me._STAT_MEMO.clear()
    today = pd.Timestamp.now(tz="UTC").tz_convert(None).normalize()
    idx = pd.date_range(end=today, periods=40, freq="D")
    df = pd.DataFrame({"Date": [f"{d.date()} 00:00:00+00:00" for d in idx], "Open": 10.0, "High": 11.0, "Low": 9.0, "Close": np.linspace(10, 12, 40), "Volume": 1000.0})
    df.to_csv(tmp_path / "GOLD_1d.csv", index=False)
    tag1 = me._closed_bar_tag("GOLD")
    assert tag1.startswith(str((today - pd.Timedelta(days=1)).date()))                              # today's bar is still forming
    df.loc[len(df) - 1, "Close"] = 99.0                                                              # the live price moves: the closed-bar tag must not
    df.to_csv(tmp_path / "GOLD_1d.csv", index=False)
    assert me._closed_bar_tag("GOLD") == tag1


def test_pipeline_reads_the_knn_band_from_knn_predicted_when_the_range_is_replaced():
    from core.pipeline import OmniKNNPipeline
    base = [100.0 + i * 0.1 for i in range(21)]
    s = {"anchor_price": 100.0, "entry_price": 100.5, "range_source": "moe",
         "predicted_p5": [90.0] * 21, "predicted_p25": [95.0] * 21, "predicted_p50": base, "predicted_p75": [105.0] * 21, "predicted_p95": [110.0] * 21,
         "knn_predicted_p5": [98.0] * 21, "knn_predicted_p25": [99.0] * 21, "knn_predicted_p75": [103.0] * 21, "knn_predicted_p95": [106.0] * 21}
    b = OmniKNNPipeline._knn_band_pct(s)
    assert b["p5_pct"] == -2.0 and b["p95_pct"] == 6.0 and b["p50_pct"] == round((base[-1] / 100 - 1) * 100, 2)      # the KNN's, not the replaced band
    legacy = {"anchor_price": 100.0, "predicted_p5": [97.0], "predicted_p25": [98.0], "predicted_p50": [101.0], "predicted_p75": [103.0], "predicted_p95": [108.0]}
    assert OmniKNNPipeline._knn_band_pct(legacy)["p95_pct"] == 8.0                                                 # older signals have only the KNN band
    assert OmniKNNPipeline._knn_band_pct({**legacy, "range_source": "moe"}) is None                                 # replaced and the KNN band not kept: unknown, not wrong


# ---------------------------------------------------------------------------------------------------
# The prediction API (/api/v1/predict) uses the same range for today's prediction, and only for it
# ---------------------------------------------------------------------------------------------------
def test_range_for_prediction_serves_today_only_and_in_percent_from_the_close(monkeypatch):
    monkeypatch.setattr(me, "get_engine", lambda: _FakeEngine(_reading()))
    rng, note = me.range_for_prediction("GOLD", "2026-10-01", close=100.0)
    assert rng["source"] == "moe" and rng["anchor_date"] == "2026-10-01"
    assert abs(rng["p5"] - (101.0 * 0.9 / 100.0 - 1) * 100) < 1e-3                              # the last point of the p5 path, in % from the close
    assert rng["p5"] < rng["p25"] < rng["p50"] < rng["p75"] < rng["p95"]
    live, _ = me.range_for_prediction("GOLD", "2026-10-02", close=101.0)                       # the still-forming bar after the newest closed one
    assert live is not None and abs(live["p95"] - (101.0 * 1.1 / 101.0 - 1) * 100) < 1e-3     # re-expressed from the live close
    past, why = me.range_for_prediction("GOLD", "2024-03-15", close=90.0)
    assert past is None and "in-sample" in why
    other, why = me.range_for_prediction("GOLD", "2026-10-01", close=100.0, forecast_len=10)
    assert other is None and "21 bars" in why
    none, why = me.range_for_prediction("NVDA", "2026-10-01", close=100.0)
    assert none is None
    monkeypatch.setattr(me, "get_engine", lambda: _FakeEngine({}, available=False))
    none, why = me.range_for_prediction("GOLD", "2026-10-01", close=100.0)
    assert none is None and "not trained" in why


def test_prediction_api_replaces_the_quartiles_for_today_and_keeps_the_analog_ones(monkeypatch):
    from core.analog_engine import AnalogEngine
    eng = AnalogEngine()
    monkeypatch.setattr(me, "get_engine", lambda: _FakeEngine(_reading()))
    r = {"close": 100.0, "predicted_p25_return": -2.0, "predicted_p75_return": 3.0, "predicted_median_return": 0.5}
    eng._apply_range_engine(r, "GOLD", "2026-10-01", 21, include_trajectories=True)
    assert r["range_source"] == "moe" and r["analog_p25_return"] == -2.0 and r["analog_p75_return"] == 3.0
    assert r["predicted_p25_return"] != -2.0 and r["predicted_p5_return"] < r["predicted_p25_return"] < r["predicted_p75_return"] < r["predicted_p95_return"]
    assert r["predicted_median_return"] == 0.5                                                  # the analogs keep the direction
    assert len(r["range"]["prices"]["p5"]) == md.HORIZON
    past = {"close": 100.0, "predicted_p25_return": -2.0, "predicted_p75_return": 3.0}
    eng._apply_range_engine(past, "GOLD", "2024-03-15", 21, include_trajectories=False)
    assert past["range_source"] == "analogs" and past["predicted_p25_return"] == -2.0 and past["predicted_p5_return"] is None and "in-sample" in past["range_note"]


def test_report_block_is_plain_json_with_float32_curves():
    import json
    from core import moe_eval as ev
    rng = np.random.default_rng(3)
    curves = [np.sort(rng.normal(size=(60, 4, 19)), -1).astype(np.float32) for _ in range(3)]
    y = rng.normal(size=(60, 4)).astype(np.float32)
    json.dumps(ev._block(*curves, y))                                     # numpy 2 keeps float32 through round(): must be cast


def test_oos_curves_reload_aligned_by_asset_and_date(tmp_path):
    from types import SimpleNamespace
    from core import moe_train as mt
    from core.moe_dataset import EXPERTS
    dates = np.array(["2020-01-02", "2020-01-03", "2020-01-02"], dtype="datetime64[D]")
    ds = SimpleNamespace(n=3, asset_id=np.array([0, 0, 1], np.int8), date=dates)
    EQ = np.arange(3 * len(EXPERTS) * 2, dtype=np.float32).reshape(3, len(EXPERTS), 2)
    mt.save_oos(ds, EQ, tmp_path / "oos.npz")
    later = SimpleNamespace(n=4, asset_id=np.array([1, 0, 0, 2], np.int8),     # reordered, plus a row the saved run did not have
                            date=np.array(["2020-01-02", "2020-01-03", "2020-01-02", "2020-01-02"], dtype="datetime64[D]"))
    got = mt.load_oos(later, tmp_path / "oos.npz")
    assert np.array_equal(got[0], EQ[2]) and np.array_equal(got[1], EQ[1]) and np.array_equal(got[2], EQ[0])
    assert np.isnan(got[3]).all()
