# Research script (2026-10-05, idea 17): do the analogs' forward 21-bar paths carry TIMING information (when the moves inside the window
# happen), better than analogs drawn at random dates? Gate for any scalp network (PINN or other) built on the analogs.
# Preregistration: RESULTS.md, "Idea 17" (+ AMENDMENTS 1-2: new asset WTOIL). Read-only on shipped code / data.
# Stages: dev (2008-2015, bug checks), confirm (2016-2026, ONCE), new (WTOIL supplementary block, ONCE).
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import exo_common as ec
from exo_common import md, mm, mp, EXWORK, KNOWN_DAYS
from walk_forward import Data, WORK as MOE_WORK

K = 20
N_NULL = 20
H = 21
RT_COST = 2 * (0.05 + 0.03)                     # % round trip (fee + slippage per side, core/trade_costs.py defaults)
FUNDING = {"BTC": 0.03, "ETH": 0.03, "MSTR": 0.02, "NVDA": 0.02, "GOOGL": 0.02, "BRK_B": 0.02, "SP500": 0.02,
           "GOLD": 0.02, "WTOIL": 0.02, "JPY_USD": 0.01}
SNAP17 = EXWORK / "data17"
HH = np.arange(1, H, dtype=np.float64) / H     # bridge weights h/21, h = 1..20


# ======================================================================================================
# Statistics
# ======================================================================================================
def bridge(X):
    """[Q, 21] cumulative path -> [Q, 20] path minus the straight line to its own terminal value (shape inside the window only)."""
    return X[:, :H - 1] - HH[None, :] * X[:, [H - 1]]


def rowcorr(A, B):
    a = A - A.mean(1, keepdims=True); b = B - B.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return np.where(den > 1e-12, (a * b).sum(1) / np.maximum(den, 1e-12), np.nan)


_A, _B = np.triu_indices(H + 1, 1)             # all segments 0 <= a < b <= 21


def best_segment(C):
    """Consensus [Q, 21] -> (a, b, side): the single largest long (c_b - c_a) or short (c_a - c_b) move of the path with c_0 = 0."""
    P = np.concatenate([np.zeros((len(C), 1)), C], 1)
    D = P[:, _B] - P[:, _A]                    # [Q, n_seg]
    il, ishort = D.argmax(1), D.argmin(1)
    up, dn = D[np.arange(len(C)), il], -D[np.arange(len(C)), ishort]
    long_ = up >= dn
    seg = np.where(long_, il, ishort)
    return _A[seg], _B[seg], np.where(long_, 1, -1)


def trade(a, b, side, lc, days, fund):
    """Realised % net of costs. lc [Q, 22] log closes of bars t..t+21, days [Q, 22] calendar day numbers, fund [Q] %/day for longs."""
    i = np.arange(len(a))
    gross = 100.0 * side * (lc[i, b] - lc[i, a])
    held = (days[i, b] - days[i, a]).astype(np.float64)
    return gross - RT_COST - np.where(side > 0, fund * held, 0.0), gross


def block_boot(vals, dates, n=1000, block=21, seed=0):
    ok = np.isfinite(vals)
    v, dd = vals[ok], dates[ok]
    bid = dd.astype("datetime64[D]").astype(np.int64) // block
    ub, inv = np.unique(bid, return_inverse=True)
    s, c = np.bincount(inv, v, len(ub)), np.bincount(inv, minlength=len(ub)).astype(float)
    rng = np.random.default_rng(seed)
    M = rng.multinomial(len(ub), np.full(len(ub), 1.0 / len(ub)), size=n)
    m = (M @ s) / (M @ c)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def turn_err(C, Y):
    return (np.abs(C.argmax(1) - Y.argmax(1)) + np.abs(C.argmin(1) - Y.argmin(1))) / 2.0


def non_overlap(asset, t):
    keep = np.zeros(len(t), bool)
    for a in np.unique(asset):
        idx = np.where(asset == a)[0]
        idx = idx[np.argsort(t[idx])]
        last = -10 ** 9
        for i in idx:
            if t[i] >= last + H:
                keep[i] = True; last = t[i]
    return keep


# ======================================================================================================
# Core analysis on a set of rows
# ======================================================================================================
def analyse(R, halves, asset_names, label):
    """R: dict with asset (names), t, date, Y [Q,21], C_APP [Q,21], C_null [N_NULL,Q,21], extra {name: C}, lc [Q,22], days [Q,22], fund [Q]."""
    Yb = bridge(R["Y"])
    out = {"n": int(len(R["t"]))}
    rN = np.stack([rowcorr(bridge(Cn), Yb) for Cn in R["C_null"]])          # [N_NULL, Q]
    netN = []
    for Cn in R["C_null"]:
        a, b, sd = best_segment(Cn)
        netN.append(trade(a, b, sd, R["lc"], R["days"], R["fund"])[0])
    netN = np.stack(netN)
    tN = np.stack([turn_err(Cn, R["Y"]) for Cn in R["C_null"]]).mean(0)
    sets = {"APP": R["C_APP"], **R["extra"], "LEAK": R["C_APP"] + 0.3 * R["Y"]}
    nov = non_overlap(R["asset"], R["t"])
    for name, C in sets.items():
        r = rowcorr(bridge(C), Yb)
        dT1 = r - np.nanmean(rN, 0)
        a, b, sd = best_segment(C)
        net, gross = trade(a, b, sd, R["lc"], R["days"], R["fund"])
        dT2 = net - netN.mean(0)
        S_null = np.nanmean(rN, 1)
        NET_null = netN.mean(1)
        res = {
            "T1": {"S": float(np.nanmean(r)), "S_null_mean": float(S_null.mean()), "S_null_p95": float(np.percentile(S_null, 95)),
                   "effect": float(np.nanmean(dT1)), "ci": block_boot(dT1, R["date"]),
                   "halves": {h: float(np.nanmean(dT1[(R["year"] >= lo) & (R["year"] <= hi)])) for h, (lo, hi) in halves.items()},
                   "assets": {an: float(np.nanmean(dT1[R["asset"] == an])) for an in asset_names}},
            "T2": {"net": float(net.mean()), "gross": float(gross.mean()), "net_null_mean": float(NET_null.mean()),
                   "net_null_p95": float(np.percentile(NET_null, 95)), "effect": float(dT2.mean()), "ci": block_boot(dT2, R["date"]),
                   "halves": {h: float(dT2[(R["year"] >= lo) & (R["year"] <= hi)].mean()) for h, (lo, hi) in halves.items()},
                   "assets": {an: float(dT2[R["asset"] == an].mean()) for an in asset_names},
                   "assets_net": {an: float(net[R["asset"] == an].mean()) for an in asset_names},
                   "hit_rate": float((net > 0).mean()), "share_long": float((sd > 0).mean()),
                   "net_long": float(net[sd > 0].mean()) if (sd > 0).any() else None,
                   "net_short": float(net[sd < 0].mean()) if (sd < 0).any() else None,
                   "mean_bars_held": float((b - a).mean()),
                   "nonoverlap": {"n": int(nov.sum()), "net": float(net[nov].mean()), "net_null": float(netN[:, nov].mean()),
                                  "effect": float(dT2[nov].mean())}},
            "turn_err_bars": {"model": float(turn_err(C, R["Y"]).mean()), "null": float(tN.mean())},
        }
        out[name] = res
    out["verdict"] = verdict(out["APP"], len(asset_names), label)
    out["leak_flagged"] = bool(out["LEAK"]["T1"]["effect"] >= 0.05 and out["LEAK"]["T2"]["effect"] >= 0.10)
    return out


def verdict(res, n_assets, label):
    need = 6 if n_assets == 9 else n_assets
    t1, t2 = res["T1"], res["T2"]
    c1 = {"effect>=0.02": t1["effect"] >= 0.02, "ci>0": t1["ci"][0] > 0, "halves>0": all(v > 0 for v in t1["halves"].values()),
          f"assets>0 >= {need}": sum(v > 0 for v in t1["assets"].values()) >= need, "S>null_p95": t1["S"] > t1["S_null_p95"]}
    c2 = {"effect>=0.10%": t2["effect"] >= 0.10, "ci>0": t2["ci"][0] > 0, "halves>0": all(v > 0 for v in t2["halves"].values()),
          f"assets>0 >= {need}": sum(v > 0 for v in t2["assets"].values()) >= need,
          "net>null_p95": t2["net"] > t2["net_null_p95"], "net>0": t2["net"] > 0}
    return {"T1": c1, "T1_pass": all(c1.values()), "T2": c2, "T2_pass": all(c2.values())}


# ======================================================================================================
# Nine-asset frozen dataset
# ======================================================================================================
def nine_asset_rows(years, seed_base=0):
    d = Data(MOE_WORK / "ds_pool.npz")
    panels = ec.build_panels()
    print("check_panels (rel s / feat / z21 worst):", ec.check_panels(d, panels), flush=True)
    m = d.known & np.isin(d.year, years)
    for a_i, a in enumerate(md.ASSETS):                                    # rows whose stored outcome differs from the snapshot (a partial final bar)
        s_ = np.where(m & (d.asset_id == a_i))[0]
        bad = np.nanmax(np.abs(panels[a].zpath[d.t_idx[s_]] - d.ypath[s_]), 1) > 1e-3
        if bad.any():
            print(f"  {a}: dropped {bad.sum()} row(s) whose stored outcome differs from the snapshot: {d.date[s_][bad]}", flush=True)
            m[s_[bad]] = False
    idx = np.where(m)[0]
    aid, t, date = d.asset_id[idx], d.t_idx[idx].astype(np.int64), d.date[idx]
    cmask = d.cmask[idx].copy()
    cidx = d.c_idx[idx]
    lib = mp.build_library(panels)                                         # c_idx are pooled-library rows; map them to panel bars
    assert list(lib.assets) == list(md.ASSETS)
    cj = np.maximum(cidx, 0)
    # The research library was built when some panels (e.g. MSTR) had a different length, so its row offsets per asset differ from a
    # rebuilt library. Recover each asset's offset by exact path identity on a sample, then assert identity on every used candidate below.
    Zall = d.Zp[idx]
    cbar = np.full(cidx.shape, -1, np.int64)
    for a_i, a in enumerate(md.ASSETS):
        s_ = cmask & (d.c_asset[idx] == a_i)
        if not s_.any():
            continue
        rows = cidx[s_].astype(np.int64); zs = Zall[s_].astype(np.float32)
        smp = np.random.default_rng(0).choice(len(rows), min(300, len(rows)), replace=False)
        zp = panels[a].zpath.astype(np.float32)
        base = lib.seg[a][0]
        hits = []
        for delta in range(-400, 401):
            b = rows[smp] - base - delta
            if b.min() < 0 or b.max() >= len(zp):
                continue
            if np.nanmax(np.abs(zp[b] - zs[smp])) < 0.01:
                hits.append(delta)
        assert len(hits) == 1, f"{a}: offset not identified ({hits[:5]})"
        cbar[s_] = rows - base - hits[0]
        if hits[0]:
            print(f"  {a}: research library offset {hits[0]:+d} rows vs rebuilt", flush=True)
    # Process note (before any statistic): the shipped 32-calendar-day rule lets a few candidates whose 21 bars span > 32 days
    # (data gaps: GOLD / GOOGL / MSTR) finish their outcome on/after the query date. Drop them so the test is strictly causal.
    end = np.full(cidx.shape, np.datetime64("2262-01-01"), "datetime64[D]")
    for a_i, a in enumerate(md.ASSETS):
        s_ = cmask & (d.c_asset[idx] == a_i)
        dd = panels[a].dates.values.astype("datetime64[D]")
        end[s_] = dd[np.minimum(cbar[s_] + H, len(dd) - 1)]
    late = cmask & (end >= date[:, None])
    print(f"dropped {late.sum()} candidates whose outcome ends on/after the query date ({late.any(1).sum()} queries)", flush=True)
    cmask &= ~late
    own = cmask & (d.c_asset[idx] == aid[:, None])
    rho = d.rho[idx]
    Zp = d.Zp[idx].astype(np.float32)
    W = {"APP": mm.analog_weights(rho, None, own, 1, k=K), "SHAPE": mm.analog_weights(rho, None, own, 0, k=K),
         "POOL": mm.analog_weights(rho, None, cmask, 1, k=K)}
    # Causality + path identity for every used candidate
    used = (W["APP"] > 0) | (W["SHAPE"] > 0) | (W["POOL"] > 0)
    qi, ci = np.where(used)
    ca = d.c_asset[idx][qi, ci]
    worst_gap, worst_end, worst_path = 10 ** 9, 10 ** 9, 0.0
    for a_i, a in enumerate(md.ASSETS):
        s = ca == a_i
        if not s.any():
            continue
        p = panels[a]
        cb = cbar[qi[s], ci[s]].astype(np.int64)
        assert cb.min() >= 0 and cb.max() + H < p.n, f"{a}: candidate bar out of range"
        cd = p.dates.values.astype("datetime64[D]")
        gap = (date[qi[s]] - cd[cb]).astype(int)
        endgap = (date[qi[s]] - cd[cb + H]).astype(int)
        worst_gap, worst_end = min(worst_gap, int(gap.min())), min(worst_end, int(endgap.min()))
        worst_path = max(worst_path, float(np.nanmax(np.abs(p.zpath[cb].astype(np.float32) - Zp[qi[s], ci[s]]))))
    assert worst_gap >= KNOWN_DAYS, f"LEAK: candidate {worst_gap} days before query"
    assert worst_end > 0, f"LEAK: candidate outcome ends {worst_end} days before query"
    assert worst_path < 0.01, f"candidate paths differ from the panels by {worst_path}"
    assert np.isfinite(Zp[used]).all()
    print(f"causality: min candidate gap {worst_gap} d, min outcome-end gap {worst_end} d; max |Zp - panel zpath| {worst_path:.4f}", flush=True)
    Zp0 = np.nan_to_num(Zp)
    Cs = {k: np.einsum("qc,qch->qh", w, Zp0) for k, w in W.items()}
    names = np.array([md.ASSETS[a] for a in aid])
    return build_rows(names, t, date, d.ypath[idx].astype(np.float64), Cs, W["APP"], panels, seed_base)


def build_rows(names, t, date, Y, Cs, W_app, panels, seed_base):
    Q = len(t)
    lc = np.zeros((Q, H + 1)); days = np.zeros((Q, H + 1), np.int64)
    Cn = np.zeros((N_NULL, Q, H))
    wsorted = -np.sort(-W_app, 1)[:, :K]                                   # the query's own weight vector, given to random paths
    worst_gap, worst_end = 10 ** 9, 10 ** 9
    for a in np.unique(names):
        p = panels[a]
        s = np.where(names == a)[0]
        cd = p.dates.values.astype("datetime64[D]")
        dn = cd.astype(np.int64)
        lcl = np.log(p.close.astype(np.float64))
        tt = t[s]
        assert tt.max() + H < p.n
        lc[s] = lcl[tt[:, None] + np.arange(H + 1)]
        days[s] = dn[tt[:, None] + np.arange(H + 1)]
        # sanity: the dataset's realised path equals the panel's
        assert np.nanmax(np.abs(p.zpath[tt] - Y[s])) < 1e-3, f"{a}: ypath mismatch"
        validb = np.where(p.valid_v2 & np.isfinite(p.zpath).all(1))[0]
        for qi in s:
            q = t[qi]; qd = dn[q]
            elig = validb[(validb + H < q) & (dn[validb] <= qd - KNOWN_DAYS)]
            assert len(elig) >= K, f"{a}: only {len(elig)} null bars"
            worst_gap = min(worst_gap, int(qd - dn[elig].max())); worst_end = min(worst_end, int(qd - dn[elig.max() + H]))
            for r in range(N_NULL):
                rng = np.random.default_rng((seed_base + r) * 1_000_003 + int(qi))
                pick = elig[rng.integers(0, len(elig), K)]
                Cn[r, qi] = wsorted[qi] @ p.zpath[pick]
    assert worst_gap >= KNOWN_DAYS and worst_end > 0
    print(f"null causality: min gap {worst_gap} d, min outcome-end gap {worst_end} d", flush=True)
    year = date.astype("datetime64[Y]").astype(int) + 1970
    fund = np.array([FUNDING[a] for a in names])
    return dict(asset=names, t=t, date=date, year=year, Y=Y, C_APP=Cs["APP"], C_null=Cn,
                extra={k: v for k, v in Cs.items() if k != "APP"}, lc=lc, days=days, fund=fund)


# ======================================================================================================
# New assets (AMENDMENT 1)
# ======================================================================================================
def new_asset_rows(years):
    assets = ["WTOIL"]
    panels = md.build_all(assets, data_dir=SNAP17, ctx=md.load_context(SNAP17 / "market_context_1d.csv"), drop_last=True)
    lib = mp.build_library(panels)
    rows = []
    for a in assets:
        p = panels[a]
        yr = p.dates.year.values
        tt = np.arange(0, p.n - H - 1, 2)
        tt = tt[np.isin(yr[tt], years) & p.valid_v2[tt] & np.isfinite(p.zpath[tt]).all(1)]
        rows += [(a, int(x)) for x in tt]
    q_rows = np.array([lib.seg[a][0] + t for a, t in rows], np.int64)
    c_row, rho, rank, pair = ec.retrieve_general(lib, ec.real_views(lib), q_rows, m_own=K, m_pool=0)
    ok = c_row >= 0
    nv2 = (ok & np.isfinite(rho[:, :, 1])).sum(1)
    keep = nv2 >= K
    print(f"new assets: {len(rows)} queries, {keep.sum()} with >= {K} V2 candidates", flush=True)
    q_rows, c_row, rho = q_rows[keep], c_row[keep], rho[keep]
    rows = [r for r, k in zip(rows, keep) if k]
    names = np.array([r[0] for r in rows]); t = np.array([r[1] for r in rows], np.int64)
    date = lib.date[q_rows].astype("datetime64[D]")
    ok = c_row >= 0
    cj = np.where(ok, c_row, 0)
    assert (lib.row_asset[cj][ok] == lib.row_asset[q_rows][:, None].repeat(c_row.shape[1], 1)[ok]).all(), "non-own candidate"
    endbar = lib.row_bar[cj] + H
    late = ok & (endbar >= t[:, None])                                     # same strict rule as the nine-asset block
    print(f"dropped {late.sum()} candidates whose outcome ends on/after the query bar", flush=True)
    ok &= ~late
    W = {"APP": mm.analog_weights(rho, None, ok, 1, k=K), "SHAPE": mm.analog_weights(rho, None, ok, 0, k=K)}
    used = (W["APP"] > 0) | (W["SHAPE"] > 0)
    gap = (date[:, None] - lib.date[cj].astype("datetime64[D]")).astype(int)
    assert gap[used].min() >= KNOWN_DAYS, "LEAK (new assets)"
    assert (endbar[used] < np.repeat(t[:, None], c_row.shape[1], 1)[used]).all(), "LEAK: candidate outcome not finished"
    Zp = np.nan_to_num(lib.zpath[cj].astype(np.float64)); Zp[~ok] = 0
    assert np.isfinite(lib.zpath[cj][used]).all()
    print(f"new-asset causality: min candidate gap {gap[used].min()} d", flush=True)
    Cs = {k: np.einsum("qc,qch->qh", w, Zp) for k, w in W.items()}
    Y = np.stack([panels[a].zpath[x] for a, x in zip(names, t)]).astype(np.float64)
    return build_rows(names, t, date, Y, Cs, W["APP"], panels, seed_base=100)


def show(out, label):
    print(f"\n===== {label}  (n = {out['n']}) =====")
    for name in [k for k in out if k not in ("n", "verdict", "leak_flagged")]:
        r = out[name]; t1, t2 = r["T1"], r["T2"]
        print(f"[{name}] T1 S {t1['S']:+.4f} null {t1['S_null_mean']:+.4f} (p95 {t1['S_null_p95']:+.4f})  effect {t1['effect']:+.4f} "
              f"[{t1['ci'][0]:+.4f},{t1['ci'][1]:+.4f}] halves {', '.join(f'{v:+.4f}' for v in t1['halves'].values())} "
              f"assets>0 {sum(v > 0 for v in t1['assets'].values())}/{len(t1['assets'])}")
        print(f"        T2 net {t2['net']:+.3f}% (gross {t2['gross']:+.3f}%) null {t2['net_null_mean']:+.3f}% (p95 {t2['net_null_p95']:+.3f}%) "
              f"effect {t2['effect']:+.3f}% [{t2['ci'][0]:+.3f},{t2['ci'][1]:+.3f}] halves {', '.join(f'{v:+.3f}' for v in t2['halves'].values())} "
              f"assets>0 {sum(v > 0 for v in t2['assets'].values())}/{len(t2['assets'])}; hit {t2['hit_rate']:.1%}, long share {t2['share_long']:.0%}, "
              f"held {t2['mean_bars_held']:.1f} bars; non-overlap n {t2['nonoverlap']['n']} net {t2['nonoverlap']['net']:+.3f}% vs null {t2['nonoverlap']['net_null']:+.3f}%")
        print(f"        turning-day error {r['turn_err_bars']['model']:.2f} bars vs null {r['turn_err_bars']['null']:.2f}")
    print("per asset T1 effect (APP):", {k: round(v, 4) for k, v in out["APP"]["T1"]["assets"].items()})
    print("per asset T2 effect (APP):", {k: round(v, 3) for k, v in out["APP"]["T2"]["assets"].items()})
    print("per asset T2 net (APP):", {k: round(v, 3) for k, v in out["APP"]["T2"]["assets_net"].items()})
    print("verdict:", json.dumps(out["verdict"]), "| leak control flagged:", out["leak_flagged"], flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    t0 = time.time()
    if stage == "dev":
        out = analyse(nine_asset_rows(list(range(2008, 2016))), {"2008-2011": (2008, 2011), "2012-2015": (2012, 2015)}, md.ASSETS, "dev")
        show(out, "DEVELOPMENT 2008-2015 (bug check only)")
        (EXWORK / "idea17_dev.json").write_text(json.dumps(out, indent=1))
    elif stage == "confirm":
        f = EXWORK / "idea17_confirmation.json"
        assert not f.exists(), "confirmation already run once"
        out = analyse(nine_asset_rows(list(range(2016, 2027))), ec.HALVES, md.ASSETS, "confirm")
        f.write_text(json.dumps(out, indent=1))
        show(out, "CONFIRMATION 2016-2026 (nine assets, frozen)")
    elif stage == "new":
        f = EXWORK / "idea17_new_assets.json"
        assert not f.exists(), "new-asset block already run once"
        R = new_asset_rows(list(range(2016, 2027)))
        res = {}
        for a, halves in (("WTOIL", ec.HALVES),):
            s = R["asset"] == a
            Ra = {k: (v[:, s] if k == "C_null" else ({kk: vv[s] for kk, vv in v.items()} if k == "extra" else v[s])) for k, v in R.items()}
            res[a] = analyse(Ra, halves, [a], a)
            show(res[a], f"NEW ASSET {a} 2016-2026")
        f.write_text(json.dumps(res, indent=1))
    print(f"done in {time.time()-t0:.0f}s")
