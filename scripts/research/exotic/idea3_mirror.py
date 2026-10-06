# Research script (2026-10-02 exotic round, lane B, idea 3): mirror (sign-flipped) analogs. Pre-registration: RESULTS.md ("Idea 3").
# Stages: build | chain | dev | confirm      (python idea3_mirror.py build; ... ). Outputs go to scripts/research/_work/exotic/.
import sys, argparse
import pandas as pd
from dataclasses import replace
from exo_common import *


def mirror_ohlcv(oh):
    m = oh.copy()
    m["open"], m["high"], m["low"], m["close"] = 1.0 / oh["open"], 1.0 / oh["low"], 1.0 / oh["high"], 1.0 / oh["close"]
    return m


def build_mirror_library():
    ctx = md.load_context(SNAP / "market_context_1d.csv")
    sp = md.load_ohlcv("SP500", SNAP, True)
    from core.regime_labels import matlab_volatility
    sp_apct = pd.Series(md.rolling_rank(matlab_volatility(sp["close"].to_numpy(float))), index=sp.index)
    real, mir = {}, {}
    for a in md.ASSETS:
        oh = sp if a == "SP500" else md.load_ohlcv(a, SNAP, True)
        real[a] = md.build_panel(a, oh, ctx, sp_apct)
        mir[a] = md.build_panel(a, mirror_ohlcv(oh), ctx, sp_apct)
        # exact symmetry checks of the construction
        assert np.allclose(real[a].s, mir[a].s, rtol=1e-9, equal_nan=True), "vol scale must be mirror-invariant"
        fin = np.isfinite(real[a].zpath)
        assert np.allclose(real[a].zpath[fin], -mir[a].zpath[fin], atol=1e-6), "mirror outcomes must be the negated real outcomes"
    lib_r = mp.build_library(real)
    lib_m = mp.build_library(mir)
    assert (lib_r.row_asset == lib_m.row_asset).all() and (lib_r.date == lib_m.date).all()
    cat = lambda x, y: np.concatenate([x, y])
    valid_m = lib_m.valid.copy()
    valid_m[:, 2] = False                                  # no mirror of the global-market context
    desc = {v: (cat(lib_r.desc[v][0], lib_m.desc[v][0]), cat(lib_r.desc[v][1], lib_m.desc[v][1])) for v in mp.VIEWS}
    lib = Library(lib_r.assets, cat(lib_r.row_asset, lib_m.row_asset), cat(lib_r.row_bar, lib_m.row_bar), cat(lib_r.date, lib_m.date), desc,
                  cat(lib_r.valid, valid_m), cat(lib_r.zpath, lib_m.zpath), cat(lib_r.s, lib_m.s), cat(lib_r.apct, lib_m.apct), cat(lib_r.gpct, lib_m.gpct),
                  cat(lib_r.mom21, lib_m.mom21), cat(lib_r.ema200, lib_m.ema200), lib_r.seg, cat(lib_r.out_end, lib_m.out_end))
    is_mir = np.r_[np.zeros(len(lib_r.date), bool), np.ones(len(lib_m.date), bool)]
    # outcome symmetry check on real rows
    fin = np.isfinite(lib_r.zpath) & np.isfinite(lib_m.zpath)
    print("  max |z_real + z_mirror| =", float(np.abs(lib_r.zpath[fin] + lib_m.zpath[fin]).max()), flush=True)
    return lib_r, lib, is_mir


def stage_build():
    t0 = time.time()
    d, ship = load_base()
    lib_r, lib, is_mir = build_mirror_library()
    print(f"libraries built ({time.time()-t0:.0f}s): real {len(lib_r.date)} rows, with mirror {len(lib.date)}", flush=True)
    q_rows = query_rows(lib_r, d)
    # ---- control: shipped candidates re-retrieved with the GPU code on the real library
    views_r = real_views(lib_r)
    c_row, rho, rank, pair = retrieve_general(lib_r, views_r, q_rows, verbose=True)
    same = (c_row == d.c_idx).mean()
    print(f"  ctrl: share of candidate slots identical to the shipped dataset: {same:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    worst = assert_causal(d, lib_r, c_row)
    ds = build_dataset(d, lib_r, c_row, rho, pair, POOL_PAIR_FEATURES)
    save_candidates("ctrl", ds)
    print(f"  ctrl saved; min candidate age {worst} days", flush=True)
    # ---- mirror family: real + mirror library
    views_m = real_views(lib)
    def extra(qr, cr):
        return is_mir[np.where(cr >= 0, cr, 0)].astype(np.float32)
    c_row, rho, rank, pair = retrieve_general(lib, views_m, q_rows, pair_extra=extra, verbose=True)
    worst = assert_causal(d, lib, c_row)
    ok = c_row >= 0
    print(f"  mir: share of candidates that are mirror rows {is_mir[np.where(ok, c_row, 0)][ok].mean():.3f}; min age {worst} days ({time.time()-t0:.0f}s)", flush=True)
    ds = build_dataset(d, lib, c_row, rho, pair, POOL_PAIR_FEATURES + ["is_mirror"])
    save_candidates("mir", ds)
    # ---- mirror-only library for the symmetry test (A experts only): gate = mirror rows only
    ismir_g = torch.as_tensor(is_mir, device=DEVICE)
    allow = lambda vi, qb: ismir_g[None, :].expand(len(qb), -1)
    c_row, rho, rank, pair = retrieve_general(lib, views_m, q_rows, allow=allow, verbose=True)
    assert_causal(d, lib, c_row)
    ds = build_dataset(d, lib, c_row, rho, pair, POOL_PAIR_FEATURES)
    save_candidates("mironly", ds)
    # ---- canary: real library but candidates from the FUTURE (cutoff -30 days) on the development queries only
    dev_rows = np.where(d.year <= 2015)[0]
    c_row, rho, rank, pair = retrieve_general(lib_r, views_r, q_rows[dev_rows], known_days=-30, require_finished=False, verbose=True)
    curves = {}
    ok = c_row >= 0
    cj = np.where(ok, c_row, 0)
    Zp = lib_r.zpath[cj].copy(); Zp[~ok] = np.nan
    Zc = Zp[:, :, mm_hidx()].astype(np.float32)
    ww = mm.analog_weights(rho, None, ok, 1, k=20)
    leaky = mm.quantiles_from_weights(Zc, ww)
    full = np.full((d.n, 4, mm.NT), np.nan, dtype=np.float32)
    full[dev_rows] = leaky
    np.savez_compressed(EXWORK / "canary_leaky_A2.npz", curves=full)
    print(f"build done ({time.time()-t0:.0f}s)", flush=True)


def mm_hidx():
    return [h - 1 for h in md.H_GRID]


def stage_chain():
    d, ship = load_base()
    for tag in ("ctrl", "mir"):
        if (EXWORK / f"eq_{tag}.npz").exists():
            print("exists", tag); continue
        ds = load_dataset(tag, d)
        run_family(ds, tag)


def families(d, ship, tags):
    curves = dict(ship)
    for t in tags:
        curves.update(load_family(t))
    return curves


def stage_dev():
    """Development years only (gate years 2011-2015). Nothing here is used to tune: the design is frozen."""
    d, ship = load_base()
    yrs = list(range(2011, 2016))
    ship_names = list(SHIP_EXPERTS)
    curves = families(d, ship, ["ctrl", "mir"])
    sel = np.isin(d.year, yrs) & d.known
    # sanity: the re-retrieved shipped candidates reproduce the shipped analog experts
    dsc = load_dataset("ctrl", d)
    a2c = plain_curves(dsc)[1]
    s2 = sel & np.isfinite(curves["A2"]).all((1, 2))
    print("ctrl A2 vs shipped A2: max abs diff", float(np.abs(a2c[s2] - curves["A2"][s2]).max()))
    mir_names = [f"{n}@mir" for n in FAM_NAMES]
    ctrl_names = [f"{n}@ctrl" for n in FAM_NAMES]
    ref, _ = gate_walk(d, curves, ship_names, yrs)
    for label, names in (("MoE + ctrl", ship_names + ctrl_names), ("MoE + mirror", ship_names + mir_names)):
        new, _ = gate_walk(d, curves, names, yrs)
        c = compare_range(d, new, ref, yrs)
        print(f"DEV {label:14s} vs shipped MoE: {fmt_gain(c)}")
    print("DEV standalone pinball h21 (gate years 2011-2015):")
    for n in ["A2", "A2_own", "A2@ctrl", "T_g", "T_g@mir", "A1@mir", "A2@mir", "A3@mir", "V_an", "V_an@mir", "V_g"]:
        if n in curves:
            m = sel & np.isfinite(curves[n]).all((1, 2))
            print(f"   {n:10s} {pinball_np(curves[n][m], d.y[m])[:, 3].mean():.4f}  cov90 {coverage(curves[n][m], d.y[m])[3]:.3f}  n={m.sum()}")
    # canary: leaky A2 vs honest A2 (dev rows)
    leak = np.load(EXWORK / "canary_leaky_A2.npz")["curves"]
    m = sel & np.isfinite(leak).all((1, 2)) & np.isfinite(curves["A2"]).all((1, 2))
    pl, ph = pinball_np(leak[m], d.y[m])[:, 3].mean(), pinball_np(curves["A2"][m], d.y[m])[:, 3].mean()
    print(f"CANARY (candidates from the future): leaky plain analog pinball {pl:.4f} vs honest {ph:.4f}  -> gain {100*(1-pl/ph):+.1f}%  (rule: >= 10% flags the leak)")


def stage_confirm():
    """ONE confirmation run (years 2016-2026). Prints and saves every number of the pre-registered tests."""
    d, ship = load_base()
    ship_names = list(SHIP_EXPERTS)
    curves = families(d, ship, ["ctrl", "mir"])
    mir_names = [f"{n}@mir" for n in FAM_NAMES]
    ctrl_names = [f"{n}@ctrl" for n in FAM_NAMES]
    res = {"years": "2016-2026"}
    ref, wref = gate_walk(d, curves, ship_names, CONF_YEARS)
    mix, wmix = gate_walk(d, curves, ship_names + mir_names, CONF_YEARS)
    ctrl, _ = gate_walk(d, curves, ship_names + ctrl_names, CONF_YEARS)
    repl_names = [n for n in ship_names if n[0] not in "AT" and n != "V_an"] + mir_names
    repl, _ = gate_walk(d, curves, repl_names, CONF_YEARS)
    # R1
    res["R1_MoE+mirror_vs_shipped"] = c = compare_range(d, mix, ref, CONF_YEARS); res["R1_pass"] = verdict_range(c, 0.01)
    print("R1  MoE+mirror vs shipped MoE   :", fmt_gain(c), "-> PASS" if res["R1_pass"] else "-> fail")
    res["ctrl_MoE+ctrl_vs_shipped"] = cc = compare_range(d, ctrl, ref, CONF_YEARS)
    print("ctrl MoE+re-retrieved shipped   :", fmt_gain(cc))
    res["replace_vs_shipped"] = cr = compare_range(d, repl, ref, CONF_YEARS)
    print("replace (mirror family instead of the shipped analog experts) vs shipped MoE:", fmt_gain(cr))
    # standalone analog bands
    res["A2mir_vs_A2_own"] = ca = compare_range(d, curves["A2@mir"], curves["A2_own"], CONF_YEARS); res["A2mir_vs_A2_own_pass"] = verdict_range(ca, 0.02)
    print("A2@mirror vs A2_own (app KNN)   :", fmt_gain(ca), "-> PASS" if res["A2mir_vs_A2_own_pass"] else "-> fail")
    res["A2mir_vs_A2_pooled"] = cb = compare_range(d, curves["A2@mir"], curves["A2"], CONF_YEARS)
    print("A2@mirror vs A2 (pooled real)   :", fmt_gain(cb))
    res["Tgmir_vs_Tg"] = ct = compare_range(d, curves["T_g@mir"], curves["T_g"], CONF_YEARS)
    print("T_g@mirror vs T_g (shipped)     :", fmt_gain(ct))
    # D1 direction
    res["D1_auc"] = a = auc_boot(d, mix, ref, CONF_YEARS)
    res["D1_pass"] = bool(a["dauc"] >= 0.004 and a["lo"] > 0 and all(a.get(h, -1) > 0 for h in HALVES))
    print(f"D1  AUC MoE+mirror - shipped MoE: {a['dauc']:+.4f} [{a['lo']:+.4f}, {a['hi']:+.4f}] halves {[round(a.get(h, float('nan')), 4) for h in HALVES]} -> {'PASS' if res['D1_pass'] else 'fail'}")
    for nm, cv in (("shipped MoE", ref), ("MoE+mirror", mix), ("A2_own (app KNN)", curves["A2_own"]), ("A2@mirror", curves["A2@mir"]), ("T_g@mirror", curves["T_g@mir"])):
        dr = direction(d, cv, CONF_YEARS)
        res[f"dir_{nm}"] = dr
        print(f"    direction {nm:18s} AUC {dr['auc']:.4f}  accuracy {100*dr['acc']:.1f}% vs always long {100*dr['acc_always_long']:.1f}%")
    # D2 vs the shipped market-context model
    res["D2"] = dd = ctx_increment(d, curves["T_g@mir"], CONF_YEARS, "mirror T_g P(up)")
    print(f"D2  context logistic + mirror T_g signal: dAUC {dd['dAUC']:+.4f} [{dd['lo']:+.4f}, {dd['hi']:+.4f}] halves "
          f"{[round(dd.get(h, float('nan')), 4) for h in HALVES]}  (n={dd['n']}, AUC {dd['AUC_ctx']:.4f}->{dd['AUC_ctx_plus']:.4f}) -> {'PASS' if dd['pass'] else 'fail'}")
    # symmetry per asset: mirror-only A2 vs real-only twin (shipped A2)
    dsm = load_dataset("mironly", d)
    a2m = plain_curves(dsm)[1]
    sym = {}
    m_ok = np.isin(d.year, CONF_YEARS) & d.known & np.isfinite(a2m).all((1, 2)) & np.isfinite(curves["A2"]).all((1, 2))
    from sklearn.metrics import roc_auc_score
    print("SYMMETRY per asset (confirmation years): pinball h21 mirror-only vs real-only A2 | AUC mirror-only | skew/drift of the outcomes")
    for ai, an in enumerate(md.ASSETS):
        s = m_ok & (d.asset_id == ai)
        pm, pr = pinball_np(a2m[s], d.y[s])[:, 3].mean(), pinball_np(curves["A2"][s], d.y[s])[:, 3].mean()
        yu = d.y[s][:, 3] > 0
        auc = roc_auc_score(yu, prob_up(a2m[s][:, 3, :])) if 0 < yu.sum() < len(yu) else float("nan")
        auc_r = roc_auc_score(yu, prob_up(curves["A2"][s][:, 3, :])) if 0 < yu.sum() < len(yu) else float("nan")
        z = d.y[s][:, 3]
        sym[an] = {"ratio": float(pm / pr), "auc_mirror_only": float(auc), "auc_real_only": float(auc_r), "z_mean": float(z.mean()), "z_median": float(np.median(z)), "share_down": float((z < 0).mean()),
                   "holds": bool(pm / pr <= 1.01 and auc >= 0.5)}
        print(f"   {an:8s} ratio {pm/pr:6.3f}  AUC mirror {auc:.3f} real {auc_r:.3f}   z mean {z.mean():+.3f} median {np.median(z):+.3f} share down {(z<0).mean():.2f}  -> symmetry {'holds' if sym[an]['holds'] else 'FAILS'}")
    res["symmetry"] = sym
    res["symmetry_assets_holding"] = int(sum(v["holds"] for v in sym.values()))
    print("  assets where the symmetry holds:", res["symmetry_assets_holding"], "/ 9")
    # pooled standalone table
    sel = np.isin(d.year, CONF_YEARS) & d.known & np.isfinite(mix).all((1, 2))
    res["table"] = {}
    for n, cv in [("shipped MoE", ref), ("MoE+mirror", mix), ("A2_own", curves["A2_own"]), ("A2", curves["A2"]), ("A2@mir", curves["A2@mir"]), ("T_g", curves["T_g"]), ("T_g@mir", curves["T_g@mir"]),
                  ("V_an", curves["V_an"]), ("V_an@mir", curves["V_an@mir"]), ("A2 mirror-only", a2m)]:
        m = sel & np.isfinite(cv).all((1, 2))
        res["table"][n] = {"pin21": float(pinball_np(cv[m], d.y[m])[:, 3].mean()), "cov90": float(coverage(cv[m], d.y[m])[3]), "cov50": float(coverage(cv[m], d.y[m], .25, .75)[3]), "n": int(m.sum())}
        print(f"   {n:16s} pin21 {res['table'][n]['pin21']:.4f} cov90 {res['table'][n]['cov90']:.3f} cov50 {res['table'][n]['cov50']:.3f} n={m.sum()}")
    mw = np.mean([sum(v for k, v in w.items() if k.endswith("@mir")) for w in wmix.values()])
    print(f"  mean gate weight on the 8 mirror experts: {mw:.3f}")
    res["gate_weight_on_family"] = float(mw)
    jdump(res, EXWORK / "idea3_confirmation.json")
    print("saved", EXWORK / "idea3_confirmation.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    a = ap.parse_args()
    {"build": stage_build, "chain": stage_chain, "dev": stage_dev, "confirm": stage_confirm}[a.stage]()
