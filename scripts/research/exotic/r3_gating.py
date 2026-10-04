# Lane A round 3 (ideas 13, 14): the GATING direction test D-B and the descriptive regime tables. Uses r3_lib's frozen harness unchanged.
# D-B: do trendiness / entropy regimes change how much the shipped MoE's P(up) and a plain trend rule (63-day momentum) are worth for direction?
#      M0 = shipped context logistic + MoE logit(P_up) + mom63;  M1 = M0 + the idea's 3 gate features (main effects);  M2 = M1 + their 3 x 2 interactions with the MoE signal and with mom63.
#      Primary D-B = AUC(M2) - AUC(M1): what the INTERACTIONS (regime-dependent skill) add beyond the additive features.
from r3_lib import *
from evaluate import prob_up


def gating_base(C):
    """Research rows with the shipped-context inputs (merged from the daily dataset D), the MoE P(up) signal, mom63, the direction label."""
    if getattr(C, "_gb", None) is not None:
        return C._gb
    d, D = C.d, C.D
    key = pd.DataFrame({"asset_id": C.dnames, "date": pd.to_datetime(d.date.astype("datetime64[D]"))})
    Dk = D[["asset_id", "date", "y"] + CTX_FEATS].copy()
    Dk["date"] = pd.to_datetime(Dk["date"])
    M = key.merge(Dk, on=["asset_id", "date"], how="left")
    assert len(M) == d.n
    moe = C.cu["moe"]
    ok = np.isfinite(moe).all((1, 2))
    pu = np.full(d.n, np.nan)
    pu[ok] = prob_up(moe[ok][:, 3, :])
    pc = np.clip(pu, 0.02, 0.98)
    sig = np.log(pc / (1 - pc))
    qn = list(d.qnames)
    mom = d.qfeat[:, qn.index("mom63")].astype(float)
    C._gb = dict(Xc=M[CTX_FEATS].to_numpy(float), y=M["y"].to_numpy(float), sig=sig, mom=mom, pu=pu, found=M["y"].notna().to_numpy())
    return C._gb


def db_walk(C, A, nf, ng, years, models=("M0", "M1", "M2")):
    """A = Table.attach() of the spec ([n, nf + ng], the last ng columns are the gate ranks in [-1, 1])."""
    d, B = C.d, gating_base(C)
    R = A[:, nf:nf + ng]
    sig, mom = B["sig"], B["mom"]
    Xs = np.column_stack([sig, mom])
    X0 = np.column_stack([B["Xc"], Xs])
    X1 = np.column_stack([X0, R])
    X2 = np.column_stack([X1] + [R[:, [j]] * sig[:, None] for j in range(ng)] + [R[:, [j]] * np.nan_to_num(mom)[:, None] for j in range(ng)])
    Xm = {"M0": X0, "M1": X1, "M2": X2}
    good = B["found"] & np.isfinite(sig) & np.isfinite(mom) & np.isfinite(R).all(1) & d.known
    outs = []
    for Y in years:
        t0 = np.datetime64(f"{Y}-01-01")
        tr = np.where((d.date <= t0 - EMB) & good)[0]
        te = np.where((d.year == Y) & good)[0]
        if len(tr) < 3000 or len(te) == 0 or len(np.unique(B["y"][tr])) < 2:
            continue
        row = pd.DataFrame({"i": te, "date": d.date[te], "asset_id": C.dnames[te], "y": B["y"][te].astype(int)})
        for nm in models:
            X = Xm[nm]
            m = rm._RegimeLogit(["f"] * X.shape[1], ASSETS, 0.02).fit(X[tr], C.dnames[tr], B["y"][tr].astype(int))
            row["p" + nm[1]] = m.predict_proba(X[te], C.dnames[te])
        outs.append(row)
    return pd.concat(outs, ignore_index=True)


def run_DB(C, spec, years, nulls=0, boot_n=1000, seed=55, verbose=True):
    nf, ng = len(spec.names), len(spec.gate_names)
    t0 = time.time()
    A = spec.table().attach(C.dnames, C.d.date)
    T = db_walk(C, A, nf, ng, years)
    y = T["y"].to_numpy()
    dates, asset = T["date"].to_numpy().astype("datetime64[D]"), T["asset_id"].to_numpy()
    year = dates.astype("datetime64[Y]").astype(int) + 1970
    res = {"test": "D-B", "years": [years[0], years[-1]]}
    for lab, (a, b) in {"M2_vs_M1": ("p2", "p1"), "M1_vs_M0": ("p1", "p0"), "M2_vs_M0": ("p2", "p0")}.items():
        res[lab] = dir_summary(y, T[b].to_numpy(), T[a].to_numpy(), dates, asset, year, n=boot_n)
        r = res[lab]
        if verbose:
            print(f"[D-B] {spec.name} {lab}: n={r['n']} AUC {r['auc0']:.4f} -> {r['auc1']:.4f}  d {r['d']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]  halves " + ", ".join(f"{k} {v:+.4f}" for k, v in r["halves"].items())
                  + f"  assets better {r['assets_better']}/{r['n_assets']}  within-asset AUC {r['within0']:.4f} -> {r['within1']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    for nm in ("0", "1", "2"):
        res["acc_M" + nm] = accuracy_vs_long_research(y, T["p" + nm].to_numpy(), asset, dates)
    if verbose:
        print("      accuracy (long-or-flat call; non-overlapping 21-bar trades): " + ", ".join(f"M{n} {100*res['acc_M'+n]['acc']:.1f}% (long {100*res['acc_M'+n]['share_long_calls']:.0f}%)" for n in "012") + f", always long {100*res['acc_M0']['always_long']:.1f}%", flush=True)
    if nulls:
        rng = np.random.default_rng(seed)
        draws = [spec.roll_draw(rng) for _ in range(nulls)]

        def one(rl):
            with threadpool_limits(1):
                An = spec.table(roll=rl).attach(C.dnames, C.d.date)
                Tn = db_walk(C, An, nf, ng, years, models=("M1", "M2"))
                mm_ = T[["i", "y"]].merge(Tn[["i", "p1", "p2"]], on="i")
                return safe_auc(mm_["y"].to_numpy(), mm_["p2"].to_numpy()) - safe_auc(mm_["y"].to_numpy(), mm_["p1"].to_numpy())
        from joblib import Parallel, delayed
        vals = Parallel(n_jobs=6, backend="threading")(delayed(one)(rl) for rl in draws)
        res["null"] = {"n": len(vals), "mean": float(np.mean(vals)), "p95": float(np.percentile(vals, 95)), "max": float(np.max(vals)), "vals": [float(v) for v in vals]}
        if verbose:
            print(f"      rolled-feature nulls ({len(vals)}): M2-M1 mean {res['null']['mean']:+.4f} p95 {res['null']['p95']:+.4f} max {res['null']['max']:+.4f}  ({time.time()-t0:.0f}s)", flush=True)
    return res


def accuracy_vs_long_research(y, p, asset, dates, thr=0.5):
    """As accuracy_vs_long, on the research rows (every 2nd bar): every 11th row of an asset = non-overlapping trades; the 11 phases are averaged."""
    acc, base, up = [], [], []
    for off in range(11):
        w = n = b = u = 0
        for a in ASSETS:
            m = np.where(asset == a)[0]
            m = m[np.argsort(dates[m], kind="stable")][off::11]
            if not len(m):
                continue
            yy = y[m]
            call = p[m] >= thr
            w += int((call == (yy > 0)).sum()); n += len(m); b += int((yy > 0).sum()); u += int(call.sum())
        if n:
            acc.append(w / n); base.append(b / n); up.append(u / n)
    return {"acc": float(np.mean(acc)), "always_long": float(np.mean(base)), "share_long_calls": float(np.mean(up))}


def cond_DB(res, leak=None, minimum=0.004):
    r = res["M2_vs_M1"]
    c = {f"dAUC(M2-M1)>={minimum}": r["d"] >= minimum, "CI>0": r["lo"] > 0, "both halves>0": all(v > 0 for v in r["halves"].values()), "assets>=6": r["assets_better"] >= 6,
         "within-asset AUC of M2 > 0.5 and above M1": (r["within1"] > 0.5 and r["within1"] > r["within0"])}
    if "null" in res:
        c["above null p95"] = r["d"] > res["null"]["p95"]
    if leak is not None:
        c["positive-control leak flagged (M2-M0 dAUC>=+0.002, half the minimum)"] = leak >= 0.002
    return {k: bool(v) for k, v in c.items()}


# ======================================================================================================
# Regime tables (descriptive, not gated): is skill different when the gate feature is low / mid / high?
# ======================================================================================================
def regime_tables(C, spec, years, boot_n=400):
    d, B = C.d, gating_base(C)
    nf, ng = len(spec.names), len(spec.gate_names)
    A = spec.table().attach(C.dnames, d.date)
    R = A[:, nf:nf + ng]
    ship = C.experts()
    moe, vg, a2 = C.cu["moe"], C.cu["vg"], ship["A2_own"]
    okc = np.isfinite(moe).all((1, 2)) & np.isfinite(vg).all((1, 2)) & np.isfinite(a2).all((1, 2))
    base = np.isin(d.year, years) & d.known & okc & np.isfinite(B["mom"]) & np.isfinite(R).all(1)
    y = d.y[:, 3] > 0
    pm = B["pu"]
    pa2 = np.full(d.n, np.nan); pa2[okc] = prob_up(a2[okc][:, 3, :])
    out = {}
    lines = []
    for j, g in enumerate(spec.gate_names):
        r = R[:, j]
        for lab, m in (("low (bottom third of its own history)", r < -1 / 3), ("mid", (r >= -1 / 3) & (r <= 1 / 3)), ("high (top third)", r > 1 / 3)):
            s = np.where(base & m)[0]
            if len(s) < 300:
                continue
            ys = y[s]
            row = {"n": int(len(s)), "base_rate": float(ys.mean())}
            aw_m, aw_a, aw_t = [], [], []
            for a in ASSETS:
                ma = C.dnames[s] == a
                if ma.sum() > 80 and ys[ma].min() != ys[ma].max():
                    aw_m.append(safe_auc(ys[ma], pm[s][ma])); aw_a.append(safe_auc(ys[ma], pa2[s][ma])); aw_t.append(safe_auc(ys[ma], B["mom"][s][ma]))
            row["auc_within_MoE"], row["auc_within_A2own"], row["auc_within_mom63"] = float(np.mean(aw_m)), float(np.mean(aw_a)), float(np.mean(aw_t))
            acc = lambda call: (lambda s_: float(np.mean([np.mean((call[s_[o::11]] == ys[s_[o::11]]) ) for o in range(11)])))(np.arange(len(s)))
            row["acc_MoE_call"] = acc(pm[s] >= 0.5)
            row["acc_trend_rule"] = acc(B["mom"][s] > 0)
            row["acc_always_long"] = float(ys.mean())
            row["pin_MoE_over_Vg"] = float(pin21(moe[s], d.y[s]).mean() / pin21(vg[s], d.y[s]).mean())
            row["pin_A2own_over_Vg"] = float(pin21(a2[s], d.y[s]).mean() / pin21(vg[s], d.y[s]).mean())
            out[f"{g}|{lab}"] = row
            lines.append(f"  {g:10s} {lab:38s} n={row['n']:5d} up-rate {100*row['base_rate']:.1f}%  within-asset AUC MoE {row['auc_within_MoE']:.3f} A2_own {row['auc_within_A2own']:.3f} mom63 {row['auc_within_mom63']:.3f} | accuracy MoE-call {100*row['acc_MoE_call']:.1f}% trend-rule {100*row['acc_trend_rule']:.1f}% always-long {100*row['acc_always_long']:.1f}% | pinball/V_g: MoE {row['pin_MoE_over_Vg']:.3f} A2_own {row['pin_A2own_over_Vg']:.3f}")
    print("regime tables (confirmation years; low = bottom third of the feature's own causal history):")
    print("\n".join(lines), flush=True)
    return out


# ======================================================================================================
# Driver for ideas 13 and 14: D-A, D-B, R2, R3 (four primary tests) + regime tables
# ======================================================================================================
def run_idea_gating(spec, tag, mode, nulls=NNULL):
    C = Ctx()
    yd, yr = (DEV_DIR, DEV_RNG) if mode == "dev" else (CONF, CONF)
    nn = 0 if mode == "dev" else nulls
    LS = leak_spec(spec)
    R = {"tag": tag, "mode": mode, "years_direction": [yd[0], yd[-1]], "years_range": [yr[0], yr[-1]], "tests": {}, "conditions": {}, "leak_control": {}}
    print("[positive control] every primary test is also run with the idea's features replaced by the asset's own NEXT 21 days (return, realised vol, worst close): it must be flagged", flush=True)
    # D-A (daily rows)
    R["tests"]["D-A"] = r = run_DA(C, spec, yd, nulls=nn)
    lk = run_DA(C, LS, yd, nulls=0, canary=False, verbose=False)
    R["leak_control"]["D-A"] = lk["d"]
    print(f"      positive control D-A: dAUC {lk['d']:+.4f}", flush=True)
    R["conditions"]["D-A"] = cond_DA(r, leak=lk["d"])
    # D-B (research rows; trained from the first out-of-sample MoE year, so the direction years are the range years)
    R["tests"]["D-B"] = r = run_DB(C, spec, yr, nulls=nn)
    lkb = run_DB(C, LS, yr, nulls=0, verbose=False)
    R["leak_control"]["D-B"] = lkb["M2_vs_M0"]["d"]
    print(f"      positive control D-B: dAUC(M2-M0) {lkb['M2_vs_M0']['d']:+.4f}", flush=True)
    R["conditions"]["D-B"] = cond_DB(r, leak=lkb["M2_vs_M0"]["d"])
    R["tests"]["R2"] = r = run_R2(C, spec, yr, nulls=nn)
    lk = run_R2(C, LS, yr, nulls=0, canary=False, verbose=False)
    R["leak_control"]["R2"] = lk["gain"]
    print(f"      positive control R2: gain {100*lk['gain']:+.3f}%", flush=True)
    R["conditions"]["R2"] = cond_range(r, leak=lk["gain"])
    r3, ref = run_R3(C, spec, yr, nulls=min(nn, 10))
    R["tests"]["R3"] = r3
    lk, _ = run_R3(C, LS, yr, nulls=0, canary=False, verbose=False, ref_cache=ref)
    R["leak_control"]["R3"] = lk["gain"]
    print(f"      positive control R3: gain {100*lk['gain']:+.3f}%", flush=True)
    R["conditions"]["R3"] = cond_range(r3, leak=lk["gain"])
    R["regime_tables"] = regime_tables(C, spec, yr)
    primary = ["D-A", "D-B", "R2"]                                           # R3 is computed and reported but is not a primary test (amendment)
    print("conditions R3 (reported only):", R["conditions"]["R3"], flush=True)
    for k in primary:
        print(f"conditions {k}: {R['conditions'][k]}", flush=True)
    R["passed"] = [k for k in primary if all(R["conditions"][k].values())]
    best = {"D-A": R["tests"]["D-A"]["d"], "D-B": R["tests"]["D-B"]["M2_vs_M1"]["d"], "R2": R["tests"]["R2"]["gain"]}
    mins = {"D-A": 0.004, "D-B": 0.004, "R2": 0.005}
    R["verdict"] = "PASS" if R["passed"] else ("INCONCLUSIVE" if any(best[k] >= mins[k] for k in primary) else "FAIL")
    print("VERDICT:", R["verdict"], "passed tests:", R["passed"], "| best effects:", {k: round(v, 5) for k, v in best.items()}, flush=True)
    jdump(R, EXWORK / f"{tag}_{mode}.json")
    return R
