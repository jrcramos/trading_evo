# Lane A idea 2 (exotic round 2026-10-02): stop placement and sizing on the MoE band. See RESULTS.md (preregistration).
# Usage: python stop_size_test.py --dev                 (2011-2015, picks tau*)
#        python stop_size_test.py --confirm --tau 0.05  (ONE frozen confirmation run 2016-2026)
import json, argparse
from common import *

FEE_RT, FUND, CAP, RISK = 0.0016, 0.0003, 3.0, 0.02
TAU_IDX = {0.05: 0, 0.10: 1, 0.25: 4}
MIN_DIST = 0.01
STEP = 11


def days_per_slot(asset):
    return 21 if asset in ("BTC", "ETH") else 29


class Book:
    def __init__(self, d, cu, rows):
        self.d, self.rows = d, rows
        self.s = d.s[rows].astype(float)
        self.asset = d.asset_id[rows]
        self.date = d.date[rows]
        self.year = d.year[rows]
        self.rpath = np.expm1(self.s[:, None] * d.ypath[rows].astype(float))
        self.moe, self.knn = cu["moe"][rows].astype(float), cu["knn"][rows].astype(float)
        self.dps = np.array([days_per_slot(md.ASSETS[a]) for a in self.asset], float)
        blk = self.date.astype("datetime64[D]").astype(int) // 21
        self.ub, self.binv = np.unique(blk, return_inverse=True)

    def band_dist(self, curves, tau):
        k = TAU_IDX[tau]
        lvl = np.expm1(self.s[:, None] * curves[:, :, k])            # [n, 4] price points of the quantile-tau path
        return np.maximum(-lvl.min(1), MIN_DIST)

    def vol_matched_dist(self, target):
        """per asset: k such that mean(max(k s sqrt21, MIN_DIST)) equals mean(target) over the asset's rows."""
        out = np.empty_like(target)
        for a in np.unique(self.asset):
            m = self.asset == a
            base = self.s[m] * np.sqrt(21.0)
            lo, hi = 0.01, 20.0
            for _ in range(60):
                k = 0.5 * (lo + hi)
                if np.maximum(k * base, MIN_DIST).mean() < target[m].mean():
                    lo = k
                else:
                    hi = k
            out[m] = np.maximum(k * base, MIN_DIST)
        return out

    def trade(self, D):
        """-> (net return per unit notional, bars held) for stop distance D (None = no stop)."""
        n = len(self.s)
        if D is None:
            k = np.full(n, 21)
            r = self.rpath[:, 20]
        else:
            hit = self.rpath <= -D[:, None]
            first = np.where(hit.any(1), hit.argmax(1), 20)
            k = first + 1
            r = self.rpath[np.arange(n), first]
        cost = FEE_RT + FUND * self.dps * k / 21.0
        return r - cost, k

    def weights(self, f, fixed=False):
        """per asset, w = min(CAP, c f) with c set so that mean(w) = 1."""
        w = np.ones(len(f))
        if fixed:
            return w
        for a in np.unique(self.asset):
            m = self.asset == a
            ff = f[m]
            lo, hi = 0.0, 1e6 / ff.mean()
            for _ in range(80):
                c = 0.5 * (lo + hi)
                if np.minimum(CAP, c * ff).mean() < 1.0:
                    lo = c
                else:
                    hi = c
            w[m] = np.minimum(CAP, c * ff)
        return w

    def size_f(self, kind):
        if kind == "fixed":
            return None
        if kind == "vol":
            return 1.0 / self.s
        if kind == "moe_w":
            return 1.0 / (self.s * (self.moe[:, 3, 18] - self.moe[:, 3, 0]))
        if kind == "knn_w":
            return 1.0 / (self.s * (self.knn[:, 3, 18] - self.knn[:, 3, 0]))
        if kind == "oracle":
            return 1.0 / np.asarray(self.d.rv21f[self.rows], float)
        raise ValueError(kind)

    def run(self, stop, size):
        D = None
        if stop is not None:
            D = stop
        rn, k = self.trade(D)
        f = self.size_f(size)
        w = self.weights(f, fixed=(size == "fixed")) if f is not None else np.ones(len(rn))
        return self.score(w, rn, k)

    def run_riskbudget(self, D):
        rn, k = self.trade(D)
        w = np.minimum(CAP, RISK / D)
        return self.score(w, rn, k)

    def score(self, w, rn, k):
        pnl = w * rn
        g = np.log(np.maximum(1.0 + pnl, 0.01))
        # compounded drawdown, 11 phases per asset
        mdd = []
        for a in np.unique(self.asset):
            ia = np.where(self.asset == a)[0]
            ia = ia[np.argsort(self.date[ia])]
            for ph in range(STEP):
                x = pnl[ia[ph::STEP]]
                if len(x) > 5:
                    eq = np.cumprod(1.0 + x)
                    mdd.append((eq / np.maximum.accumulate(eq) - 1).min())
        return {"g": g, "pnl": pnl, "w": w, "k": k, "mdd": float(np.mean(mdd)),
                "gm": float(g.mean()), "exp": float(pnl.mean()), "exceed": float((pnl < -RISK).mean()), "worst": float(pnl.min()),
                "sharpe_slot": float(pnl.mean() / pnl.std()), "stopped": float((k < 21).mean()), "expo": float(w.mean())}

    def boot_diff(self, ga, gb, n=1000, seed=0):
        rng = np.random.default_rng(seed)
        delta = ga - gb
        bs = np.bincount(self.binv, weights=delta)
        bc = np.bincount(self.binv).astype(float)
        nb = len(bs)
        out = np.empty(n)
        for i in range(n):
            pick = rng.integers(0, nb, nb)
            out[i] = bs[pick].sum() / bc[pick].sum()
        return float(delta.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

    def compare(self, A, B):
        d_, lo, hi = self.boot_diff(A["g"], B["g"])
        res = {"diff": d_, "lo": lo, "hi": hi, "halves": {}, "assets": {}}
        delta = A["g"] - B["g"]
        for hn, (h0, h1) in HALVES.items():
            m = (self.year >= h0) & (self.year <= h1)
            res["halves"][hn] = float(delta[m].mean())
        for a, an in enumerate(md.ASSETS):
            m = self.asset == a
            if m.sum() > 50:
                res["assets"][an] = float(delta[m].mean())
        res["n_assets_better"] = int(sum(v > 0 for v in res["assets"].values()))
        res["pass"] = bool(d_ >= 0.001 and lo > 0 and all(v > 0 for v in res["halves"].values()) and res["n_assets_better"] >= 6)
        return res


def summ(name, S):
    return f"{name:34s} growth/slot {100*S['gm']:+.3f}%  expect {100*S['exp']:+.3f}%  maxDD {100*S['mdd']:6.1f}%  exceed2% {100*S['exceed']:5.1f}%  worst {100*S['worst']:6.1f}%  stopped {100*S['stopped']:4.1f}%  expo {S['expo']:.2f}"


def table(B, taus, out_json):
    rows = {}
    base = B.run(None, "fixed"); rows["hold fixed 1x"] = base
    for sz in ("fixed", "vol", "moe_w", "knn_w"):
        rows[f"no stop | size {sz}"] = B.run(None, sz)
    for tau in taus:
        Dm, Dk = B.band_dist(B.moe, tau), B.band_dist(B.knn, tau)
        Dvm, Dvk = B.vol_matched_dist(Dm), B.vol_matched_dist(Dk)
        for nm, D in ((f"moe_t{tau:.2f}", Dm), (f"knn_t{tau:.2f}", Dk), (f"vol~moe_t{tau:.2f}", Dvm), (f"vol~knn_t{tau:.2f}", Dvk)):
            rows[f"stop {nm} | size vol"] = B.run(D, "vol")
        rows[f"stop moe_t{tau:.2f} | size moe_w"] = B.run(Dm, "moe_w")
        rows[f"stop moe_t{tau:.2f} | size fixed"] = B.run(Dm, "fixed")
        rows[f"RISKBUDGET stop moe_t{tau:.2f}"] = B.run_riskbudget(Dm)
        rows[f"RISKBUDGET stop knn_t{tau:.2f}"] = B.run_riskbudget(Dk)
        rows[f"RISKBUDGET stop vol~moe_t{tau:.2f}"] = B.run_riskbudget(Dvm)
        rows[f"mean stop distance moe_t{tau:.2f}"] = {"mean_dist": float(Dm.mean()), "knn_mean_dist": float(Dk.mean())}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--tau", type=float, default=0.05)
    a = ap.parse_args()
    d = get_data()
    cu = cached_curves(d)
    ok = d.known & np.isfinite(cu["moe"]).all((1, 2)) & np.isfinite(cu["knn"]).all((1, 2)) & np.isfinite(d.ypath).all(1) & np.isfinite(d.rv21f)
    if a.dev:
        rows = np.where(ok & (d.year >= 2011) & (d.year <= 2015))[0]
        B = Book(d, cu, rows)
        print(f"development 2011-2015, {len(rows)} slots")
        T = table(B, (0.05, 0.10, 0.25), None)
        for k, v in T.items():
            if "mean_dist" in v:
                print(f"{k}: {v['mean_dist']*100:.2f}%  (knn {v['knn_mean_dist']*100:.2f}%)")
            else:
                print(summ(k, v))
        cand = {t: T[f"stop moe_t{t:.2f} | size vol"]["gm"] for t in (0.05, 0.10, 0.25)}
        best = max(cand, key=cand.get)
        print("tau* (best dev log growth with 1/s sizing):", best, cand)
        return
    rows = np.where(ok & (d.year >= 2016) & (d.year <= 2026))[0]
    B = Book(d, cu, rows)
    print(f"confirmation 2016-2026, {len(rows)} slots, tau* = {a.tau}")
    T = table(B, (0.05, 0.10, 0.25), None)
    for k, v in T.items():
        if "mean_dist" in v:
            print(f"{k}: {v['mean_dist']*100:.2f}%  (knn {v['knn_mean_dist']*100:.2f}%)")
        else:
            print(summ(k, v))
    tau = a.tau
    res = {"tau": tau, "n": int(len(rows)), "table": {k: {kk: vv for kk, vv in v.items() if kk not in ("g", "pnl", "w", "k")} for k, v in T.items()}}
    # T1
    A_ = T[f"stop moe_t{tau:.2f} | size vol"]
    V_ = T[f"stop vol~moe_t{tau:.2f} | size vol"]
    t1 = B.compare(A_, V_)
    res["T1_vs_vol_stop"] = t1
    res["T1_vs_no_stop"] = B.compare(A_, T["no stop | size vol"])
    res["T1_vs_knn_stop"] = B.compare(A_, T[f"stop knn_t{tau:.2f} | size vol"])
    # T2
    t2 = B.compare(T["no stop | size moe_w"], T["no stop | size vol"])
    res["T2_vs_vol_size"] = t2
    res["T2_vs_knn_w"] = B.compare(T["no stop | size moe_w"], T["no stop | size knn_w"])
    res["T2_vs_fixed"] = B.compare(T["no stop | size moe_w"], T["no stop | size fixed"])
    res["size_vol_vs_fixed"] = B.compare(T["no stop | size vol"], T["no stop | size fixed"])
    for nm in ("T1_vs_vol_stop", "T1_vs_no_stop", "T1_vs_knn_stop", "T2_vs_vol_size", "T2_vs_knn_w", "T2_vs_fixed", "size_vol_vs_fixed"):
        c = res[nm]
        print(f"{nm:20s} diff {100*c['diff']:+.3f}% [{100*c['lo']:+.3f}, {100*c['hi']:+.3f}] halves {', '.join(f'{x} {100*v:+.3f}%' for x, v in c['halves'].items())} assets {c['n_assets_better']}/9  pass-rule {c['pass']}")
    # other stop taus vs their vol stop (reported)
    for t in (0.05, 0.10, 0.25):
        c = B.compare(T[f"stop moe_t{t:.2f} | size vol"], T[f"stop vol~moe_t{t:.2f} | size vol"])
        res[f"extra_tau{t}_vs_vol"] = c
        print(f"  (report) tau {t} stop vs equal-distance vol stop: {100*c['diff']:+.3f}% [{100*c['lo']:+.3f}, {100*c['hi']:+.3f}] assets {c['n_assets_better']}/9")
    # canary: oracle future volatility sizing
    orc = B.run(None, "oracle")
    co = B.compare(orc, T["no stop | size vol"])
    res["canary_oracle_vol"] = co
    print(f"CANARY realised-future-vol sizing vs 1/s: {100*co['diff']:+.3f}% [{100*co['lo']:+.3f}, {100*co['hi']:+.3f}]")
    res["T1_PASS"], res["T2_PASS"] = t1["pass"], t2["pass"]
    res["PASS"] = bool(t1["pass"] or t2["pass"])
    print("T1", "PASS" if t1["pass"] else "FAIL", "| T2", "PASS" if t2["pass"] else "FAIL", "| idea", "PASS" if res["PASS"] else "FAIL")
    json.dump(res, open(OUT / "stop_size_confirm.json", "w"), indent=1)


if __name__ == "__main__":
    main()
