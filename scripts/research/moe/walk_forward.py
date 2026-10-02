# Research script (2026-10-02 mixture-of-experts study): annual walk-forward of every expert; stores each expert's out-of-sample quantile curves
# Usage: python walk_forward.py --years 2008-2015 --groups T,N,B,V --seeds 2 --out dev     (confirmation: --years 2008-2026 --out full)
# Needs build_dataset.py first. Outputs: scripts/research/_work/moe/eq_<out>_<group>.npz (git-ignored).
import sys, time, argparse, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from core import moe_models as mm
from core import moe_data as md

WORK = ROOT / "scripts" / "research" / "_work" / "moe"
HIDX = [h - 1 for h in md.H_GRID]
GROUPS = {
    "A": ["A1", "A2", "A3"],
    "T": ["T_g", "T_lo", "T_mid", "T_hi"],
    "N": ["N_g", "N_lo", "N_mid", "N_hi"],
    "B": ["B_asset", "B_g", "B_lo", "B_mid", "B_hi"],
    "V": ["V_g", "V_lo", "V_mid", "V_hi", "V_an"],
}
EXPERTS = [e for g in "ATNBV" for e in GROUPS[g]]
EMBARGO = np.timedelta64(32, "D")
REG_RANGE = {"lo": (-1, 1 / 3 + 0.1), "mid": (1 / 3 - 0.1, 2 / 3 + 0.1), "hi": (2 / 3 - 0.1, 2.0)}
QRY_COLS = ["asset_pct", "global_pct", "vr_21_63", "s_rel", "mom21"]
HAR_COLS = ["vr_5_21", "vr_21_63", "vr_21_252", "s_rel", "asset_pct", "global_pct", "asset_pct_d21", "mom5", "mom21", "dd233", "skew63", "kurt63",
            "ctx_vix", "ctx_vix_term", "ctx_move", "ctx_skew", "ctx_c10_3m", "ctx_hyg_lqd_m21", "ctx_dxy_r63", "ctx_spx_dd252", "ctx_spx_rv21",
            "ctx_cu_gold_m63", "ctx_oil_r63", "ctx_nfci"]


class Data:
    def __init__(self, path=WORK / "ds.npz"):
        D = np.load(path, allow_pickle=True)
        self.__dict__.update({k: D[k] for k in D.files})
        self.n = len(self.date)
        self.year = self.date.astype("datetime64[Y]").astype(int) + 1970
        self.cmask = self.c_idx >= 0
        self.Zc = self.Zp[:, :, HIDX].astype(np.float32)               # [Q, C, 4]
        qn = list(self.qnames)
        self.qi = [qn.index(c) for c in QRY_COLS]
        self.qry_raw = self.qfeat[:, self.qi]
        self.har_raw = self.qfeat[:, [qn.index(c) for c in HAR_COLS]]
        self.onehot = np.eye(len(md.ASSETS), dtype=np.float32)[self.asset_id]
        self.known = np.isfinite(self.y).all(1) & np.isfinite(self.rv21f)
        self.rho3 = self.rho
        self.rv_over_s = self.rv21f / self.s
        self._W = None
        self._summ = None

    def plain_weights(self):
        if self._W is None:
            self._W = [mm.analog_weights(self.rho3, None, self.cmask, v, k=20) for v in range(3)]
        return self._W

    def summary(self):
        """Per view: weighted mean, std, q05, q50, q95 of the analog outcomes at horizons 10 and 21 -> [Q, 30]."""
        if self._summ is None:
            cols = []
            for v, w in enumerate(self.plain_weights()):
                for hi in (1, 3):
                    z = self.Zc[:, :, hi]
                    mu = (w * z).sum(1)
                    sd = np.sqrt(np.maximum((w * (z - mu[:, None]) ** 2).sum(1), 0))
                    q = mm.quantiles_from_weights(self.Zc[:, :, [hi]], w)[:, 0, :]
                    cols += [mu, sd, q[:, 1], q[:, 9], q[:, 17]]
            self._summ = np.column_stack(cols).astype(np.float32)
        return self._summ

    def analog_stat_features(self):
        s = self.summary()
        cols = []
        for v in range(3):
            b = v * 10
            cols += [s[:, b + 5], np.log(s[:, b + 6] + 1e-3), np.log(np.maximum(s[:, b + 9] - s[:, b + 7], 1e-3))]
        return np.column_stack(cols).astype(np.float32)


def regime_sets(d: Data):
    ap = np.nan_to_num(d.apct, nan=0.5)
    regs = {"g": np.ones(d.n, bool)}
    for r, (lo, hi) in REG_RANGE.items():
        regs[r] = (ap >= lo) & (ap < hi)
    return regs


def run(groups, years, seeds, out, trust_epochs=15, nn_epochs=30, ds="ds"):
    d = Data(WORK / f"{ds}.npz")
    t0 = time.time()
    names = [e for g in groups for e in GROUPS[g]]
    EQ = np.full((d.n, len(names), len(md.H_GRID), mm.NT), np.nan, dtype=np.float32)
    nm = {n: i for i, n in enumerate(names)}
    trust_w = np.full((d.n, d.c_idx.shape[1]), np.nan, dtype=np.float32)
    if "A" in groups:
        for i, w in enumerate(d.plain_weights()):
            EQ[:, nm[f"A{i+1}"]] = mm.quantiles_from_weights(d.Zc, w)
    regs = regime_sets(d)
    an_feats = d.analog_stat_features() if "V" in groups else None
    for k in years:
        tk = time.time()
        cutoff = np.datetime64(f"{k}-01-01") - EMBARGO
        tr = (d.date < cutoff) & d.known
        te = d.year == k
        if tr.sum() < 1500 or te.sum() == 0:
            print(f"{k}: skipped (train rows {tr.sum()}, test rows {te.sum()})")
            continue
        itr, ite = np.where(tr)[0], np.where(te)[0]
        if "T" in groups:
            sp = mm.Standardizer().fit(d.pair[itr], d.cmask[itr])
            sq = mm.Standardizer().fit(d.qry_raw[itr])
            P_all = sp(d.pair)
            P_all[~d.cmask] = 0.0
            Q_all = sq(d.qry_raw)
        if "N" in groups:
            sh = mm.Standardizer().fit(d.har_raw[itr])
            H_all = sh(d.har_raw)
        for r, sel in regs.items():
            rows = itr[sel[itr]]
            if len(rows) < 800:
                rows = itr
            if "T" in groups:
                Ws = [mm.trust_weights(mm.fit_trust(P_all[rows], Q_all[rows], d.cmask[rows], d.Zc[rows], d.y[rows], epochs=trust_epochs, seed=s)[0],
                                       P_all[ite], Q_all[ite], d.cmask[ite]) for s in range(seeds)]
                Wt = np.mean(Ws, 0)
                EQ[ite, nm[f"T_{r}"]] = mm.quantiles_from_weights(d.Zc[ite], Wt)
                if r == "g":
                    trust_w[ite] = Wt
            if "N" in groups:
                base = mm.empirical_curve(d.y[rows])
                val = d.date[rows] >= (cutoff - np.timedelta64(365, "D"))
                preds = []
                for s in range(seeds):
                    net, ep = mm.fit_scalenet_es(H_all[rows], d.y[rows], base, val, max_epochs=nn_epochs, seed=s)
                    preds.append(mm.predict_quantile(net, H_all[ite]))
                EQ[ite, nm[f"N_{r}"]] = np.mean(preds, 0)
            if "B" in groups:
                EQ[ite, nm[f"B_{r}"]] = mm.empirical_curve(d.y[rows])[None]
            if "V" in groups:
                m = mm.HarVol().fit(d.har_raw[rows], d.rv_over_s[rows], d.y[rows])
                EQ[ite, nm[f"V_{r}"]] = m.predict(d.har_raw[ite])
        if "B" in groups:
            gen = mm.empirical_curve(d.y[itr])
            for a in range(len(md.ASSETS)):
                ra, ia = itr[d.asset_id[itr] == a], ite[d.asset_id[ite] == a]
                if len(ia):
                    EQ[ia, nm["B_asset"]] = (mm.empirical_curve(d.y[ra]) if len(ra) >= 300 else gen)[None]
        if "V" in groups:
            X_an = np.column_stack([d.har_raw, an_feats])
            m = mm.HarVol().fit(X_an[itr], d.rv_over_s[itr], d.y[itr])
            EQ[ite, nm["V_an"]] = m.predict(X_an[ite])
        print(f"{k}: train {len(itr):6d} test {len(ite):5d}  {time.time()-tk:5.0f}s  (total {time.time()-t0:5.0f}s)", flush=True)
    for g in groups:
        cols = [nm[e] for e in GROUPS[g]]
        np.savez_compressed(WORK / f"eq_{out}_{g}.npz", EQ=EQ[:, cols], experts=np.array(GROUPS[g]), trust_w=trust_w if g == "T" else np.zeros(1))
    print("saved groups", groups, "->", out)


def load_eq(out, d: Data):
    EQ = np.full((d.n, len(EXPERTS), len(md.H_GRID), mm.NT), np.nan, dtype=np.float32)
    for g in "ATNBV":
        p = WORK / f"eq_{out}_{g}.npz"
        if p.exists():
            z = np.load(p, allow_pickle=True)
            for j, e in enumerate(z["experts"]):
                EQ[:, EXPERTS.index(str(e))] = z["EQ"][:, j]
    return EQ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2008-2015")
    ap.add_argument("--groups", default="A,T,N,B,V")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="dev")
    ap.add_argument("--trust-epochs", type=int, default=15)
    ap.add_argument("--nn-epochs", type=int, default=30)
    ap.add_argument("--ds", default="ds")
    a = ap.parse_args()
    y0, y1 = (int(x) for x in a.years.split("-"))
    run(a.groups.split(","), range(y0, y1 + 1), a.seeds, a.out, a.trust_epochs, a.nn_epochs, a.ds)
