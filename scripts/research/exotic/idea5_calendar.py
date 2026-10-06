# Research script (2026-10-02 exotic round, lane B, idea 5): calendar / event-time analogs. Pre-registration: RESULTS.md ("Idea 5").
# Stages: build | chain | dev | confirm. Reuses the 'ctrl' family produced by idea3_mirror.py.
import sys, argparse
from dataclasses import replace
from exo_common import *
import events as ev

TAG = "cal"
W_CAL = 0.3        # weight of the calendar similarity inside view v2 (frozen)
CAL_COLS = ["dom_sin", "dom_cos", "moy_sin", "moy_cos", "d_fomc_next", "d_fomc_prev", "n_fomc_win", "d_opex_next", "n_quad_win", "d_cpi_next", "d_month_end", "halving_phase"]


def cal_u(F: pd.DataFrame) -> np.ndarray:
    """Calendar features -> roughly unit-variance coordinates with FIXED scales (nothing is fitted)."""
    u = []
    for c in CAL_COLS:
        x = F[c].to_numpy(float)
        if c.endswith("_sin") or c.endswith("_cos"):
            u.append(x / 0.7071)
        elif c == "n_fomc_win":
            u.append((x - 1.0) / 0.6)
        elif c == "n_quad_win":
            u.append((x - 0.33) / 0.47)
        else:
            u.append((x - 0.5) / 0.2887)
    return np.column_stack(u)


def aug(u):
    D = u.shape[1]
    sq = (u ** 2).sum(1, keepdims=True)
    one = np.ones((len(u), 1))
    Q = np.hstack([u / np.sqrt(D), 1.0 - sq / (2.0 * D), one])
    L = np.hstack([u / np.sqrt(D), one, -sq / (2.0 * D)])
    return Q, L


def build_cal_library(panels):
    lib_r = mp.build_library(panels)
    G = len(lib_r.date)
    is_crypto = np.isin(np.array(md.ASSETS)[np.clip(lib_r.row_asset, 0, None)], list(ev.CRYPTO)) & (lib_r.row_asset >= 0)
    F = ev.calendar_features(pd.DatetimeIndex(lib_r.date.astype("datetime64[ns]")), is_crypto)
    u = cal_u(F)
    pad = lib_r.row_asset < 0
    u[pad] = 0.0
    Qc, Lc = aug(u)
    # v1: shipped price shape (gated below); v2: shipped indicator view blended with the calendar similarity; v3: the calendar alone
    Q1, L1 = lib_r.desc["v1"]
    Q2, L2_ = lib_r.desc["v2"]
    w = W_CAL
    Q2b = np.hstack([np.sqrt(1 - w) * Q2, np.sqrt(w) * Qc]).astype(np.float32)
    L2b = np.hstack([np.sqrt(1 - w) * L2_, np.sqrt(w) * Lc]).astype(np.float32)
    desc = {"v1": (Q1, L1), "v2": (Q2b, L2b), "v3": (Qc.astype(np.float32), Lc.astype(np.float32))}
    valid = np.column_stack([lib_r.valid[:, 0], lib_r.valid[:, 1], ~pad])
    sig = {"nf": F["n_fomc_win"].to_numpy(int), "nq": F["n_quad_win"].to_numpy(int), "hb": F["halving_bucket"].to_numpy(int)}
    return lib_r, replace(lib_r, desc=desc, valid=valid), sig, F


def make_gate(sig):
    nf = torch.as_tensor(sig["nf"], device=DEVICE); nq = torch.as_tensor(sig["nq"], device=DEVICE); hb = torch.as_tensor(sig["hb"], device=DEVICE)
    def allow(vi, qb):
        if vi != 0:
            return None
        same = (nf[qb][:, None] == nf[None, :]) & (nq[qb][:, None] == nq[None, :])
        compat = (hb[qb][:, None] < 0) | (hb[None, :] < 0) | (hb[qb][:, None] == hb[None, :])
        return same & compat
    return allow


def stage_build():
    t0 = time.time()
    d, ship = load_base()
    panels = build_panels()
    lib_r, lib, sig, F = build_cal_library(panels)
    print(f"calendar library built ({time.time()-t0:.0f}s); FOMC-in-window counts {np.bincount(sig['nf'][lib_r.row_asset >= 0])}, quad {np.bincount(sig['nq'][lib_r.row_asset >= 0])}", flush=True)
    q_rows = query_rows(lib_r, d)
    views = real_views(lib)
    allow = make_gate(sig)
    c_row, rho, rank, pair = retrieve_general(lib, views, q_rows, allow=allow, verbose=True)
    worst = assert_causal(d, lib, c_row)
    ok = c_row >= 0
    print(f"  candidates per query {ok.sum(1).mean():.1f}; min age {worst} days", flush=True)
    ds = build_dataset(d, lib, c_row, rho, pair, POOL_PAIR_FEATURES)
    save_candidates(TAG, ds)
    dev_rows = np.where(d.year <= 2015)[0]
    c2, rho2, _, _ = retrieve_general(lib, views, q_rows[dev_rows], allow=allow, known_days=-30, require_finished=False)
    ok2 = c2 >= 0
    cj = np.where(ok2, c2, 0)
    Zp = lib.zpath[cj].copy(); Zp[~ok2] = np.nan
    leaky = mm.quantiles_from_weights(Zp[:, :, [h - 1 for h in md.H_GRID]].astype(np.float32), mm.analog_weights(rho2, None, ok2, 1, k=20))
    full = np.full((d.n, 4, mm.NT), np.nan, dtype=np.float32); full[dev_rows] = leaky
    np.savez_compressed(EXWORK / f"canary_{TAG}_A2.npz", curves=full)
    print(f"build done ({time.time()-t0:.0f}s)", flush=True)


def stage_chain():
    d, ship = load_base()
    if not (EXWORK / f"eq_{TAG}.npz").exists():
        run_family(load_dataset(TAG, d), TAG)


def stage_dev():
    d, ship = load_base()
    canary_report(d, ship, EXWORK / f"canary_{TAG}_A2.npz", "calendar retrieval")
    dev_family(d, ship, ["ctrl", TAG], TAG)


def stage_confirm():
    d, ship = load_base()
    confirm_family(d, ship, ["ctrl", TAG], TAG, EXWORK / "idea5_confirmation.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    a = ap.parse_args()
    {"build": stage_build, "chain": stage_chain, "dev": stage_dev, "confirm": stage_confirm}[a.stage]()
