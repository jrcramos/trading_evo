# Research script (2026-10-02 exotic round, lane B, idea 4): joint 9-asset state analogs. Pre-registration: RESULTS.md ("Idea 4").
# Stages: build | chain | dev | confirm. Reuses the 'ctrl' family produced by idea3_mirror.py (shipped candidates re-retrieved by the GPU code).
import sys, argparse
from dataclasses import replace
from exo_common import *
import joint_state as js

TAG = "joint"


def build_joint_library(panels):
    lib_r = mp.build_library(panels)
    cal, raw = js.raw_state(panels)
    pst = js.percentile_state(raw)
    desc_t = js.descriptors(pst)
    G = len(lib_r.date)
    desc, valid = {}, np.zeros((G, 3), bool)
    for vi, v in enumerate(mp.VIEWS):
        Qt, Lt, vt = desc_t[v]
        Q = np.zeros((G, Qt.shape[1]), np.float32); L = np.zeros_like(Q)
        for a in md.ASSETS:
            p = panels[a]
            lo, hi = lib_r.seg[a]
            si = js.row_index(cal, p.dates.values)
            ok = si >= 0
            sj = np.where(ok, si, 0)
            Q[lo:hi] = np.where(ok[:, None], Qt[sj], 0.0)
            L[lo:hi] = np.where(ok[:, None], Lt[sj], 0.0)
            valid[lo:hi, vi] = ok & vt[sj]
        desc[v] = (Q, L)
    return lib_r, replace(lib_r, desc=desc, valid=valid)


def stage_build():
    t0 = time.time()
    d, ship = load_base()
    panels = build_panels()
    print("panels check (max rel err s, max abs err qfeat, max err y):", {k: tuple(round(x, 6) for x in v) for k, v in check_panels(d, panels).items()}, flush=True)
    lib_r, lib = build_joint_library(panels)
    print(f"joint library built ({time.time()-t0:.0f}s); valid share per view: {lib.valid[lib_r.row_asset >= 0].mean(0).round(3)}", flush=True)
    q_rows = query_rows(lib_r, d)
    views = real_views(lib)
    qvalid = lib.valid[q_rows]
    print("queries with a valid state in each view:", qvalid.mean(0).round(3), flush=True)
    c_row, rho, rank, pair = retrieve_general(lib, views, q_rows, m_own=M_OWN, m_pool=0, verbose=True)
    worst = assert_causal(d, lib, c_row)
    ok = c_row >= 0
    print(f"  candidates per query {ok.sum(1).mean():.1f}; min age {worst} days; share same asset {(lib.row_asset[np.where(ok, c_row, 0)] == lib.row_asset[q_rows][:, None])[ok].mean():.3f}", flush=True)
    ds = build_dataset(d, lib, c_row, rho, pair, POOL_PAIR_FEATURES)
    save_candidates(TAG, ds)
    # canary: candidates from the FUTURE (cutoff -30 days), development queries only
    dev_rows = np.where(d.year <= 2015)[0]
    c2, rho2, _, _ = retrieve_general(lib, views, q_rows[dev_rows], m_own=M_OWN, m_pool=0, known_days=-30, require_finished=False)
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
    canary_report(d, ship, EXWORK / f"canary_{TAG}_A2.npz", "joint-state retrieval")
    dev_family(d, ship, ["ctrl", TAG], TAG)


def stage_confirm():
    d, ship = load_base()
    confirm_family(d, ship, ["ctrl", TAG], TAG, EXWORK / "idea4_confirmation.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    a = ap.parse_args()
    {"build": stage_build, "chain": stage_chain, "dev": stage_dev, "confirm": stage_confirm}[a.stage]()
