# Research script (2026-10-02 exotic round, lane B, idea 8): other similarity families (wavelet, DTW, topological). Pre-registration: RESULTS.md ("Idea 8").
# Stages: build | chain | dev | confirm. Reuses the 'ctrl' family produced by idea3_mirror.py.
import sys, argparse
from dataclasses import replace
from exo_common import *
import similarity_families as sf

TAG = "sim"


def to_rows(lib, panels, per_asset, dim, dtype=np.float32):
    """Per-asset arrays [N, dim] (+ valid [N]) -> library layout [G, dim] (+ valid [G]); padding rows invalid."""
    G = len(lib.date)
    A = np.zeros((G, dim), dtype)
    V = np.zeros(G, bool)
    for a in md.ASSETS:
        lo, hi = lib.seg[a]
        X, ok = per_asset[a]
        A[lo:hi] = X
        V[lo:hi] = ok
    return A, V


def build_sim_library(panels):
    lib_r = mp.build_library(panels)
    wav = {a: sf.wavelet_descriptor(panels[a]) for a in md.ASSETS}
    top = {a: sf.topo_descriptor(panels[a]) for a in md.ASSETS}
    zn = {a: sf.znorm_windows(panels[a]) for a in md.ASSETS}
    Dw, Vw = to_rows(lib_r, panels, wav, 31)
    Pt, Vt = to_rows(lib_r, panels, top, 14)
    Zw, Vz = to_rows(lib_r, panels, zn, md.WIN, np.float64)
    Qt, Lt, _ = sf.fixed_scale_view(Pt, Vt)
    v1_pearson = (lib_r.desc["v1"][0], lib_r.desc["v1"][1], lib_r.valid[:, 0])
    dtw = sf.DtwView(lib_r, Zw, Vz, v1_pearson)
    desc = dict(lib_r.desc)
    desc["v1"] = (Dw, Dw); desc["v2"] = (Dw, Dw); desc["v3"] = (Qt, Lt)          # v2 is replaced by the custom DTW view in the retrieval call
    valid = np.column_stack([Vw, Vz, Vt])
    return lib_r, replace(lib_r, desc=desc, valid=valid), dtw


def stage_build():
    t0 = time.time()
    d, ship = load_base()
    panels = build_panels()
    lib_r, lib, dtw = build_sim_library(panels)
    print(f"similarity library built ({time.time()-t0:.0f}s); valid share per view {lib.valid[lib_r.row_asset >= 0].mean(0).round(3)}", flush=True)
    q_rows = query_rows(lib_r, d)
    views = [real_views(lib)[0], dtw, real_views(lib)[2]]
    c_row, rho, rank, pair = retrieve_general(lib, views, q_rows, verbose=True)
    worst = assert_causal(d, lib, c_row)
    ok = c_row >= 0
    print(f"  candidates per query {ok.sum(1).mean():.1f}; min age {worst} days; mean rho per view {np.nanmean(rho, (0, 1)).round(3)}", flush=True)
    ds = build_dataset(d, lib, c_row, rho, pair, POOL_PAIR_FEATURES)
    save_candidates(TAG, ds)
    dev_rows = np.where(d.year <= 2015)[0]
    c2, rho2, _, _ = retrieve_general(lib, views, q_rows[dev_rows], known_days=-30, require_finished=False)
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
    canary_report(d, ship, EXWORK / f"canary_{TAG}_A2.npz", "similarity retrieval")
    dev_family(d, ship, ["ctrl", TAG], TAG)


def stage_confirm():
    d, ship = load_base()
    confirm_family(d, ship, ["ctrl", TAG], TAG, EXWORK / "idea8_confirmation.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    a = ap.parse_args()
    {"build": stage_build, "chain": stage_chain, "dev": stage_dev, "confirm": stage_confirm}[a.stage]()
