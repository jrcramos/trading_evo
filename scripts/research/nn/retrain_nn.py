"""
Networks in the app's Retrain (2026-12-11, user: "When an asset is trained then it should train network and evolved and pick the
best"). scripts/research/evo/retrain_pick.py runs this after the evolution's group test and chooser (train_assets --groups-test,
evo_choose.m), on the same fresh datasets:

  1. per asset, every form of RETRAIN_FORMS: 12 networks trained by Adam on the evolution's own objective, the worse of the train
     and validation fair scores (nn_adam.py: the score becomes FLAT / LONG / SHORT by the evolved strategy's exact rule);
  2. each form's candidates as evo_choose.m makes the evolution's: the best single network by its worse of train and validation,
     the average position of the networks passing train and validation, the average of all 12. Every network is first written on
     the inputs in float64 (nn_adam.net_layers, a family set's map folded in) and its positions recomputed by the app's engine
     (core/evo_strategy.member_raw), so each score is that of what the app would trade;
  3. ONE chooser over the evolution's candidates (runs/choose_<ASSET>.csv, MATLAB) and the networks', by evo_choose.m's rule: a
     candidate is eligible when it passes the fair bar on train, validation AND test; the eligible one with the best WORST score of
     the three wins; a passing live strategy stays unless an eligible candidate beats it; when nothing passes, the best worst score
     is picked, flagged as failing (retrain_pick.py then keeps the live one). The live strategy is scored here, in Python, whatever
     its kind (evo_choose.m cannot score a network);
  4. when a network wins: its strategy file, written only when the app's engine on the research features gives the same position
     as the training on every day (runs/choose_<ASSET>_network.json and _network_daily.csv).

    python -m scripts.research.nn.retrain_nn AMD BTC --seed 7        steps 1-4 (retrain_pick.py runs it)
    python -m scripts.research.nn.retrain_nn --export AMD            the staged network to models/evo/AMD.json (retrain_pick.py)
Writes runs/choose_<ASSET>_combined.json (every candidate of both kinds and the decision), which retrain_pick.py reads, and
scripts/research/_work/nn/retrain/<ASSET>_seed<S>.csv (every network candidate).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.research.nn import nn_adam as nn                 # noqa: E402

RUNS = nn.RUNS
OUT = nn.OUT / "retrain"

# The forms a Retrain trains: those whose average of 12 beat 1x hold on the test years for at least 6 of the 21 assets in either
# seed of the 2026-12-11 comparison (_work/nn/report.md). Left out: lin_all (5 / 5), mlp_all (4 / 4), mlp_set (4 / 4), pca16_lin
# (5 / 5), pca90_mlp (3 / 3) and pca90_mlp_ft (2 / 3): the many-weight forms fit their training years and lose on the test years.
RETRAIN_FORMS = ["lin_set", "lin_all_d80", "lin_rand32", "mlp_all_d80", "mlp_all_d90", "mlp_rand16", "mlp_rand48", "mlp_set_d80",
                 "pca16_mlp"]
CHECK_TOL = 1e-6                    # largest position gap allowed between the app's engine and the training (export_strategies.py)


def combined_path(asset: str) -> Path:
    return RUNS / f"choose_{asset}_combined.json"


def network_path(asset: str) -> Path:
    return RUNS / f"choose_{asset}_network.json"


def network_daily_path(asset: str) -> Path:
    return RUNS / f"choose_{asset}_network_daily.csv"


# ----------------------------------------------------------------------------------------------------------------------------------
# Networks on the inputs
# ----------------------------------------------------------------------------------------------------------------------------------

def to_inputs(asset: str, layers: dict, dd: dict, d: dict) -> dict:
    """The networks' layers (nn_adam.net_layers, on the columns of dd, the data they were trained on) written on the inputs of d,
    the asset's input dataset: a column selection for an input set, the family map (Zf = Z A + c, evo_build_families.m) for a
    family set. Same raw scores."""
    col = {n: i for i, n in enumerate(d["names"])}
    F, Fd = len(d["names"]), len(dd["names"])
    M = np.zeros((F, Fd))
    m0 = np.zeros(Fd)
    if all(n in col for n in dd["names"]):
        for j, n in enumerate(dd["names"]):
            M[col[n], j] = 1.0
    else:                                                               # one column per input family
        S = sio.loadmat(nn.DATA_FAM / f"{asset}_evo.mat", squeeze_me=True)
        fam = [str(x).strip() for x in np.ravel(S["feature_names"])]
        src = [str(x).strip() for x in np.ravel(S["fam_src_names"])]
        A = np.atleast_2d(np.asarray(S["fam_A"], float))
        c = np.ravel(S["fam_c"]).astype(float)
        fcol = {n: i for i, n in enumerate(fam)}
        sel = [fcol[n] for n in dd["names"]]
        Asel = A[:, sel]
        lost = [n for i, n in enumerate(src) if n not in col and np.any(Asel[i] != 0)]
        if lost:
            raise RuntimeError(f"{asset}: family inputs missing from the input dataset: {lost[:3]}")
        for i, n in enumerate(src):
            if n in col:
                M[col[n]] += Asel[i]
        m0 = c[sel]
    if layers["hidden"]:
        W1 = layers["W1"]
        return {"hidden": True, "W1": np.einsum("fj,ejh->efh", M, W1), "b1": layers["b1"] + np.einsum("j,ejh->eh", m0, W1),
                "W2": layers["W2"], "b": layers["b"]}
    w = layers["w"]
    return {"hidden": False, "w": w @ M.T, "bias": layers["bias"] + w @ m0}


def member(full: dict, e: int, used: np.ndarray | None = None, Ztrain: np.ndarray | None = None) -> dict:
    """Network e of a form's layers on the inputs as the app's member (core/evo_strategy.member_raw): {"net": ...} or the linear
    {"w", "bias"} (w scaled to sqrt(inputs), the evolved strategy's layout). used: the inputs kept (default all); Ztrain: train-year
    inputs for a network's average effect (core/evo_explain.structure)."""
    idx = np.arange(full["W1"].shape[1] if full["hidden"] else full["w"].shape[1]) if used is None else used
    if full["hidden"]:
        W1, b1, W2, b = full["W1"][e][idx], full["b1"][e], full["W2"][e], float(full["b"][e])
        m = {"net": {"W1": W1.tolist(), "b1": b1.tolist(), "W2": W2.tolist(), "b": b}}
        if Ztrain is not None:
            from core.evo_strategy import _gelu_slope
            slope = (_gelu_slope(Ztrain[:, idx] @ W1 + b1) * W2).mean(axis=0)       # mean d raw / d z over the train days
            m["effect"] = [round(float(v), 8) for v in W1 @ slope]
        return m
    return {"w": [float(v) for v in full["w"][e][idx] * math.sqrt(len(idx))], "bias": float(full["bias"][e])}


def member_positions(full: dict, rec: dict, d: dict) -> np.ndarray:
    """Positions (T x E, float64) of every network of a form, by the app's engine on the dataset's inputs."""
    from core.evo_strategy import member_raw
    E = len(rec["dead_band"])
    raw = np.column_stack([member_raw(member(full, e), d["Z"]) for e in range(E)])
    return nn.exact_positions(raw, rec["dead_band"], rec["gain"], rec["smoothing"], d["lev"])


def form_candidates(form: str, d: dict, P: np.ndarray) -> list[dict]:
    """evo_choose.m's candidates of one form's networks: best single by its worse of train and validation (nn_adam.candidates'
    criterion), average of those passing train and validation (2 or more, as evo_choose.m), average of all."""
    s = nn.fair_scores(d, P)
    crit = s["sc"][:2].min(axis=0) - 10 * np.maximum(0, s["pen"][:2] - nn.CFG["dd_tol"]).max(axis=0)
    out = [{"name": f"nn {form} best", "form": form, "idx": [int(np.argmax(crit))]}]
    tv = np.flatnonzero(s["passes_tv"])
    if len(tv) >= 2:
        out.append({"name": f"nn {form} avg_pass_train_val", "form": form, "idx": [int(i) for i in tv]})
    out.append({"name": f"nn {form} avg_all", "form": form, "idx": list(range(P.shape[1]))})
    for c in out:
        c["P"] = P[:, c["idx"]].mean(axis=1)
    return out


def score_row(name: str, kind: str, d: dict, P: np.ndarray, members: int) -> dict:
    s = nn.fair_scores(d, P[:, None])
    row = {"candidate": name, "kind": kind, "members": members, "passes": bool(s["passes"][0]),
           "worst": float(s["sc"][:, 0].min())}
    for i, r in enumerate(("train", "validation", "test")):
        row[f"score_{r}"] = float(s["sc"][i, 0])
        row[f"growth_{r}"] = float(math.expm1(s["g"][i, 0]) * 100)
        row[f"hold_{r}"] = float(math.expm1(s["hold"][i, 0]) * 100)
        row[f"deeper_fall_{r}"] = float(s["pen"][i, 0])
    return row


# ----------------------------------------------------------------------------------------------------------------------------------
# The evolution's candidates, the live strategy and the chooser
# ----------------------------------------------------------------------------------------------------------------------------------

def evolved_rows(asset: str) -> list[dict]:
    """evo_choose.m's candidates of the asset (runs/choose_<ASSET>.csv), its live row included when it scored one."""
    f = RUNS / f"choose_{asset}.csv"
    if not f.exists():
        return []
    rows = []
    for _, c in pd.read_csv(f).iterrows():
        row = {"candidate": str(c["candidate"]), "kind": "live" if c["candidate"] == "live" else "evolved",
               "members": int(c["members"]), "passes": str(c["passes_fair_bar"]).strip().lower() in ("1", "true"),
               "worst": float(c["worst"]), "source": "MATLAB"}
        for r in ("train", "validation", "test"):
            row[f"score_{r}"] = float(c[f"score_{r}"])
            row[f"growth_{r}"] = float(c[f"growth_{r}"])
            row[f"deeper_fall_{r}"] = float(c[f"deeper_fall_{r}"])
        rows.append(row)
    return rows


def live_row(asset: str, d: dict) -> dict | None:
    """The live strategy (models/evo/<ASSET>.json, either kind) scored by the app's engine on the research features."""
    from core import evo_strategy
    P = nn.live_positions(asset, d)
    if P is None:
        return None
    st = evo_strategy.load_strategy(asset) or {}
    row = score_row("live", "live", d, P, len(st.get("members") or [st]))
    row["source"] = "Python"
    row["live_kind"] = "network" if evo_strategy.is_network(st) else (st.get("kind") or "evolved")
    return row


def choose(cands: list[dict]) -> dict | None:
    """evo_choose.m's rule over every candidate (dicts with candidate, passes, worst; 'live' = the strategy the app trades now)."""
    live = next((c for c in cands if c["candidate"] == "live"), None)
    live_ok = live is not None and live["passes"]
    elig = [c for c in cands if c["passes"] and c["candidate"] != "live"]
    if elig:
        best = max(elig, key=lambda c: c["worst"])
        return live if live_ok and live["worst"] >= best["worst"] else best
    if live_ok:
        return live
    if not cands:
        return None
    best = max(cands, key=lambda c: c["worst"])                        # best so far, failing the bar
    return live if live is not None and live["worst"] >= best["worst"] else best


# ----------------------------------------------------------------------------------------------------------------------------------
# The strategy file of a network
# ----------------------------------------------------------------------------------------------------------------------------------

def strategy_of(asset: str, cand: dict, full: dict, rec: dict, d: dict, seed: int, passes: bool) -> dict:
    """The app's strategy file of a network candidate: its networks on the inputs any of them uses, frozen train mean / sd per
    input (prep_evo_data.build, as export_strategies.py), the rule's settings per member, its record."""
    from core import app_settings
    from scripts.research.evo import prep_evo_data as prep
    idx = cand["idx"]
    if full["hidden"]:
        used = np.flatnonzero(np.any(np.abs(full["W1"][idx]) > 0, axis=(0, 2)))
    else:
        used = np.flatnonzero(np.any(np.abs(full["w"][idx]) > 0, axis=0))
    names = [d["names"][i] for i in used]
    b = prep.build(asset, app_settings.load())
    col = {n: i for i, n in enumerate(b["feature_names"])}
    bi = [col[n] for n in names]
    Ztrain = d["Z"][d["role"] == 1]
    members = []
    for e in idx:
        m = member(full, e, used, Ztrain)
        m.update(dead_band=float(rec["dead_band"][e]), gain=float(rec["gain"][e]), smoothing=float(rec["smoothing"][e]))
        members.append(m)
    spec = nn.FORMS[cand["form"]]
    strat = {
        "asset": asset, "created": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "source_run": f"retrain_nn seed {seed}",
        "kind": "network", "candidate": cand["name"],
        "network": {"form": cand["form"], "hidden_units": int(spec["hidden"]), "members": len(idx), "trained_by": "Adam",
                    "inputs_per_network": None if spec["k"] is None else int(spec["k"]), "pca": spec.get("pca"),
                    "input_set": nn.evo_set(asset)["set"] if spec.get("set") else "all", "forms_tried": RETRAIN_FORMS},
        "feature_names": names, "emax": float(nn.CFG["Emax"]), "lev": float(d["lev"]),
        "mu": [float(v) if np.isfinite(v) else 0.0 for v in b["mu"][bi]],
        "sd": [float(v) if np.isfinite(v) else 0.0 for v in b["sd"][bi]],
        "good": [bool(v) for v in b["good"][bi]],
        "members": members,
        "passes_fair_bar": bool(passes),
        "input_groups": sorted({n.split("_")[0] for n in names if n.startswith(("ast_", "cal_", "xm_"))}),
    }
    strat["max_leverage"] = strat["emax"] * strat["lev"]
    strat["stats"] = nn.record(d, cand["P"])
    return json.loads(json.dumps(strat))


def app_check(asset: str, strat: dict, dates: list, P: np.ndarray) -> tuple[bool, float, int]:
    """The app's engine (core/evo_strategy.positions) on the research features against the positions P on the dataset's days:
    (same on every day within CHECK_TOL, largest gap, days compared)."""
    from core import app_settings, evo_strategy
    from scripts.research.evo import prep_evo_data as prep
    frame, _ = prep.feature_frame(asset, app_settings.load())
    py = evo_strategy.positions(strat, frame)["position"]
    both = pd.concat([py.rename("py"), pd.Series(P, index=dates, name="tr")], axis=1, join="inner")
    gap = float((both.py - both.tr).abs().max()) if len(both) else float("inf")
    return len(both) == len(dates) and gap <= CHECK_TOL, gap, len(both)


# ----------------------------------------------------------------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------------------------------------------------------------

def run(assets: list[str], seed: int, forms: list[str], device_name: str | None = None, hp: dict | None = None) -> dict:
    torch = nn._torch()
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    OUT.mkdir(parents=True, exist_ok=True)
    for a in assets:                                                    # never a decision of an earlier retrain
        for f in (combined_path(a), network_path(a), network_daily_path(a)):
            f.unlink(missing_ok=True)
    print(f"Networks: {', '.join(assets)} | seed {seed} | {len(forms)} forms x {nn.TRAIN['members']} networks | {device}", flush=True)
    D = nn.prepare({a: nn.load_dataset(a) for a in sorted(set(assets) | {"BTC"})})
    out = {}
    for ai, asset in enumerate(assets):
        t0 = time.time()
        d = D[asset]
        print(f"{asset}: {d['Z'].shape[0]} days x {d['Z'].shape[1]} inputs; evolution input set {nn.evo_set(asset)['set']}", flush=True)
        net_cands, trained, rows = [], {}, []
        for fi, form in enumerate(forms):
            ts = time.time()
            dd = nn.set_dataset(asset, d) if nn.FORMS[form].get("set") else d
            P32, rec = nn.train_form(dd, form, seed + 1000 * fi + 17 * ai, device, hp=hp)
            full = to_inputs(asset, rec["layers"], dd, d)
            P = member_positions(full, rec, d)
            gap = float(np.abs(P - P32).max())
            trained[form] = (full, rec)
            best = None
            for c in form_candidates(form, d, P):
                row = score_row(c["name"], "network", d, c["P"], len(c["idx"]))
                row["form"] = form
                rows.append(row)
                net_cands.append({**c, "row": row})
                best = row if best is None or row["worst"] > best["worst"] else best
            print(f"   {form:12s} {time.time() - ts:5.1f}s  best candidate {best['candidate'].split()[-1]:18s} worst {best['worst']:+.3f} "
                  f"{'PASS' if best['passes'] else 'fail'}  test {best['growth_test']:+7.1f}%/yr vs hold {best['hold_test']:+7.1f}"
                  f"  (float64 = network within {gap:.0e})", flush=True)
        pd.DataFrame(rows).to_csv(OUT / f"{asset}_seed{seed}.csv", index=False)

        evo = [r for r in evolved_rows(asset) if r["candidate"] != "live"]
        lv = live_row(asset, d)
        if lv is None:                                                  # MATLAB's live row, if it scored one
            lv = next((r for r in evolved_rows(asset) if r["candidate"] == "live"), None)
        pool = ([lv] if lv else []) + evo + [c["row"] for c in net_cands]
        dec = {"asset": asset, "seed": seed, "forms": forms, "decided": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "candidates": sorted(pool, key=lambda r: -r["worst"]), "network_file": None, "check": None}
        while True:
            pick = choose(pool)
            if pick is None or pick["kind"] != "network":
                break
            c = next(x for x in net_cands if x["row"] is pick)
            full, rec = trained[c["form"]]
            strat = strategy_of(asset, c, full, rec, d, seed, pick["passes"])
            ok, gap, n = app_check(asset, strat, d["dates"], c["P"])
            dec["check"] = {"candidate": pick["candidate"], "ok": ok, "largest_gap": gap, "days": n, "of_days": len(d["dates"])}
            if ok:
                network_path(asset).write_text(json.dumps(strat), encoding="utf-8")
                pd.DataFrame({"date": d["dates"], "position": c["P"]}).to_csv(network_daily_path(asset), index=False)
                dec["network_file"] = str(network_path(asset))
                break
            print(f"   {pick['candidate']}: the app's engine differs from the training (largest gap {gap:.1e} on {n} of "
                  f"{len(d['dates'])} days): left out", flush=True)
            pool = [r for r in pool if r is not pick]
        bests = {k: max((r for r in pool if r["kind"] == k), key=lambda r: r["worst"], default=None) for k in ("evolved", "network")}
        dec.update(pick=pick["candidate"] if pick else None, pick_kind=pick["kind"] if pick else None,
                   pick_passes=pick["passes"] if pick else None, pick_worst=pick["worst"] if pick else None,
                   live_worst=lv["worst"] if lv else None, live_passes=lv["passes"] if lv else None,
                   live_kind=(lv or {}).get("live_kind"),
                   best_evolved=bests["evolved"], best_network=bests["network"])
        combined_path(asset).write_text(json.dumps(dec, indent=1), encoding="utf-8")
        out[asset] = dec
        fmt = lambda r: "none" if r is None else f"{r['candidate']} worst {r['worst']:+.3f} {'PASS' if r['passes'] else 'fail'}"  # noqa: E731
        print(f"   {asset}: best evolved {fmt(bests['evolved'])} | best network {fmt(bests['network'])} | live {fmt(lv)}\n"
              f"   {asset}: PICK {fmt(pick)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return out


def export(asset: str) -> int:
    """The staged network strategy to models/evo/<ASSET>.json, after the app's engine is checked again on today's research features
    against the positions it was chosen on (as export_strategies.py does for the evolution's)."""
    from core import evo_strategy
    f, fd = network_path(asset), network_daily_path(asset)
    if not f.exists() or not fd.exists():
        print(f"{asset}: no staged network strategy ({f.name})")
        return 1
    strat = json.loads(f.read_text(encoding="utf-8"))
    daily = pd.read_csv(fd)
    ok, gap, n = app_check(asset, strat, daily["date"].astype(str).tolist(), daily["position"].to_numpy(float))
    if not ok:
        print(f"{asset}: NOT WRITTEN, the app's positions differ from the chosen network's (largest gap {gap:.2e} on {n} of "
              f"{len(daily)} days)")
        return 1
    evo_strategy.STRATEGY_DIR.mkdir(parents=True, exist_ok=True)
    evo_strategy.strategy_path(asset).write_text(json.dumps(strat), encoding="utf-8")
    print(f"{asset}: written, network {strat['candidate']} ({len(strat['members'])} member(s), {len(strat['feature_names'])} inputs), "
          f"app = training on {n} days (largest gap {gap:.1e})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("assets", nargs="+")
    ap.add_argument("--seed", type=int, default=int(time.time()) % 100000)
    ap.add_argument("--forms", nargs="*", default=RETRAIN_FORMS, choices=list(nn.FORMS))
    ap.add_argument("--device", default=None)
    ap.add_argument("--export", action="store_true", help="write the staged network of each named asset to models/evo")
    ap.add_argument("--steps", type=int, default=None, help="Adam steps (default nn_adam.TRAIN: 800); fewer for a quick trial")
    a = ap.parse_args(argv)
    assets = [x.strip().upper() for x in a.assets if x.strip()]
    if a.export:
        return max(export(x) for x in assets)
    run(assets, a.seed, a.forms, a.device, {"steps": a.steps} if a.steps is not None else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
