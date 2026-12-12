"""
scripts/research/nn/nn_adam.py: networks trained with Adam that trade by the evolved strategy's own rule, on its data and fair bar.
The scorer must be MATLAB's (evo_fair_scores_pos.m), the positions exactly core/evo_strategy.positions (flat inside the dead-band,
capped at the top size), the rule's settings inside the evolution's box, and a linear network an evolved strategy the app can trade.
Runs on the CPU; skipped without torch.
"""

import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from scripts.research.nn import nn_adam as M  # noqa: E402

CPU = torch.device("cpu")


def _synthetic(T=1500, F=12, seed=0, signal=0.0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((T, F))
    r = 0.012 * rng.standard_normal(T) + signal * np.sign(Z[:, 0])
    lo = np.minimum(0, r) - np.abs(0.01 * rng.standard_normal(T))
    hi = np.maximum(0, r) + np.abs(0.01 * rng.standard_normal(T))
    lo[::97] = -0.3                                                         # a few deep intraday moves: liquidations at high size
    hi[::89] = 0.3
    year = np.repeat(np.arange(T // 250 + 1), 250)[:T]
    role = np.where(year % 3 == 2, 3, np.where(year % 3 == 1, 2, 1))       # interleaved year roles, as the year permutation gives
    dd = np.where(np.arange(T) % 5 == 4, 3.0, 1.0)
    yrs = np.array([dd[role == k].sum() / 365.25 for k in (1, 2, 3)])
    dates = [str(x.date()) for x in pd.bdate_range("2000-01-03", periods=T)]
    return {"asset": "SYN", "Z": Z, "names": [f"x{i}" for i in range(F)], "r": r, "lo": lo, "hi": hi, "dd": dd, "role": role,
            "fund": 0.0002, "yrs": yrs, "dates": dates, "lev": 0.5}


def test_ema_matches_matlab_filter():
    from scipy.signal import lfilter
    rng = np.random.default_rng(1)
    s = rng.standard_normal((3, 600))
    al = np.array([0.0, 0.3, 0.97])                                         # up to the top of the evolution's box
    got = M.ema(torch.tensor(s), torch.tensor(al)).numpy()
    for i, a in enumerate(al):
        want = lfilter([1 - a], [1, -a], s[i])
        assert np.abs(got[i] - want).max() < 1e-4 * (1 + np.abs(want).max())


def test_exact_torch_score_equals_numpy_scorer():
    d = _synthetic()
    rng = np.random.default_rng(2)
    P = np.clip(rng.standard_normal((5, len(d["r"]))) * 2, -4, 4) * d["lev"] * 2   # sizes up to 4x: some liquidated days
    P[0] = 0.0                                                                      # flat
    P[1] = d["lev"] * 4                                                             # always long at the top size
    want = M.fair_scores(d, P.T)
    td = M.TorchData(d, CPU)
    Pt = torch.tensor(P, dtype=torch.float32)
    for i, role in enumerate((1, 2, 3)):
        sc, pen = M.torch_fair(td, Pt, role, smooth=False)
        assert np.allclose(sc.numpy(), want["sc"][i], atol=2e-4), (role, sc.numpy(), want["sc"][i])
        assert np.allclose(pen.numpy(), want["pen"][i], atol=2e-4)


def test_numpy_scorer_matches_matlab_where_its_output_exists():
    try:
        worst = M.check_scorer(verbose=False)
    except (RuntimeError, FileNotFoundError, KeyError) as e:
        pytest.skip(f"no evo_choose.m output to compare with ({e})")
    assert worst < 1e-9


def test_rule_is_the_evolved_strategys_flat_long_short():
    """Flat (exactly 0) while |score| is inside the dead-band, LONG / SHORT outside it, never above the top size."""
    raw = np.array([0.0, 0.05, -0.05, 0.3, -0.3, 5.0, -5.0])[:, None]
    P = M.exact_positions(raw, dead_band=0.1, gain=2.0, smoothing=0.0, lev=0.5)[:, 0]
    assert list(P[:3]) == [0.0, 0.0, 0.0]
    assert np.isclose(P[3], 2.0 * 0.2 * 0.5) and np.isclose(P[4], -P[3])
    assert np.isclose(P[5], M.CFG["Emax"] * 0.5) and np.isclose(P[6], -P[5])


def test_network_positions_are_the_exact_rule_and_stay_in_the_box():
    d = _synthetic(T=700, F=8)
    for hidden, k in ((0, None), (16, 3)):
        masks = torch.ones(4, 8)
        if k:
            masks[:, k:] = 0
        net = M.Ensemble(8, 4, hidden, masks, CPU, seed=3)
        with torch.no_grad():
            for v in net.p.values():
                v.mul_(50)                                                  # huge values: settings and positions must stay bounded
            th, gain, al = net.settings()
            Z = torch.tensor(d["Z"], dtype=torch.float32)
            Pt = net.positions(Z, d["lev"], train=False).double().numpy().T
        P = net.exact(Z, d["lev"])
        assert (th >= 0).all() and (th <= M.BOX["dead_band"]).all()
        assert (gain >= 0).all() and (gain <= M.BOX["gain"]).all()
        assert (al >= 0).all() and (al <= M.BOX["smoothing"]).all()
        assert float(np.abs(P).max()) <= M.CFG["Emax"] * d["lev"] + 1e-9
        assert np.abs(Pt - P).max() < 1e-3                                  # training-time rule = the exact one


def test_linear_network_is_an_evolved_strategy_the_app_trades_identically():
    """The linear form's weights, bias and settings written as a strategy file: core/evo_strategy.positions gives the same days."""
    from core import evo_strategy
    d = _synthetic(T=600, F=6, seed=4)
    P, rec = M.train_form(d, "lin_all", seed=5, device=CPU, hp={"members": 2, "steps": 20})
    assert (np.abs(rec["weights"]) <= M.BOX["w"]).all() and (np.abs(rec["bias"]) <= M.BOX["bias"]).all()
    frame = pd.DataFrame(d["Z"], columns=d["names"])
    assert np.abs(d["Z"]).max() < 5                                          # the app clips standardised inputs at +/-5
    for j in range(2):
        strat = {"asset": "SYN", "feature_names": d["names"], "emax": M.CFG["Emax"], "lev": d["lev"],
                 "mu": [0.0] * 6, "sd": [1.0] * 6, "good": [True] * 6,
                 "w": [float(v) for v in rec["weights"][j]], "bias": float(rec["bias"][j]),
                 "dead_band": float(rec["dead_band"][j]), "gain": float(rec["gain"][j]), "smoothing": float(rec["smoothing"][j])}
        app = evo_strategy.positions(json.loads(json.dumps(strat)), frame)["position"].to_numpy()
        assert np.abs(app - P[:, j]).max() < 1e-4                           # float32 network against the app's float64


def test_random_inputs_are_the_only_inputs_a_network_reads():
    d = _synthetic(T=300, F=10)
    masks = torch.zeros(2, 10)
    masks[0, :3] = 1
    masks[1, 5:] = 1
    for hidden in (0, 8):
        net = M.Ensemble(10, 2, hidden, masks, CPU, seed=4)
        Z = torch.tensor(d["Z"], dtype=torch.float32)
        Z2 = Z.clone()
        Z2[:, 3:5] = 99.0                                                   # inputs neither network was given
        with torch.no_grad():
            assert torch.allclose(net.raw(Z, train=False), net.raw(Z2, train=False))


def test_pca_layer_is_fitted_on_train_years_only_and_scaled_to_variance_one():
    d = _synthetic(T=1200, F=10, seed=7)
    Z = d["Z"] @ np.random.default_rng(8).standard_normal((10, 10))        # correlated inputs
    mu, proj = M.pca_projection(Z, d["role"], 4)
    assert proj.shape == (10, 4)
    S = (Z[d["role"] == 1] - mu) @ proj
    assert np.allclose(np.cov(S, rowvar=False), np.eye(4), atol=1e-8)
    Z2 = Z.copy()
    Z2[d["role"] != 1] *= 50                                                 # validation / test rows must not move the layer
    mu2, proj2 = M.pca_projection(Z2, d["role"], 4)
    assert np.allclose(mu, mu2) and np.allclose(np.abs(proj), np.abs(proj2))
    _, p90 = M.pca_projection(Z, d["role"], 0.9)
    lam = np.linalg.svd(Z[d["role"] == 1] - mu, compute_uv=False) ** 2
    share = np.cumsum(lam) / lam.sum()
    k = p90.shape[1]
    assert share[k - 1] >= 0.9 and (k == 1 or share[k - 2] < 0.9)


def test_trainable_pca_layer_starts_at_the_fixed_one():
    """Before any Adam step the trainable PCA layer gives the same scores as the fixed layer."""
    d = _synthetic(T=500, F=12, seed=11)
    mu, proj = M.pca_projection(d["Z"], d["role"], 5)
    masks = torch.ones(2, 5)
    a = M.Ensemble(12, 2, 8, masks, CPU, seed=12, proj=proj)
    b = M.Ensemble(5, 2, 8, masks, CPU, seed=12)
    with torch.no_grad():
        sa = a.raw(torch.tensor(d["Z"] - mu, dtype=torch.float32), train=False)
        sb = b.raw(torch.tensor((d["Z"] - mu) @ proj, dtype=torch.float32), train=False)
    assert torch.allclose(sa, sb, atol=1e-4)


@pytest.mark.parametrize("form", ["mlp_all_d80", "pca16_mlp", "pca90_mlp_ft", "lin_rand32"])
def test_forms_train_and_stay_within_the_top_size(form):
    d = _synthetic(T=800, F=40, seed=9)
    P, rec = M.train_form(d, form, seed=10, device=CPU, hp={"members": 3, "steps": 30})
    assert P.shape == (800, 3) and np.isfinite(P).all()
    assert np.abs(P).max() <= M.CFG["Emax"] * d["lev"] + 1e-9
    assert ("weights" in rec) == (form == "lin_rand32")                    # only the linear forms on inputs are evolved strategies


def test_no_form_predicts_returns():
    """User 2026-12-11: no network is trained to predict returns or on a PCA of them; every form climbs the fair score."""
    assert not any("head" in spec for spec in M.FORMS.values())
    assert not hasattr(M, "forward_outputs") and not hasattr(M, "train_head_lsq") and not hasattr(M, "train_head_pca_out")


def test_set_dataset_keeps_the_evolutions_input_set(monkeypatch, tmp_path):
    names = ["EMA_Dist_5", "ast_moon", "cal_dow_sin", "xm_btc_r1", "xm_gold_r5"]
    d = {**_synthetic(T=50, F=5), "names": names}
    f = tmp_path / "groups.json"
    f.write_text(json.dumps({"default": [], "assets": {"SYN": {"groups": ["xm"], "set": "xm"}}}), encoding="utf-8")
    monkeypatch.setattr(M, "GROUPS_FILE", f)
    s = M.set_dataset("SYN", d)
    assert s["names"] == ["EMA_Dist_5", "xm_btc_r1", "xm_gold_r5"] and s["Z"].shape == (50, 3) and s["set"] == "xm"
    assert M.set_dataset("OTHER", d)["names"] == ["EMA_Dist_5"]           # no entry: the base inputs only


def test_candidates_are_evo_chooses():
    d = _synthetic(T=900, F=6, seed=13)
    rng = np.random.default_rng(14)
    P = np.clip(rng.standard_normal((900, 4)), -2, 2) * d["lev"]
    rows, pos = M.candidates("SYN", "lin_all", d, P, {"best_step": np.zeros(4)})
    names = [r["network"] for r in rows]
    assert names[:4] == ["net1", "net2", "net3", "net4"] and "best_tv" in names and "avg_all" in names
    assert np.allclose(pos["avg_all"], P.mean(axis=1))
    s = M.fair_scores(d, P)
    best = [r for r in rows if r["network"] == "best_tv"][0]
    assert np.isclose(best["worst_score_train_val"], s["sc"][:2].min(axis=0).max())
    assert all(0 <= r["test_years_beating_hold"] <= r["test_years"] for r in rows)
    assert all(np.isclose(r["test_long_pct"] + r["test_short_pct"] + r["test_flat_pct"], 100) for r in rows)


def test_adam_finds_a_planted_signal():
    """Returns follow the sign of input 0: a trained linear network must beat hold on every year set, test included."""
    d = _synthetic(T=3000, F=10, seed=5, signal=0.006)
    P, rec = M.train_form(d, "lin_all", seed=6, device=CPU, hp={"members": 3, "steps": 150})
    s = M.fair_scores(d, P)
    assert (s["sc"] > 0).all(), s["sc"]
    assert (rec["best_step"] > 0).all()
