"""The pretrained network's inference engine (random weights: the point is the plumbing, not the forecast)."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from core import nn_models                      # noqa: E402
from core.nn_engine import NNEngine            # noqa: E402


def _engine(tmp_path, trained_through="2026-09-10", kinds=("gru", "transformer")):
    members = []
    for i, k in enumerate(kinds):
        torch.manual_seed(i)
        torch.save(nn_models.build(k).state_dict(), tmp_path / f"{k}_s{i}.pt")
        members.append({"file": f"{k}_s{i}.pt", "kind": k, "seed": i})
    (tmp_path / "meta.json").write_text(json.dumps({"trained_through": trained_through, "models": members, "evidence": {"x": 1}}))
    return NNEngine(tmp_path)


def _prices(n=400, seed=0):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n)))


def test_unavailable_without_checkpoints(tmp_path):
    e = NNEngine(tmp_path)
    assert not e.available() and e.predict(_prices()) is None


def test_prediction_shape_range_and_determinism(tmp_path):
    e = _engine(tmp_path)
    out = e.predict(_prices(), as_of="2026-09-30")
    assert 0.0 < out["p_up"] < 1.0 and out["n_models"] == 2 and len(out["members"]) == 2
    assert out["context_bars"] == 256 and out["horizon_bars"] == 21 and out["as_of"] == "2026-09-30"
    assert out["direction"] in ("UP", "DOWN") and out["evidence"] == {"x": 1}
    assert e.predict(_prices())["p_up"] == out["p_up"]
    assert out["p_up"] == pytest.approx(np.mean(out["members"]), abs=1e-4)


def test_too_short_or_invalid_history_gives_none(tmp_path):
    e = _engine(tmp_path)
    assert e.predict(_prices(200)) is None                     # needs 257 closes
    bad = _prices()
    bad[10] = -1.0
    assert e.predict(bad) is None


def test_old_checkpoints_are_flagged_stale(tmp_path):
    assert _engine(tmp_path, trained_through="2020-01-01").predict(_prices())["stale"] is True
    assert _engine(tmp_path, trained_through="2099-01-01").predict(_prices())["stale"] is False


def test_only_the_last_256_returns_matter(tmp_path):
    e = _engine(tmp_path)
    px = _prices(600)
    assert e.predict(px)["p_up"] == e.predict(px[200:])["p_up"]


class _FakeEngine:
    def __init__(self):
        self.seen = None

    def available(self):
        return True

    def predict(self, closes, as_of=None):
        self.seen = (len(closes), as_of)
        return {"p_up": 0.55, "as_of": as_of}


def _pipeline_with(monkeypatch, closes):
    import core.nn_engine as nne
    import core.timesfm_backtest as tb
    from core.pipeline import OmniKNNPipeline

    fake = _FakeEngine()
    monkeypatch.setattr(nne, "get_engine", lambda: fake)
    monkeypatch.setattr(tb, "load_closes", lambda aid, d=None: closes)
    return OmniKNNPipeline.__new__(OmniKNNPipeline), fake


def test_a_bar_dated_today_is_left_out_of_the_networks_input(monkeypatch):
    import pandas as pd

    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    idx = pd.date_range(end=today, periods=300, freq="D")             # the newest bar is dated today: still forming
    p, fake = _pipeline_with(monkeypatch, pd.Series(np.linspace(100, 120, 300), index=idx))
    out = p._nn_prediction("BTC")
    assert fake.seen == (299, str((today - pd.Timedelta(days=1)).date())) and out["p_up"] == 0.55


def test_a_finished_newest_bar_is_used(monkeypatch):
    import pandas as pd

    yesterday = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
    idx = pd.date_range(end=yesterday, periods=300, freq="D")
    p, fake = _pipeline_with(monkeypatch, pd.Series(np.linspace(100, 120, 300), index=idx))
    p._nn_prediction("NVDA")
    assert fake.seen == (300, str(yesterday.date()))


def test_nn_failure_never_breaks_a_signal(monkeypatch):
    import core.nn_engine as nne
    from core.pipeline import OmniKNNPipeline

    monkeypatch.setattr(nne, "get_engine", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert OmniKNNPipeline.__new__(OmniKNNPipeline)._nn_prediction("BTC") is None
