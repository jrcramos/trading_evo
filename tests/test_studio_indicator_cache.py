"""Binary copy of the make_inputs studio indicator files (core.data_engine.load_studio_indicator_matrix).

The JSON files are ~100 MB and took ~10 s to parse on every Studio open; the copy is rebuilt only when the file
changes. Everything here runs in a temporary folder (no real data file is read or written).
"""

import json
import os

import numpy as np

from core import data_engine as de


def _write(path, dates, inds):
    path.write_text(json.dumps({"asset": "X", "dates": dates, "indicators": inds, "bars_count": len(dates)}), encoding="utf-8")


def test_cache_built_reused_and_rebuilt_when_the_file_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(de, "STUDIO_IND_CACHE_DIR", tmp_path / "cache")
    src = tmp_path / "XYZ_studio_indicators.json"
    dates = ["2026-01-01", "2026-01-02", "2026-01-05"]
    _write(src, dates, {"rsi_14": [None, 55.5, 60], "sma_20": [1.0, 2.0], "label": "not a series"})

    assert not de.studio_indicator_cache_fresh(src)
    got_dates, keys, mat = de.load_studio_indicator_matrix(src)
    assert got_dates == dates and keys == ["rsi_14", "sma_20"]          # non-list entries are left out
    assert np.isnan(mat[0, 0]) and mat[0, 1] == 55.5 and mat[0, 2] == 60.0
    assert mat[1, :2].tolist() == [1.0, 2.0] and np.isnan(mat[1, 2])    # a short series is padded with blanks
    assert de.studio_indicator_cache_fresh(src)
    assert (tmp_path / "cache" / "XYZ.npy").exists()

    # Served from the copy: the JSON is not parsed again
    monkeypatch.setattr(de, "_parse_json_file", lambda p: (_ for _ in ()).throw(AssertionError("parsed again")))
    assert de.load_studio_indicator_matrix(src)[1] == keys
    monkeypatch.undo()
    monkeypatch.setattr(de, "STUDIO_IND_CACHE_DIR", tmp_path / "cache")

    # MATLAB rewrites the file: the copy is stale and rebuilt
    _write(src, dates + ["2026-01-06"], {"rsi_14": [1, 2, 3, 4]})
    st = src.stat()
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    assert not de.studio_indicator_cache_fresh(src)
    got_dates, keys, mat = de.load_studio_indicator_matrix(src)
    assert len(got_dates) == 4 and keys == ["rsi_14"] and mat.tolist() == [[1.0, 2.0, 3.0, 4.0]]
    assert de.studio_indicator_cache_fresh(src)


def test_missing_or_broken_file_gives_none(tmp_path, monkeypatch):
    monkeypatch.setattr(de, "STUDIO_IND_CACHE_DIR", tmp_path / "cache")
    assert de.load_studio_indicator_matrix(tmp_path / "NOPE_studio_indicators.json") is None
    bad = tmp_path / "BAD_studio_indicators.json"
    bad.write_text("{not json", encoding="utf-8")
    assert de.load_studio_indicator_matrix(bad) is None
