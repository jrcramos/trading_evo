"""
Tests for Group 4 Hub Pro Tools:
- Custom Price Alerts API (/api/alerts)
- Cross-Asset Correlation & Regime Matrix (/api/analytics/correlation-matrix)
- Trade Journal Export (/api/journal/export) & Custom Fills (/api/journal/fills, PATCH /api/journal/{id}/fill)
- Frontend JS smoke checks for 09_journal.js & 17_hub_pro_tools.js (Node VM)
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.app import app, pipeline
from api.routers import hub_extras
from core.journal import TradeJournal


@pytest.fixture()
def isolated_storage(tmp_path, monkeypatch):
    alerts_file = tmp_path / "price_alerts.json"
    fills_file = tmp_path / "user_fills.json"
    monkeypatch.setattr(hub_extras, "PRICE_ALERTS_FILE", alerts_file)
    monkeypatch.setattr(hub_extras, "USER_FILLS_FILE", fills_file)
    return {"alerts_file": alerts_file, "fills_file": fills_file, "tmp_path": tmp_path}


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def auth_headers():
    return {"X-API-Key": pipeline.get_api_key()}


# ---------------------------------------------------------------------------
# 1. Price Alerts Tests
# ---------------------------------------------------------------------------

def test_price_alerts_crud_auth_and_evaluation(client, auth_headers, isolated_storage, monkeypatch):
    # Empty initial GET (public read)
    res0 = client.get("/api/alerts")
    assert res0.status_code == 200
    assert res0.json() == {"success": True, "alerts": [], "count": 0, "triggered_count": 0}

    # Mutating endpoints require valid API key
    res_no_auth = client.post(
        "/api/alerts",
        json={"asset_id": "BTC", "target_price": 75000.0, "condition": "above", "note": "test", "notify_discord": False},
    )
    assert res_no_auth.status_code == 401

    res_del_no_auth = client.delete("/api/alerts/some_id")
    assert res_del_no_auth.status_code == 401

    # Invalid asset returns 404
    res_bad_asset = client.post(
        "/api/alerts",
        headers=auth_headers,
        json={"asset_id": "DOES_NOT_EXIST_999", "target_price": 100.0, "condition": "above", "note": "", "notify_discord": False},
    )
    assert res_bad_asset.status_code == 404

    # Invalid price / condition returns 422
    res_bad_price = client.post(
        "/api/alerts",
        headers=auth_headers,
        json={"asset_id": "BTC", "target_price": -10.0, "condition": "above", "note": "", "notify_discord": False},
    )
    assert res_bad_price.status_code == 422

    # Mock current prices via data_engine.get_market_summary
    mock_prices = {"BTC": 60000.0, "ETH": 3000.0}
    monkeypatch.setattr(
        pipeline.data_engine,
        "get_market_summary",
        lambda asset_id: {"current_price": mock_prices[asset_id.upper()], "change_24h_pct": 1.2},
    )

    # Create 4 alerts covering triggered and untriggered above/below
    r1 = client.post(
        "/api/alerts",
        headers=auth_headers,
        json={"asset_id": "BTC", "target_price": 55000.0, "condition": "above", "note": "Already above", "notify_discord": False, "source": "hline"},
    )
    assert r1.status_code == 200
    a1 = r1.json()["alert"]
    assert a1["triggered"] is True
    assert a1["current_price"] == 60000.0
    assert a1["source"] == "hline"
    assert a1["distance_pct"] == pytest.approx(-8.333, abs=0.01)

    r2 = client.post(
        "/api/alerts",
        headers=auth_headers,
        json={"asset_id": "BTC", "target_price": 66000.0, "condition": "above", "note": "Breakout", "notify_discord": True},
    )
    assert r2.status_code == 200
    a2 = r2.json()["alert"]
    assert a2["triggered"] is False
    assert a2["distance_pct"] == pytest.approx(10.0, abs=0.01)

    r3 = client.post(
        "/api/alerts",
        headers=auth_headers,
        json={"asset_id": "ETH", "target_price": 3300.0, "condition": "below", "note": "Below 3300", "notify_discord": False},
    )
    assert r3.status_code == 200
    assert r3.json()["alert"]["triggered"] is True

    r4 = client.post(
        "/api/alerts",
        headers=auth_headers,
        json={"asset_id": "ETH", "target_price": 2700.0, "condition": "below", "note": "Support", "notify_discord": False},
    )
    assert r4.status_code == 200
    assert r4.json()["alert"]["triggered"] is False
    assert r4.json()["alert"]["distance_pct"] == pytest.approx(-10.0, abs=0.01)

    # Verify persisted file and GET evaluation
    assert isolated_storage["alerts_file"].exists()
    res_list = client.get("/api/alerts")
    assert res_list.status_code == 200
    body = res_list.json()
    assert body["count"] == 4
    assert body["triggered_count"] == 2

    # Delete missing returns 404
    res_del_missing = client.delete("/api/alerts/nonexistent_id", headers=auth_headers)
    assert res_del_missing.status_code == 404

    # Delete existing alert
    res_del = client.delete(f"/api/alerts/{a2['id']}", headers=auth_headers)
    assert res_del.status_code == 200
    assert res_del.json()["deleted"] == a2["id"]

    res_after = client.get("/api/alerts")
    assert res_after.json()["count"] == 3


def test_price_alerts_corrupt_file_resilience(client, isolated_storage):
    isolated_storage["alerts_file"].write_text("{corrupt json", encoding="utf-8")
    res = client.get("/api/alerts")
    assert res.status_code == 200
    assert res.json()["alerts"] == []


# ---------------------------------------------------------------------------
# 2. Cross-Asset Correlation & Regime Matrix Tests
# ---------------------------------------------------------------------------

def test_correlation_matrix_endpoint(client, monkeypatch):
    # Window bounds validation [14..730]
    assert client.get("/api/analytics/correlation-matrix?window=10").status_code == 422
    assert client.get("/api/analytics/correlation-matrix?window=800").status_code == 422

    dates = pd.date_range("2026-01-01", periods=100, freq="B")
    rng = np.random.default_rng(42)
    base_rets = rng.normal(0.001, 0.015, size=len(dates) - 1)

    def _df_from_rets(rets):
        prices = [100.0]
        for r in rets:
            prices.append(prices[-1] * (1.0 + r))
        arr = np.array(prices, dtype=float)
        return pd.DataFrame(
            {"Open": arr, "High": arr * 1.01, "Low": arr * 0.99, "Close": arr, "Volume": np.full(len(arr), 1000.0)},
            index=dates,
        )

    df_aaa = _df_from_rets(base_rets)
    df_bbb = _df_from_rets(base_rets * 1.1)       # ~ +1.0 correlation with AAA
    df_ccc = _df_from_rets(-base_rets)            # ~ -1.0 correlation with AAA
    df_disabled = _df_from_rets(base_rets)

    fake_assets = [
        {"id": "AAA", "name": "Asset A", "category": "Equity", "enabled": True},
        {"id": "BBB", "name": "Asset B", "category": "Equity", "enabled": True},
        {"id": "CCC", "name": "Asset C", "category": "Commodity", "enabled": True},
        {"id": "SKIP", "name": "Disabled", "category": "Equity", "enabled": False},
    ]

    frames = {"AAA": df_aaa, "BBB": df_bbb, "CCC": df_ccc, "SKIP": df_disabled}
    regimes = {
        "AAA": {"regime_name": "LOW VOLATILITY", "regime": 1},
        "BBB": {"regime_name": "MEDIUM VOLATILITY", "regime": 2},
        "CCC": {"regime_name": "HIGH VOLATILITY", "regime": 3},
    }

    monkeypatch.setattr(hub_extras, "load_assets_registry", lambda: fake_assets)
    monkeypatch.setattr(hub_extras, "is_24x7_asset", lambda aid: False)
    monkeypatch.setattr(
        pipeline.data_engine,
        "get_asset_data",
        lambda aid, allow_stale=True: (frames[aid.upper()], {"id": aid.upper()}),
    )
    monkeypatch.setattr(pipeline, "load_matlab_signal", lambda aid, refresh=False: regimes.get(aid.upper()))

    res = client.get("/api/analytics/correlation-matrix?window=30")
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["window"] == 30
    assert data["aligned_dates"] == 30
    assert data["asset_ids"] == ["AAA", "BBB", "CCC"]

    mat = data["matrix"]
    assert len(mat) == 3 and all(len(row) == 3 for row in mat)
    assert mat[0][0] == 1.0 and mat[1][1] == 1.0 and mat[2][2] == 1.0
    assert mat[0][1] > 0.99
    assert mat[0][2] < -0.99

    by_id = {a["id"]: a for a in data["assets"]}
    assert by_id["AAA"]["regime_name"] == "LOW VOLATILITY"
    assert by_id["BBB"]["regime_name"] == "MEDIUM VOLATILITY"
    assert by_id["CCC"]["regime_name"] == "HIGH VOLATILITY"
    assert by_id["AAA"]["ann_vol_pct"] > 0
    assert by_id["AAA"]["return_21d_pct"] is not None


def test_correlation_matrix_real_repo_cache(client):
    res = client.get("/api/analytics/correlation-matrix?window=30")
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["window"] == 30
    assert len(data["asset_ids"]) >= 7
    n = len(data["asset_ids"])
    mat = data["matrix"]
    assert len(mat) == n and all(len(r) == n for r in mat)
    for i in range(n):
        assert mat[i][i] == 1.0
        for j in range(n):
            assert -1.0 <= mat[i][j] <= 1.0


def test_unsafe_ids_rejected(client, auth_headers, isolated_storage):
    assert client.delete("/api/alerts/bad..id", headers=auth_headers).status_code == 400
    assert client.patch("/api/journal/bad..id/fill", headers=auth_headers, json={"user_notes": "x"}).status_code == 400


# ---------------------------------------------------------------------------
# 3. Journal Export & Custom Fills Tests
# ---------------------------------------------------------------------------

def _build_temp_journal(tmp_path: Path) -> TradeJournal:
    j = TradeJournal(
        db_path=tmp_path / "test_journal.db",
        txt_path=tmp_path / "test_journal.txt",
        legacy_json_path=tmp_path / "nonexistent_legacy.json",
    )
    j.log_signal({
        "id": "trade_btc_long_1",
        "asset_id": "BTC",
        "asset_name": "Bitcoin",
        "date": "2026-10-01",
        "exit_date": "2026-10-15",
        "direction": "LONG",
        "confidence": 72.5,
        "regime": 2,
        "regime_name": "MEDIUM VOLATILITY",
        "entry_price": 50000.0,
        "take_profit": 56000.0,
        "stop_loss": 47000.0,
        "risk_reward": 2.0,
        "status": "CLOSED_WIN (+10.00%)",
        "outcome": "WIN",
        "exit_price": 55000.0,
        "pnl_pct": 10.0,
        "dollar_pnl": 100.0,
        "card_text": "BTC LONG CARD",
    })
    j.log_signal({
        "id": "trade_eth_short_1",
        "asset_id": "ETH",
        "asset_name": "Ethereum",
        "date": "2026-10-05",
        "exit_date": "2026-10-18",
        "direction": "SHORT",
        "confidence": 65.0,
        "regime": 3,
        "regime_name": "HIGH VOLATILITY",
        "entry_price": 2000.0,
        "take_profit": 1800.0,
        "stop_loss": 2150.0,
        "risk_reward": 1.33,
        "status": "CLOSED_LOSS (-5.00%)",
        "outcome": "LOSS",
        "exit_price": 2100.0,
        "pnl_pct": -5.0,
        "dollar_pnl": -50.0,
        "card_text": "ETH SHORT CARD",
    })
    j.log_signal({
        "id": "trade_btc_abstain_1",
        "asset_id": "BTC",
        "asset_name": "Bitcoin",
        "date": "2026-10-10",
        "direction": "ABSTAIN",
        "confidence": 40.0,
        "regime": 1,
        "regime_name": "LOW VOLATILITY",
        "entry_price": 52000.0,
        "status": "NO_TRADE",
        "outcome": "ABSTAIN",
        "card_text": "BTC ABSTAIN CARD",
    })
    return j


def test_journal_fills_and_export(client, auth_headers, isolated_storage, monkeypatch):
    tmp_path = isolated_storage["tmp_path"]
    temp_journal = _build_temp_journal(tmp_path)
    monkeypatch.setattr(pipeline, "journal", temp_journal)

    # Empty fills initially
    r_empty = client.get("/api/journal/fills")
    assert r_empty.status_code == 200
    assert r_empty.json() == {}

    # Auth required on PATCH
    r_no_auth = client.patch(
        "/api/journal/trade_btc_long_1/fill",
        json={"user_fill_price": 50500.0},
    )
    assert r_no_auth.status_code == 401

    # Invalid fill price rejected
    r_bad = client.patch(
        "/api/journal/trade_btc_long_1/fill",
        headers=auth_headers,
        json={"user_fill_price": -1.0},
    )
    assert r_bad.status_code == 422

    # LONG fill: entry 50000 -> fill 50500 => +1.0% adverse slippage; exit 55000 -> fill 54450 => +1.0% adverse exit slippage
    r_patch_long = client.patch(
        "/api/journal/trade_btc_long_1/fill",
        headers=auth_headers,
        json={
            "user_fill_price": 50500.0,
            "user_exit_fill_price": 54450.0,
            "user_notes": "Binance perp market fill",
        },
    )
    assert r_patch_long.status_code == 200
    d_long = r_patch_long.json()
    assert d_long["success"] is True
    assert d_long["trade_id"] == "trade_btc_long_1"
    assert d_long["fill"]["user_fill_price"] == 50500.0
    assert d_long["fill"]["slippage_pct"] == pytest.approx(1.0, abs=1e-4)
    assert d_long["fill"]["exit_slippage_pct"] == pytest.approx(1.0, abs=1e-4)
    assert d_long["fill"]["user_notes"] == "Binance perp market fill"

    # SHORT fill: entry 2000 -> fill 1980 => +1.0% adverse slippage (sold lower)
    r_patch_short = client.patch(
        "/api/journal/trade_eth_short_1/fill",
        headers=auth_headers,
        json={"user_fill_price": 1980.0, "user_notes": "Limit partial"},
    )
    assert r_patch_short.status_code == 200
    assert r_patch_short.json()["fill"]["slippage_pct"] == pytest.approx(1.0, abs=1e-4)

    # Unknown trade ID still persists safely with slippage_pct=None
    r_patch_unknown = client.patch(
        "/api/journal/external_trade_99/fill",
        headers=auth_headers,
        json={"user_fill_price": 123.45, "user_notes": "External note"},
    )
    assert r_patch_unknown.status_code == 200
    assert r_patch_unknown.json()["fill"]["slippage_pct"] is None

    # GET /api/journal/fills returns dictionary keyed by trade_id
    r_fills = client.get("/api/journal/fills")
    assert r_fills.status_code == 200
    fills_dict = r_fills.json()
    assert set(fills_dict.keys()) == {"trade_btc_long_1", "trade_eth_short_1", "external_trade_99"}
    assert fills_dict["trade_btc_long_1"]["slippage_pct"] == pytest.approx(1.0, abs=1e-4)

    # CSV export (all records)
    r_csv = client.get("/api/journal/export?format=csv&filter_type=all&asset_id=ALL&direction=ALL")
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.headers["content-type"]
    assert "attachment" in r_csv.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(r_csv.text)))
    assert len(rows) == 3
    btc_row = next(row for row in rows if row["id"] == "trade_btc_long_1")
    assert float(btc_row["user_fill_price"]) == 50500.0
    assert float(btc_row["slippage_pct"]) == pytest.approx(1.0, abs=1e-4)
    assert btc_row["user_notes"] == "Binance perp market fill"

    # Filtered CSV export
    r_csv_filt = client.get("/api/journal/export?format=csv&filter_type=closed&asset_id=ETH&direction=SHORT")
    assert r_csv_filt.status_code == 200
    filt_rows = list(csv.DictReader(io.StringIO(r_csv_filt.text)))
    assert len(filt_rows) == 1
    assert filt_rows[0]["id"] == "trade_eth_short_1"

    # JSON export
    r_json = client.get("/api/journal/export?format=json&filter_type=closed&asset_id=ALL&direction=ALL")
    assert r_json.status_code == 200
    assert "attachment" in r_json.headers["content-disposition"]
    j_data = r_json.json()
    assert j_data["success"] is True
    assert j_data["count"] == 2
    assert {r["id"] for r in j_data["records"]} == {"trade_btc_long_1", "trade_eth_short_1"}

    # Invalid format returns 422
    assert client.get("/api/journal/export?format=xml").status_code == 422


# ---------------------------------------------------------------------------
# 4. Frontend JS Smoke Tests (Node VM)
# ---------------------------------------------------------------------------

NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_frontend_pro_tools_dom_and_calc_logic(tmp_path):
    script_17 = (ROOT_DIR / "web" / "js" / "app" / "17_hub_pro_tools.js").as_posix()
    script_09 = (ROOT_DIR / "web" / "js" / "app" / "09_journal.js").as_posix()

    runner = tmp_path / "smoke_pro_tools.js"
    runner.write_text(
        f"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

function makeElement(tag, id) {{
  const el = {{
    tagName: (tag || 'DIV').toUpperCase(),
    id: id || '',
    className: '',
    textContent: '',
    value: '',
    checked: false,
    disabled: false,
    title: '',
    style: {{}},
    dataset: {{}},
    attrs: {{}},
    children: [],
    options: [],
    parentNode: null,
    _listeners: {{}},
    _innerHTML: '',
    classList: {{
      _set: new Set(),
      add(...xs) {{ xs.forEach(x => this._set.add(x)); }},
      remove(...xs) {{ xs.forEach(x => this._set.delete(x)); }},
      toggle(x, f) {{ if (f === undefined) {{ this._set.has(x) ? this._set.delete(x) : this._set.add(x); }} else {{ f ? this._set.add(x) : this._set.delete(x); }} }},
      contains(x) {{ return this._set.has(x); }}
    }},
    setAttribute(k, v) {{ this.attrs[k] = String(v); if (k === 'id') this.id = String(v); }},
    getAttribute(k) {{ return this.attrs[k] ?? null; }},
    addEventListener(ev, fn) {{ (this._listeners[ev] = this._listeners[ev] || []).push(fn); }},
    dispatchEvent(ev) {{
      const list = this._listeners[ev.type] || [];
      list.forEach(fn => fn.call(this, ev));
    }},
    appendChild(child) {{
      child.parentNode = this;
      this.children.push(child);
      if (child.tagName === 'OPTION') this.options.push(child);
      registerIds(child);
      return child;
    }},
    insertBefore(child, ref) {{
      child.parentNode = this;
      const idx = this.children.indexOf(ref);
      if (idx >= 0) this.children.splice(idx, 0, child);
      else this.children.push(child);
      registerIds(child);
      return child;
    }},
    insertAdjacentElement(pos, child) {{
      if (this.parentNode) this.parentNode.appendChild(child);
      return child;
    }},
    add(opt) {{ this.appendChild(opt); }},
    remove() {{}},
    closest() {{ return null; }},
    querySelector(sel) {{ return queryAll(this, sel)[0] || null; }},
    querySelectorAll(sel) {{ return queryAll(this, sel); }},
    set innerHTML(val) {{
      this._innerHTML = String(val);
      this.children = [];
      this.options = [];
      // Parse id="..." attributes for minimal DOM tree lookup
      const re = /<([a-zA-Z0-9]+)([^>]*)>/g;
      let m;
      while ((m = re.exec(this._innerHTML)) !== null) {{
        const tagN = m[1];
        const attrsStr = m[2] || '';
        if (attrsStr.startsWith('/')) continue;
        const idM = /\\bid=["']([^"']+)["']/.exec(attrsStr);
        const clsM = /\\bclass=["']([^"']+)["']/.exec(attrsStr);
        const valM = /\\bvalue=["']([^"']+)["']/.exec(attrsStr);
        const child = makeElement(tagN, idM ? idM[1] : '');
        if (clsM) child.className = clsM[1];
        if (valM) child.value = valM[1];
        const dataAttrRe = /\\b(data-[a-z0-9-]+)=["']([^"']+)["']/gi;
        let dm;
        while ((dm = dataAttrRe.exec(attrsStr)) !== null) {{
          child.attrs[dm[1]] = dm[2];
        }}
        if (tagN.toLowerCase() === 'select') {{
          if (idM && idM[1] === 'calc-sizing-mode') child.value = 'risk';
          if (idM && idM[1] === 'calc-side') child.value = 'LONG';
          if (idM && idM[1] === 'alert-condition') child.value = 'above';
        }}
        if (idM && idM[1] === 'calc-leverage') child.value = '5';
        if (idM && idM[1] === 'calc-leverage-input') child.value = '5';
        if (idM && idM[1] === 'calc-capital') child.value = '1000';
        if (idM && idM[1] === 'calc-risk-pct') child.value = '2';
        if (idM && idM[1] === 'calc-margin-pct') child.value = '100';
        this.children.push(child);
        child.parentNode = this;
        registerIds(child);
      }}
    }},
    get innerHTML() {{ return this._innerHTML; }}
  }};
  return el;
}}

const idRegistry = new Map();
function registerIds(node) {{
  if (!node) return;
  if (node.id) idRegistry.set(node.id, node);
  (node.children || []).forEach(registerIds);
}}

function queryAll(root, sel) {{
  const res = [];
  function walk(n) {{
    if (!n) return;
    if (sel.startsWith('#') && n.id === sel.slice(1)) res.push(n);
    else if (sel.startsWith('.') && String(n.className || '').split(/\\s+/).includes(sel.slice(1))) res.push(n);
    (n.children || []).forEach(walk);
  }}
  (root.children || []).forEach(walk);
  return res;
}}

const head = makeElement('HEAD', 'head');
const body = makeElement('BODY', 'body');
const headerActions = makeElement('DIV', ''); headerActions.className = 'header-actions';
const hubHeader = makeElement('DIV', ''); hubHeader.className = 'hub-header';
hubHeader.appendChild(headerActions);
const tabJournal = makeElement('SECTION', 'tab-journal');
const jToolbarActions = makeElement('DIV', ''); jToolbarActions.className = 'toolbar-actions';
tabJournal.appendChild(jToolbarActions);
const tabPortfolio = makeElement('SECTION', 'tab-portfolio');
body.appendChild(hubHeader);
body.appendChild(tabJournal);
body.appendChild(tabPortfolio);

const documentMock = {{
  readyState: 'complete',
  head,
  body,
  createElement(tag) {{ return makeElement(tag, ''); }},
  getElementById(id) {{ return idRegistry.get(id) || null; }},
  querySelector(sel) {{
    if (sel === '.hub-header .header-actions') return headerActions;
    if (sel === '#tab-journal .toolbar-actions') return jToolbarActions;
    return queryAll(body, sel)[0] || null;
  }},
  querySelectorAll(sel) {{
    if (sel.includes('#pb-corr-window-pills .preset-pill')) {{
      const pillsWrap = idRegistry.get('pb-corr-window-pills');
      return pillsWrap ? queryAll(pillsWrap, '.preset-pill') : [];
    }}
    return queryAll(body, sel);
  }},
  addEventListener() {{}}
}};

const windowMock = {{
  location: {{ href: 'http://127.0.0.1:8000/', origin: 'http://127.0.0.1:8000' }},
  HubState: {{
    assets: [
      {{ id: 'BTC', name: 'Bitcoin', default_leverage: 5, market: {{ current_price: 50000 }} }},
      {{ id: 'ETH', name: 'Ethereum', default_leverage: 3, market: {{ current_price: 3000 }} }}
    ],
    signalsCache: {{
      BTC: {{
        asset_id: 'BTC',
        direction: 'LONG',
        entry_price: 50000,
        stop_loss: 47500,
        take_profit: 57500,
        position_size: {{ leverage: 4 }}
      }}
    }},
    selectedAsset: 'BTC',
    settings: {{ capital: 2000, risk_per_trade_pct: 2 }},
  }},
  StudioState: {{ selectedAsset: 'BTC' }},
  Option: function(text, value) {{ const o = makeElement('OPTION'); o.textContent = text; o.value = value; return o; }},
  showToast: () => {{}},
  escapeHtml: (s) => String(s || ''),
  fetch: async (url) => ({{
    ok: true,
    json: async () => ({{
      alerts: [],
      asset_ids: ['BTC', 'ETH'],
      matrix: [[1.0, 0.72], [0.72, 1.0]],
      aligned_dates: 30,
      start_date: '2026-10-01',
      end_date: '2026-10-30',
      assets: [
        {{ id: 'BTC', ann_vol_pct: 52.3, return_21d_pct: 6.5, regime_name: 'MEDIUM VOLATILITY' }},
        {{ id: 'ETH', ann_vol_pct: 64.1, return_21d_pct: 4.2, regime_name: 'HIGH VOLATILITY' }}
      ]
    }})
  }}),
  setInterval: () => 1,
  clearInterval: () => {{}},
}};
windowMock.window = windowMock;
windowMock.document = documentMock;
windowMock.localStorage = {{ getItem: () => null, setItem: () => {{}} }};

const context = vm.createContext(windowMock);
vm.runInContext(fs.readFileSync({json.dumps(script_09)}, 'utf8'), context);
vm.runInContext(fs.readFileSync({json.dumps(script_17)}, 'utf8'), context);

function normNum(text) {{
  return Number(String(text || '').replace(/[^0-9,.-]/g, '').replace(',', '.'));
}}

// Verify journal export buttons injected
context.initJournalFilters();
assert.ok(documentMock.getElementById('btn-export-journal-csv'), 'CSV export button missing');
assert.ok(documentMock.getElementById('btn-export-journal-json'), 'JSON export button missing');

// Verify header buttons, correlation card, and alert modal helper
assert.ok(documentMock.getElementById('btn-open-pos-calc'), 'Calc header button missing');
assert.ok(documentMock.getElementById('btn-open-price-alerts'), 'Alerts header button missing');
assert.ok(documentMock.getElementById('pb-correlation-card'), 'Correlation card missing');
assert.strictEqual(typeof windowMock.openStudioPriceAlertModal, 'function');

// Open Studio Price Alert modal and check prefill
windowMock.openStudioPriceAlertModal(65432.1, 'BTC', 'hline');
const alertModal = documentMock.getElementById('modal-price-alerts');
assert.ok(alertModal.classList.contains('active'), 'Price alerts modal should activate');
assert.strictEqual(documentMock.getElementById('alert-asset-select').value, 'BTC');
assert.strictEqual(documentMock.getElementById('alert-condition').value, 'above');

// Open Position Calculator & verify live math (LONG: Capital 1000, Risk 2% = $20, Entry 100, SL 95 -> Notional $400, 4 units, Lev 5x -> Margin $80, Liq 80)
windowMock.openPositionCalculatorModal('BTC');
documentMock.getElementById('calc-capital').value = '1000';
documentMock.getElementById('calc-risk-pct').value = '2';
documentMock.getElementById('calc-entry').value = '100';
documentMock.getElementById('calc-sl').value = '95';
documentMock.getElementById('calc-tp').value = '115';
documentMock.getElementById('calc-leverage').value = '5';
documentMock.getElementById('calc-side').value = 'LONG';
documentMock.getElementById('calc-entry').dispatchEvent({{ type: 'input' }});

assert.strictEqual(documentMock.getElementById('calc-out-units').textContent, '4');
assert.strictEqual(normNum(documentMock.getElementById('calc-out-notional').textContent), 400);
assert.strictEqual(normNum(documentMock.getElementById('calc-out-margin').textContent), 80);
assert.strictEqual(documentMock.getElementById('calc-out-rr').textContent, '1 : 3.00');
assert.strictEqual(normNum(documentMock.getElementById('calc-out-liq').textContent), 80);

// SHORT Liq check: 100 * (1 + 1/5) = $120.00
documentMock.getElementById('calc-side').value = 'SHORT';
documentMock.getElementById('calc-sl').value = '105';
documentMock.getElementById('calc-tp').value = '85';
documentMock.getElementById('calc-entry').dispatchEvent({{ type: 'input' }});
assert.strictEqual(normNum(documentMock.getElementById('calc-out-liq').textContent), 120);

// Load Active Signal button
documentMock.getElementById('btn-calc-load-signal').dispatchEvent({{ type: 'click' }});
assert.strictEqual(documentMock.getElementById('calc-side').value, 'LONG');
assert.strictEqual(Number(documentMock.getElementById('calc-entry').value), 50000);
assert.strictEqual(Number(documentMock.getElementById('calc-sl').value), 47500);
assert.strictEqual(Number(documentMock.getElementById('calc-tp').value), 57500);

// Verify correlation matrix renders .corr-heatmap-table & .corr-cell
(async () => {{
  await windowMock.loadCorrelationMatrix(true);
  const wrapHtml = documentMock.getElementById('pb-corr-matrix-wrap').innerHTML;
  assert.ok(wrapHtml.includes('corr-heatmap-table'), 'Missing .corr-heatmap-table');
  assert.ok(wrapHtml.includes('corr-cell'), 'Missing .corr-cell');
  assert.ok(wrapHtml.includes('0.72'), 'Missing correlation value 0.72');
  console.log('NODE_SMOKE_OK');
}})().catch(err => {{
  console.error(err);
  process.exit(1);
}});
""",
        encoding="utf-8",
    )

    res = subprocess.run([NODE, str(runner)], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, f"Node smoke test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "NODE_SMOKE_OK" in res.stdout
