// =====================================================================================================
// Risk-Managed Portfolio (Trade Brain): long-only, volatility-budgeted, forecasts nothing
// =====================================================================================================
const PB_STORE = 'omniknn_portfolio_controls';

function pbReadControls() {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(PB_STORE) || '{}') || {}; } catch (e) { saved = {}; }
  return saved;
}

function pbSaveControls(c) {
  try { localStorage.setItem(PB_STORE, JSON.stringify(c)); } catch (e) { /* private window: the page still works */ }
}

function initPortfolioControls() {
  const saved = pbReadControls();
  const cap = document.getElementById('pb-capital');
  const tv = document.getElementById('pb-target-vol');
  const tr = document.getElementById('pb-trend');
  const gd = document.getElementById('pb-gold');
  if (cap && saved.capital) cap.value = saved.capital;
  if (tv && saved.target_vol) tv.value = saved.target_vol;
  if (tr) tr.checked = ('trend' in saved) ? !!saved.trend : true;      // defensive mode is the default until the user chooses otherwise
  if (gd) gd.checked = !!saved.gold;
  const reload = () => loadPortfolioBrain(true);
  ['pb-capital', 'pb-target-vol', 'pb-trend', 'pb-gold'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('change', reload);
  });
  const btn = document.getElementById('btn-refresh-portfolio');
  if (btn) btn.addEventListener('click', reload);
}

async function loadPortfolioBrain(force = false) {
  const tbody = document.getElementById('pb-holdings-tbody');
  if (!tbody) return;
  const cap = document.getElementById('pb-capital');
  const tv = document.getElementById('pb-target-vol');
  const tr = document.getElementById('pb-trend');
  const gd = document.getElementById('pb-gold');
  const params = new URLSearchParams();
  const capital = cap && cap.value ? parseFloat(cap.value) : null;
  if (capital && capital > 0) params.set('capital', String(capital));
  params.set('target_vol', tv ? tv.value : '0.10');
  if (tr && tr.checked) params.set('trend_filter', 'true');
  if (gd && gd.checked) params.set('include', 'GOLD');
  pbSaveControls({ capital: capital || '', target_vol: tv ? tv.value : '0.10', trend: !!(tr && tr.checked), gold: !!(gd && gd.checked) });
  try {
    const res = await fetch(`/api/portfolio/trade-brain?${params.toString()}`);
    const d = await res.json();
    if (!res.ok || !d.success) {
      const detail = (d && d.detail) ? (typeof d.detail === 'string' ? d.detail : JSON.stringify(d.detail)) : 'The portfolio could not be computed.';
      tbody.innerHTML = `<tr><td colspan="9" class="text-center">${escapeHtml(detail)}</td></tr>`;
      return;
    }
    if (cap && !cap.value) cap.value = d.capital;
    renderPortfolioBrain(d);
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="9" class="text-center">Could not reach the server: ${escapeHtml(e.message)}</td></tr>`;
  }
}

const pbPct = (v, nd = 1) => (v === null || v === undefined || Number.isNaN(v)) ? '--' : `${(v * 100).toFixed(nd)}%`;
const pbSigned = (v, nd = 1) => (v === null || v === undefined || Number.isNaN(v)) ? '--' : `${v >= 0 ? '+' : ''}${(v * 100).toFixed(nd)}%`;
const pbNum = (v, nd = 2) => (v === null || v === undefined || Number.isNaN(v)) ? '--' : Number(v).toFixed(nd);
const pbMoney = (v) => (v === null || v === undefined) ? '--' : `$${Number(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

function renderPortfolioBrain(d) {
  const set = (id, html) => { const el = document.getElementById(id); if (el) el.innerHTML = html; };
  set('pb-honesty', (d.caveats || []).slice(0, 2).join(' ') + ' It does not use the KNN, TimesFM or the pretrained network.');
  set('pb-asof', d.as_of);
  set('pb-asof-sub', `holdings set at the ${d.last_rebalance} close`);
  set('pb-invested', `${d.invested_pct}%`);
  set('pb-invested-sub', `${pbMoney(d.capital * d.invested_pct / 100)} of ${pbMoney(d.capital)}`);
  set('pb-cash', `${d.cash_pct}%`);
  set('pb-target-show', `${d.target_vol_pct}%`);
  set('pb-npos', String((d.positions || []).length));
  set('pb-excluded-sub', (d.excluded || []).length ? `${d.excluded.length} left out (below)` : 'none left out');
  set('pb-rebalance', d.is_rebalance_day ? 'Today' : d.next_rebalance);
  set('pb-rebalance-sub', d.is_rebalance_day
    ? 'last trading day of the week: set the new weights, trade at the next close'
    : 'next weekly rebalance (last trading day of the week)');

  const rows = (d.positions || []).map(p => {
    const w = p.weight || 0, t = p.target_today || 0;
    const delta = t - w;
    const sig = p.signal || '--';
    const sigCls = sig === 'LONG' ? 'text-emerald' : (sig === 'SHORT' ? 'text-rose' : 'text-slate');
    const note = p.note ? `<br><small title="${p.note}">${p.note}</small>` : '';
    return `<tr>
      <td><strong>${p.asset_id}</strong><br><small>${p.name || ''}</small>${note}</td>
      <td>${p.class || ''}</td>
      <td><strong>${pbPct(w)}</strong></td>
      <td>${pbMoney(p.dollars)}</td>
      <td>${pbPct(t)}</td>
      <td class="${Math.abs(delta) < 0.005 ? 'text-slate' : (delta > 0 ? 'text-emerald' : 'text-rose')}">${Math.abs(delta) < 0.0005 ? '0.0 pp' : `${delta > 0 ? '+' : ''}${(delta * 100).toFixed(1)} pp`}</td>
      <td>${pbPct(p.volatility_63d)}</td>
      <td class="${(p.return_12m || 0) >= 0 ? 'text-emerald' : 'text-rose'}">${pbSigned(p.return_12m)}</td>
      <td class="${sigCls}">${sig}</td>
    </tr>`;
  });
  rows.push(`<tr><td><strong>Cash</strong></td><td></td><td><strong>${d.cash_pct}%</strong></td><td>${pbMoney(d.capital * d.cash_pct / 100)}</td><td colspan="5"></td></tr>`);
  set('pb-holdings-tbody', rows.join(''));
  set('pb-excluded', (d.excluded || []).length
    ? '<strong>Not held:</strong> ' + d.excluded.map(e => `${e.asset_id} (${e.reason})`).join('; ') + '.'
    : '');

  // backtest table
  const statRows = [];
  (d.stats || []).forEach(row => {
    (d.series_names || []).forEach((name, i) => {
      const m = row[name] || {};
      statRows.push(`<tr>${i === 0 ? `<td rowspan="${d.series_names.length}"><strong>${row.period}</strong><br><small>${(row[name] || {}).days ?? 0} trading days</small></td>` : ''}
        <td>${name}</td><td>${pbSigned(m.cagr)}</td><td>${pbPct(m.volatility)}</td><td>${pbNum(m.sharpe)}</td><td>${pbPct(m.max_drawdown)}</td></tr>`);
    });
  });
  set('pb-stats-tbody', statRows.join(''));
  const fwd = d.forward_days || 0;
  set('pb-chart-sub', `Since ${d.chart.start}, weekly points. Forward test since go-live (${d.go_live}): ${fwd} trading day${fwd === 1 ? '' : 's'} so far.`);

  // survivor-free method check
  const mc = d.method_check;
  if (mc && mc.periods) {
    const labels = { trade_brain: 'Trade Brain (10% vol)', trade_brain_defensive: 'Trade Brain, defensive mode', equal_weight_industries: '49 industries, no risk control', market: 'Market buy & hold' };
    const keys = Object.keys(labels).filter(k => mc.periods[0] && mc.periods[0][k]);
    const mrows = [];
    mc.periods.forEach(row => {
      keys.forEach((k, i) => {
        const m = row[k] || {};
        mrows.push(`<tr>${i === 0 ? `<td rowspan="${keys.length}"><strong>${row.period}</strong></td>` : ''}<td>${labels[k]}</td><td>${pbSigned(m.cagr)}</td><td>${pbPct(m.volatility)}</td><td>${pbNum(m.sharpe)}</td><td>${pbPct(m.max_drawdown)}</td></tr>`);
      });
    });
    set('pb-method-tbody', mrows.join(''));
    set('pb-method-sub', `${mc.universe}. ${mc.assumptions}.`);
    set('pb-stress-tbody', (mc.stress || []).map(s => `<tr><td>${s.window}</td>${['trade_brain', 'trade_brain_defensive', 'equal_weight_industries', 'market'].map(k => s[k]
      ? `<td>${pbSigned(s[k].return)} <small>(worst ${pbPct(s[k].max_drawdown)})</small></td>` : '<td>--</td>').join('')}</tr>`).join(''));
  }
  set('pb-caveats', (d.caveats || []).map(c => `<li>${c}</li>`).join('') +
    (mc ? `<li>On the survivor-free data the Trade Brain was on average ${mc.average_invested_pct}% invested${mc.average_invested_pct_defensive != null ? ` (defensive mode ${mc.average_invested_pct_defensive}%)` : ''} and fully invested on ${mc.share_of_days_fully_invested}% of days: it gives up return in strong bull markets in exchange for much shallower drawdowns.</li>` : ''));

  if (typeof renderPortfolioCharts === 'function') renderPortfolioCharts(d.chart, d.series_names || []);
}
