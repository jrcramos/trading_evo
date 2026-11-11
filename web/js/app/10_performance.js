// =========================================================================
// TAB 5: Live PnL & Performance Studio
// =========================================================================

let _perfTimeframe = '1Y';
let _perfAssetFilter = 'ALL';
let _perfScaleMode = 'pct';
let _activeBenchmarks = new Set(['BTC', 'SP500']);
let _perfDataCache = null;

function initPerformanceControls() {
  const pills = document.querySelectorAll('#perf-timeframe-pills button');
  pills.forEach(btn => {
    btn.addEventListener('click', () => {
      pills.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      _perfTimeframe = btn.getAttribute('data-perf-tf') || '1Y';
      loadPerformanceDashboard(true);
    });
  });

  const scalePills = document.querySelectorAll('#perf-scale-mode-pills button');
  scalePills.forEach(btn => {
    btn.addEventListener('click', () => {
      scalePills.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      _perfScaleMode = btn.getAttribute('data-scale-mode') || 'pct';
      updateBenchmarkChart();
    });
  });

  const assetFilter = document.getElementById('perf-asset-filter');
  if (assetFilter) {
    assetFilter.value = _perfAssetFilter;
    assetFilter.addEventListener('change', () => {
      _perfAssetFilter = assetFilter.value;
      loadPerformanceDashboard(true);
    });
  }

  const btnDefaults = document.getElementById('btn-perf-bench-defaults');
  if (btnDefaults) {
    btnDefaults.addEventListener('click', () => {
      _activeBenchmarks = new Set(['BTC', 'SP500']);
      syncBenchmarkChipClasses();
      updateBenchmarkChart();
    });
  }

  const btnAll = document.getElementById('btn-perf-bench-all');
  if (btnAll) {
    btnAll.addEventListener('click', () => {
      if (_perfDataCache && _perfDataCache.equity_curve && _perfDataCache.equity_curve.benchmarks) {
        _activeBenchmarks = new Set(Object.keys(_perfDataCache.equity_curve.benchmarks));
      } else {
        _activeBenchmarks = new Set(['BTC', 'SP500', 'ETH', 'NVDA', 'GOLD', 'SOL', 'GOOGL', 'BRK_B', 'JPY_USD']);
      }
      syncBenchmarkChipClasses();
      updateBenchmarkChart();
    });
  }

  const btnClear = document.getElementById('btn-perf-bench-clear');
  if (btnClear) {
    btnClear.addEventListener('click', () => {
      _activeBenchmarks.clear();
      syncBenchmarkChipClasses();
      updateBenchmarkChart();
    });
  }

  const btnRefresh = document.getElementById('btn-refresh-performance');
  if (btnRefresh) {
    btnRefresh.addEventListener('click', () => loadPerformanceDashboard(true));
  }
}

function syncBenchmarkChipClasses() {
  const container = document.getElementById('perf-benchmark-chips');
  if (!container) return;
  container.querySelectorAll('.perf-bench-chip').forEach(chip => {
    const aid = chip.getAttribute('data-bench-id');
    if (_activeBenchmarks.has(aid)) {
      chip.classList.add('active');
    } else {
      chip.classList.remove('active');
    }
  });
}

function updateBenchmarkChart() {
  if (_perfDataCache && _perfDataCache.equity_curve && typeof renderPerformanceEquityChart === 'function') {
    renderPerformanceEquityChart(_perfDataCache.equity_curve, {
      activeBenchmarks: _activeBenchmarks,
      scaleMode: _perfScaleMode,
    });
  }
}

function renderBenchmarkChips(benchmarks = {}) {
  const container = document.getElementById('perf-benchmark-chips');
  if (!container) return;

  container.innerHTML = '';
  const entries = Object.entries(benchmarks);
  if (entries.length === 0) {
    container.innerHTML = '<span style="font-size: 0.75rem; color: var(--text-muted);">No benchmark data available</span>';
    return;
  }

  entries.forEach(([aid, bm]) => {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = `perf-bench-chip ${_activeBenchmarks.has(aid) ? 'active' : ''}`;
    chip.setAttribute('data-bench-id', aid);
    chip.style.setProperty('--chip-color', bm.color || '#00F0FF');
    chip.style.setProperty('--chip-glow', `${bm.color || '#00F0FF'}44`);

    const retVal = bm.latest_return_pct ?? 0;
    const retSign = retVal >= 0 ? '+' : '';
    const retColor = retVal >= 0 ? 'text-emerald' : 'text-rose';

    chip.innerHTML = `
      <span class="chip-dot"></span>
      <span>${escapeHtml(bm.name || aid)}</span>
      <span class="chip-ret ${retColor}">${retSign}${retVal.toFixed(1)}%</span>
    `;

    chip.addEventListener('click', () => {
      if (_activeBenchmarks.has(aid)) {
        _activeBenchmarks.delete(aid);
        chip.classList.remove('active');
      } else {
        _activeBenchmarks.add(aid);
        chip.classList.add('active');
      }
      updateBenchmarkChart();
    });

    container.appendChild(chip);
  });
}

// Where the live price sits on the SL -> TP band, how far it has travelled from entry toward the take-profit
// (negative = toward the stop) and the result in R (multiples of the stop distance). Mirrors core/portfolio_analytics.py.
function tpslCalc(p, price) {
  const entry = Number(p.entry_price), tp = Number(p.take_profit), sl = Number(p.stop_loss);
  const sgn = p.direction === 'LONG' ? 1 : -1;
  const band = sgn * (tp - sl);
  const unreal = entry > 0 ? sgn * (price - entry) / entry * 100 : 0;
  const tpDist = entry > 0 ? Math.abs(tp - entry) / entry * 100 : 0;
  const slDist = entry > 0 ? Math.abs(entry - sl) / entry * 100 : 0;
  const clamp = (v) => Math.max(0, Math.min(100, v));
  return {
    unrealizedPct: unreal,
    gauge: band > 0 ? clamp(sgn * (price - sl) / band * 100) : 50,
    entryGauge: band > 0 ? clamp(sgn * (entry - sl) / band * 100) : 50,
    progressToTp: tp > 0 && tpDist > 0 ? unreal / tpDist * 100 : 0,   // no take-profit (evolved strategy): no progress figure
    r: slDist > 0 ? unreal / slDist : 0,
  };
}

// The bar runs from the ENTRY marker to the needle: green toward the take-profit, red toward the stop.
function applyGauge(tr, p) {
  const fill = tr.querySelector('.tpsl-fill');
  const needle = tr.querySelector('.tpsl-needle');
  const tick = tr.querySelector('.tpsl-entry-tick');
  const label = tr.querySelector('.tpsl-label-pct');
  const sub = tr.querySelector('.tpsl-sub');
  const g = Number(p.gauge_pct), e = Number(p.entry_gauge_pct ?? 50);
  if (fill) {
    fill.style.left = `${Math.min(g, e)}%`;
    fill.style.width = `${Math.abs(g - e)}%`;
    fill.className = `tpsl-fill ${p.unrealized_pct >= 0 ? 'tpsl-fill-win' : 'tpsl-fill-loss'}`;
  }
  if (needle) needle.style.left = `${g}%`;
  if (tick) tick.style.left = `${e}%`;
  const prog = Number(p.progress_to_tp_pct ?? 0), r = Number(p.r_multiple ?? 0);
  if (label) {
    label.textContent = `${prog >= 0 ? '+' : ''}${prog.toFixed(0)}% to TP`;
    label.classList.toggle('tpsl-away', prog < 0);
  }
  if (sub) sub.textContent = `${r >= 0 ? '+' : ''}${r.toFixed(2)}R  (1R = distance to stop)`;
}

function renderScoreboard(sb) {
  if (!sb) return;
  const $ = (id) => document.getElementById(id);
  const closed = sb.closed || {}, base = sb.baselines || {}, dirs = sb.by_direction || {}, verdict = sb.verdict || {}, open = sb.open || {};
  const pct = (v) => (v == null ? '--' : `${Number(v).toFixed(1)}%`);
  const signed = (v) => (v == null ? '--' : `${v >= 0 ? '+' : ''}${Number(v).toFixed(2)}%`);
  const money = (v) => `${v >= 0 ? '+' : '-'}$${Math.abs(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  const set = (id, text) => { const el = $(id); if (el) el.textContent = text; };

  const badge = $('sb-verdict-badge');
  if (badge) {
    badge.textContent = verdict.label || '--';
    badge.className = `badge ${verdict.level === 'supported' ? 'badge-emerald' : (verdict.level === 'no_edge' ? 'badge-rose' : 'badge-neutral')}`;
  }
  set('sb-closed', closed.n ?? 0);
  set('sb-closed-sub', `${closed.independent ?? 0} independent; ${verdict.needed_independent ?? 30} needed to judge`);
  set('sb-winrate', closed.n ? pct(closed.win_rate_pct) : '--');
  set('sb-winrate-sub', closed.n && closed.ci95 ? `95% CI ${closed.ci95.low}% to ${closed.ci95.high}% (${closed.wins}W / ${closed.losses}L)` : 'no closed trades yet');
  set('sb-always-long', pct(base.always_long_win_pct));
  set('sb-blind', pct(base.blind_same_mix_win_pct));
  set('sb-bar-sub', base.bar_pct != null ? `bar to beat: ${base.bar_pct}% (best of this, always-long, 50%)` : 'the bar is the best of this, always-long and 50%');
  set('sb-mean', closed.n ? signed(closed.mean_pnl_pct) : '--');
  set('sb-mean-sub', base.always_long_mean_pct != null ? `holding the market over the same windows: ${signed(base.always_long_mean_pct)}` : ' ');
  set('sb-open', `${open.count ?? 0} in ${open.distinct_assets ?? 0} assets`);
  const clusters = Object.entries(open.by_cluster || {}).map(([k, v]) => `${k} x${v}`).join(', ');
  set('sb-open-sub', `${open.count ? money(open.floating_dollar_pnl ?? 0) + ' floating. ' : ''}${clusters}`.trim() || ' ');

  const l = dirs.long || {}, sh = dirs.short || {};
  const sideTxt = (name, d) => (d.n ? `${name}: ${d.n} closed, ${pct(d.win_rate_pct)} won (the market moved that way in ${pct(d.market_moved_that_way_pct)} of those windows).` : `${name}: none closed yet.`);
  set('sb-verdict-text', `${verdict.reason || ''} ${sideTxt('Longs', l)} ${sideTxt('Shorts', sh)} ${sb.open && sb.open.note ? sb.open.note : ''}`.trim());

  const fl = sb.forward_ledger;
  set('sb-ledger', fl
    ? `Forward test of the market-context filter: ${fl.logged_rows ?? 0} readings logged, ${fl.resolved_rows ?? 0} resolved; ${fl.favorable_independent ?? 0} of ${fl.min_independent_favorable ?? 30} independent favorable trades needed before any verdict (${fl.status || ''}${fl.first_resolved_expected ? '; first outcomes expected ' + fl.first_resolved_expected : ''}).`
    : '');

  const tbody = $('sb-trades-tbody');
  if (tbody) {
    const rows = sb.trades || [];
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="text-center">No closed real trades yet.</td></tr>';
    } else {
      tbody.innerHTML = '';
      rows.slice().reverse().forEach((t) => {
        const tr = document.createElement('tr');
        const cls = (v) => (v == null ? '' : (v >= 0 ? 'text-emerald' : 'text-rose'));
        tr.innerHTML = `
          <td><strong>${escapeHtml(t.asset_id)}</strong></td>
          <td><span class="direction-badge ${t.direction === 'LONG' ? 'badge-long' : 'badge-short'}">${escapeHtml(t.direction)}</span></td>
          <td>${escapeHtml(t.entry_date)}</td>
          <td>${escapeHtml(t.exit_date)}</td>
          <td class="${cls(t.pnl_pct)}"><strong>${signed(t.pnl_pct)}</strong></td>
          <td class="${cls(t.market_move_pct)}">${signed(t.market_move_pct)}</td>
          <td class="${cls(t.vs_always_long_pct)}">${signed(t.vs_always_long_pct)}</td>`;
        tbody.appendChild(tr);
      });
    }
  }
}

async function loadPerformanceDashboard(forceReload = false) {
  const tbody = document.getElementById('perf-active-tbody');
  if (!tbody) return;

  try {
    const url = `/api/performance?timeframe=${_perfTimeframe}${_perfAssetFilter && _perfAssetFilter !== 'ALL' ? `&asset_id=${_perfAssetFilter}` : ''}`;
    const res = await fetch(url);
    const data = await res.json();
    if (!data || !data.success) return;

    _perfDataCache = data;
    renderScoreboard(data.scoreboard);
    const kpis = data.kpis || {};
    const kpiNote = document.getElementById('perf-kpi-note');
    if (kpiNote) {
      const sbc = (data.scoreboard && data.scoreboard.closed) || {};
      kpiNote.innerHTML = `<strong>These statistics describe ${kpis.total_closed_trades ?? 0} closed real trade${(kpis.total_closed_trades ?? 0) === 1 ? '' : 's'} (${sbc.independent ?? 0} independent).</strong> `
        + 'Sharpe, profit factor, drawdown and expectancy are not meaningful below about 30 independent trades; treat them as a log, not evidence.';
    }
    const active = data.active_positions || [];
    const equity = data.equity_curve || {};
    const attribution = data.asset_attribution || [];
    const dir = data.direction_breakdown || {};

    // 1. Populate KPI Cards
    const elRealized = document.getElementById('perf-stat-realized-pnl');
    const elClosedTrades = document.getElementById('perf-stat-closed-trades');
    const elFloating = document.getElementById('perf-stat-floating-pnl');
    const elActiveCount = document.getElementById('perf-stat-active-count');
    const elSharpe = document.getElementById('perf-stat-sharpe');
    const elSortino = document.getElementById('perf-stat-sortino');
    const elPF = document.getElementById('perf-stat-profit-factor');
    const elWR = document.getElementById('perf-stat-winrate');
    const elWL = document.getElementById('perf-stat-winloss');
    const elMaxDD = document.getElementById('perf-stat-max-dd');
    const elExp = document.getElementById('perf-stat-expectancy');
    const elPayoff = document.getElementById('perf-stat-payoff');

    const fmtMoney = (v) => `${v >= 0 ? '+' : '-'}$${Math.abs(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

    if (elRealized) {
      const val = kpis.total_realized_dollar ?? 0;
      elRealized.textContent = fmtMoney(val);
      elRealized.className = `stat-value ${val >= 0 ? 'text-emerald' : 'text-rose'}`;
    }
    if (elClosedTrades) elClosedTrades.textContent = `${kpis.total_closed_trades ?? '--'} Closed Trades`;

    if (elFloating) {
      const val = kpis.floating_dollar_pnl ?? 0;
      elFloating.textContent = fmtMoney(val);
      elFloating.className = `stat-value ${val >= 0 ? 'text-cyan' : 'text-rose'}`;
    }
    if (elActiveCount) elActiveCount.textContent = `${kpis.active_positions_count ?? 0} Active Positions (${kpis.floating_pct ?? 0}%)`;

    if (elSharpe) {
      const s = kpis.sharpe_ratio ?? 0;
      elSharpe.textContent = `${s.toFixed(2)}`;
      elSharpe.className = `stat-value ${s >= 1.5 ? 'text-emerald' : (s >= 1.0 ? 'text-cyan' : 'text-amber')}`;
    }
    if (elSortino) elSortino.textContent = `${(kpis.sortino_ratio ?? 0).toFixed(2)}`;

    if (elPF) {
      const pf = kpis.profit_factor ?? 0;
      elPF.textContent = `${pf.toFixed(2)}`;
      elPF.className = `stat-value ${pf >= 2.0 ? 'text-emerald' : (pf >= 1.2 ? 'text-cyan' : 'text-rose')}`;
    }

    if (elWR) {
      const wr = kpis.win_rate ?? 0;
      elWR.textContent = `${wr.toFixed(1)}%`;
      elWR.className = `stat-value ${wr >= 60 ? 'text-emerald' : (wr >= 50 ? 'text-amber' : 'text-rose')}`;
    }
    if (elWL) elWL.textContent = `${kpis.winning_trades ?? 0} Wins / ${kpis.losing_trades ?? 0} Losses`;

    if (elMaxDD) {
      const dd = kpis.max_drawdown_pct ?? 0;
      elMaxDD.textContent = `-${dd.toFixed(2)}%`;
      elMaxDD.className = `stat-value ${dd <= 25 ? 'text-emerald' : (dd <= 45 ? 'text-amber' : 'text-rose')}`;
    }

    const elUW = document.getElementById('perf-stat-underwater');
    if (elUW) elUW.textContent = `Under water: ${kpis.current_days_under_water ?? 0} days (longest ${kpis.longest_days_under_water ?? 0} days)`;

    if (elExp) {
      const exp = kpis.expectancy_pct ?? 0;
      elExp.textContent = `${exp >= 0 ? '+' : ''}${exp.toFixed(2)}%`;
      elExp.className = `stat-value ${exp >= 0 ? 'text-cyan' : 'text-rose'}`;
    }

    if (elPayoff) elPayoff.textContent = `${(kpis.payoff_ratio ?? 0).toFixed(2)}`;

    // 2. Populate Active Mark-to-Market Positions
    const activeBadge = document.getElementById('perf-active-badge');
    if (activeBadge) activeBadge.textContent = `${active.length} Open ${active.length === 1 ? 'Trade' : 'Trades'}`;

    if (active.length === 0) {
      tbody.innerHTML = '<tr><td colspan="10" class="text-center" style="padding: 24px; color: var(--text-muted);">🛡️ No active trades currently open. 100% capital preserved in collateral.</td></tr>';
    } else {
      tbody.innerHTML = '';
      active.forEach(p => {
        const tr = document.createElement('tr');
        tr.setAttribute('data-asset-id', p.asset_id);
        if (p.id) tr.setAttribute('data-trade-id', p.id);
        const dirCls = p.direction === 'LONG' ? 'badge-long' : 'badge-short';
        const unPnlCls = p.unrealized_pct >= 0 ? 'text-emerald' : 'text-rose';
        const unDollarCls = p.unrealized_dollar >= 0 ? 'text-emerald' : 'text-rose';

        const fmtP = (num) => {
          if (!num && num !== 0) return '--';
          const v = Number(num);
          if (v >= 10) return `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
          return `$${v.toFixed(4)}`;
        };

        tr.innerHTML = `
          <td>
            <div><strong>${escapeHtml(p.asset_id)}</strong> <small style="color: var(--text-muted); font-size: 0.75rem;">${escapeHtml(p.asset_name)}</small></div>
            <div style="font-size: 0.72rem; color: var(--color-cyan); margin-top: 2px;">Entry: ${escapeHtml(p.entry_date || '--')}</div>
          </td>
          <td><span class="direction-badge ${dirCls}">${escapeHtml(p.direction)}</span></td>
          <td>${fmtP(p.entry_price)}</td>
          <td><strong style="color: var(--color-cyan);" class="perf-live-price">${fmtP(p.current_price)}</strong></td>
          <td class="perf-cell-pct"><strong class="perf-unrealized-pct ${unPnlCls}">${p.unrealized_pct >= 0 ? '+' : ''}${p.unrealized_pct.toFixed(2)}%</strong></td>
          <td class="perf-cell-dollar"><strong class="perf-unrealized-dollar ${unDollarCls}">${p.unrealized_dollar >= 0 ? '+' : '-'}$${Math.abs(p.unrealized_dollar).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</strong></td>
          <td>
            <div class="tpsl-progress-wrapper" title="SL: ${fmtP(p.stop_loss)} | Entry: ${fmtP(p.entry_price)} | Current: ${fmtP(p.current_price)} | TP: ${Number(p.take_profit) > 0 ? fmtP(p.take_profit) : 'none (evolved strategy)'}">
              <div class="tpsl-labels">
                <span class="tpsl-label-sl">SL ${fmtP(p.stop_loss)}</span>
                <span class="tpsl-label-pct"></span>
                <span class="tpsl-label-tp">TP ${Number(p.take_profit) > 0 ? fmtP(p.take_profit) : 'none'}</span>
              </div>
              <div class="tpsl-track">
                <div class="tpsl-fill"></div>
                <div class="tpsl-entry-tick" title="Entry"></div>
                <div class="tpsl-needle"></div>
              </div>
              <span class="tpsl-sub"></span>
            </div>
          </td>
          <td><span class="badge badge-neutral">Day ${p.days_active}/21</span></td>
          <td>${fmtP(p.position_size_usd)}<span class="pos-size-sub">margin ${fmtP(p.margin_usd)} x ${Number(p.leverage || 1).toFixed(0)}</span></td>
          <td><span class="badge badge-indigo" style="font-size: 0.75rem;">${escapeHtml(p.regime_name)}</span></td>
        `;
        applyGauge(tr, p);
        tbody.appendChild(tr);
      });
    }

    // 3. Render Benchmark Selector & Charts
    renderBenchmarkChips(equity.benchmarks || {});

    if (typeof renderPerformanceEquityChart === 'function') {
      renderPerformanceEquityChart(equity, {
        activeBenchmarks: _activeBenchmarks,
        scaleMode: _perfScaleMode,
      });
    }
    if (typeof renderPerformanceDrawdownChart === 'function') {
      renderPerformanceDrawdownChart(equity);
    }

    const currentDdLabel = document.getElementById('perf-current-dd');
    if (currentDdLabel && equity.drawdown && equity.drawdown.length) {
      const lastDd = equity.drawdown[equity.drawdown.length - 1];
      currentDdLabel.textContent = `${lastDd.toFixed(2)}% from peak`;
    }

    // 4. Asset Profit Attribution Table
    const attrTbody = document.getElementById('perf-attribution-tbody');
    if (attrTbody) {
      if (attribution.length === 0) {
        attrTbody.innerHTML = '<tr><td colspan="5" class="text-center">No closed trades for attribution.</td></tr>';
      } else {
        attrTbody.innerHTML = '';
        attribution.forEach(a => {
          const row = document.createElement('tr');
          const pnlCls = a.total_dollar_pnl >= 0 ? 'text-emerald' : 'text-rose';
          row.innerHTML = `
            <td><strong>${escapeHtml(a.asset_id)}</strong> <small style="color: var(--text-muted);">${escapeHtml(a.asset_name)}</small></td>
            <td>${a.trades} (${a.wins}W / ${a.losses}L)</td>
            <td><strong class="${a.win_rate >= 55 ? 'text-emerald' : 'text-amber'}">${a.win_rate.toFixed(1)}%</strong></td>
            <td class="${a.avg_return_pct >= 0 ? 'text-cyan' : 'text-rose'}">${a.avg_return_pct >= 0 ? '+' : ''}${a.avg_return_pct.toFixed(2)}%</td>
            <td class="${pnlCls}"><strong>${a.total_dollar_pnl >= 0 ? '+' : '-'}$${Math.abs(a.total_dollar_pnl).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</strong></td>
          `;
          attrTbody.appendChild(row);
        });
      }
    }

    // 5. Directional Breakdown
    if (dir.long) {
      const elLPnl = document.getElementById('perf-long-pnl');
      const elLWr = document.getElementById('perf-long-wr');
      const elLCnt = document.getElementById('perf-long-count');
      if (elLPnl) elLPnl.textContent = fmtMoney(dir.long.total_dollar_pnl);
      if (elLWr) elLWr.textContent = `${dir.long.win_rate.toFixed(1)}%`;
      if (elLCnt) elLCnt.textContent = `${dir.long.count} trades`;
    }
    if (dir.short) {
      const elSPnl = document.getElementById('perf-short-pnl');
      const elSWr = document.getElementById('perf-short-wr');
      const elSCnt = document.getElementById('perf-short-count');
      if (elSPnl) elSPnl.textContent = fmtMoney(dir.short.total_dollar_pnl);
      if (elSWr) elSWr.textContent = `${dir.short.win_rate.toFixed(1)}%`;
      if (elSCnt) elSCnt.textContent = `${dir.short.count} trades`;
    }
  } catch (err) {
    console.error('Failed to load performance dashboard:', err);
  }
}

function updatePerformanceLiveTicks(board) {
  if (!board || !Array.isArray(board) || !_perfDataCache) return;
  const tbody = document.getElementById('perf-active-tbody');
  if (!tbody) return;

  const quoteMap = {};
  board.forEach(item => {
    if (item && item.id && item.price) {
      quoteMap[item.id.toUpperCase()] = Number(item.price);
    }
  });

  const active = _perfDataCache.active_positions || [];
  if (active.length === 0) return;

  let totalFloatingDollar = 0;
  let hasUpdatedAny = false;

  active.forEach(p => {
    const aid = (p.asset_id || '').toUpperCase();
    const liveP = quoteMap[aid];
    if (liveP && liveP > 0) {
      p.current_price = liveP;
      const m = tpslCalc(p, liveP);
      p.unrealized_pct = m.unrealizedPct;
      p.unrealized_dollar = Number((p.position_size_usd * (p.unrealized_pct / 100.0)).toFixed(2));
      p.gauge_pct = m.gauge;
      p.entry_gauge_pct = m.entryGauge;
      p.progress_to_tp_pct = m.progressToTp;
      p.r_multiple = m.r;
      hasUpdatedAny = true;
    }
    totalFloatingDollar += (p.unrealized_dollar || 0);
  });

  if (!hasUpdatedAny) return;

  // In-place DOM update for table rows
  const rows = tbody.querySelectorAll('tr[data-trade-id], tr[data-asset-id]');
  rows.forEach(tr => {
    const tid = tr.getAttribute('data-trade-id');
    const aid = tr.getAttribute('data-asset-id');
    const p = (tid ? active.find(item => String(item.id) === String(tid)) : null) || active.find(item => item.asset_id === aid);
    if (!p) return;

    const fmtP = (num) => {
      if (!num && num !== 0) return '--';
      const v = Number(num);
      if (v >= 10) return `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
      return `$${v.toFixed(4)}`;
    };

    const priceCell = tr.querySelector('.perf-live-price');
    if (priceCell) priceCell.textContent = fmtP(p.current_price);

    const retCell = tr.querySelector('.perf-unrealized-pct');
    if (retCell) {
      retCell.textContent = `${p.unrealized_pct >= 0 ? '+' : ''}${p.unrealized_pct.toFixed(2)}%`;
      retCell.className = `perf-unrealized-pct ${p.unrealized_pct >= 0 ? 'text-emerald' : 'text-rose'}`;
    }

    const dollarCell = tr.querySelector('.perf-unrealized-dollar');
    if (dollarCell) {
      dollarCell.textContent = `${p.unrealized_dollar >= 0 ? '+' : '-'}$${Math.abs(p.unrealized_dollar).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
      dollarCell.className = `perf-unrealized-dollar ${p.unrealized_dollar >= 0 ? 'text-emerald' : 'text-rose'}`;
    }

    applyGauge(tr, p);

    const wrapper = tr.querySelector('.tpsl-progress-wrapper');
    if (wrapper) wrapper.title = `SL: ${fmtP(p.stop_loss)} | Entry: ${fmtP(p.entry_price)} | Current: ${fmtP(p.current_price)} | TP: ${Number(p.take_profit) > 0 ? fmtP(p.take_profit) : 'none (evolved strategy)'}`;
  });

  // Update floating PnL stat card and active count % without re-rendering everything
  const elFloating = document.getElementById('perf-stat-floating-pnl');
  if (elFloating) {
    const fmtMoney = (v) => `${v >= 0 ? '+' : '-'}$${Math.abs(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
    elFloating.textContent = fmtMoney(totalFloatingDollar);
    elFloating.className = `stat-value ${totalFloatingDollar >= 0 ? 'text-cyan' : 'text-rose'}`;
  }

  const elActiveCount = document.getElementById('perf-stat-active-count');
  if (elActiveCount && _perfDataCache) {
    const initCap = (_perfDataCache.meta && _perfDataCache.meta.initial_capital) ? _perfDataCache.meta.initial_capital : 1000.0;
    const floatPct = initCap > 0 ? ((totalFloatingDollar / initCap) * 100.0).toFixed(2) : '0.00';
    elActiveCount.textContent = `${active.length} Active Positions (${floatPct}%)`;
  }
}

