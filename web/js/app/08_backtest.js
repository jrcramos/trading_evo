// --- Backtest Runner & Cached Loader ---
async function loadCachedBacktest(assetId) {
  if (!assetId) return;
  try {
    const res = await fetch(`/api/backtest/${assetId}`);
    if (res.ok) {
      const data = await res.json();
      if (data.success && data.backtest) {
        renderBacktestData(data.backtest);
      }
    }
  } catch (err) {
    // Non-blocking: no cached backtest exists yet
  }
}

// The backtest figures below were measured on the block used to choose the abstention thresholds. Say so, and put the
// walk-forward result (thresholds re-tuned before each cutoff) and the trivial baselines next to them.
async function loadBacktestHonestyNote(assetId) {
  const el = document.getElementById('bt-honesty-note');
  if (!el || !assetId) return;
  try {
    const res = await fetch(`/api/validation/${encodeURIComponent(assetId)}`);
    if (!res.ok) throw new Error(String(res.status));
    const v = await res.json();
    const wf = v.walk_forward && v.walk_forward.accuracy;
    el.textContent = '';
    const lead = document.createElement('strong');
    lead.textContent = 'Optimistic: these figures come from the block used to choose the thresholds. ';
    el.appendChild(lead);
    if (wf && wf.available) {
      const es = v.edge_status || {};
      el.appendChild(document.createTextNode(
        `Walk-forward for ${assetId}: ${wf.accuracy_pct}% on ${wf.independent_trades} independent trades (95% CI ${wf.ci95.low}% to ${wf.ci95.high}%) `
        + `versus always long ${v.walk_forward.always_long_pct}% and a direction-blind caller ${v.walk_forward.baseline_same_mix_pct}%. Verdict: ${es.label || 'n/a'}.`));
    } else {
      el.appendChild(document.createTextNode('No walk-forward result is available for this asset yet.'));
    }
    el.style.display = '';
  } catch (err) {
    el.style.display = 'none';
  }
}

function renderBacktestData(bt) {
  if (!bt) return;
  const elWinRate = document.getElementById('bt-win-rate');
  if (elWinRate) elWinRate.textContent = `${bt.win_rate_pct}%`;
  const elWinCounts = document.getElementById('bt-win-counts');
  if (elWinCounts) elWinCounts.textContent = `${bt.active_trades - Math.round(bt.active_trades * (1 - bt.win_rate_pct / 100))} Wins / ${bt.active_trades} Trades`;
  const elPF = document.getElementById('bt-profit-factor');
  if (elPF) elPF.textContent = bt.profit_factor;
  const elMaxDD = document.getElementById('bt-max-dd');
  if (elMaxDD) elMaxDD.textContent = `${bt.max_drawdown_pct}%`;
  const elCov = document.getElementById('bt-coverage');
  if (elCov) elCov.textContent = `${bt.coverage_pct}%`;
  const elAbstain = document.getElementById('bt-abstain-counts');
  if (elAbstain) elAbstain.textContent = `${bt.abstain_trades} Abstentions Filtered`;

  // Render Equity Chart
  renderBacktestChart(bt.equity_curve);
  loadBacktestHonestyNote(bt.asset_id);

  // Render Trades Table
  const tbody = document.getElementById('bt-trades-tbody');
  if (tbody && bt.recent_trades) {
    tbody.innerHTML = '';
    bt.recent_trades.forEach(t => {
      const tr = document.createElement('tr');
      const pnl = Number(t.pnl_pct || 0);
      const pnlCls = pnl >= 0 ? 'text-emerald' : 'text-rose';
      const pnlSign = pnl >= 0 ? '+' : '';
      const regStr = t.regime !== undefined ? `Regime ${t.regime}` : 'Active';
      const confStr = t.confidence !== undefined ? `${t.confidence}%` : '--%';
      const threshStr = t.threshold !== undefined ? `${t.threshold}%` : '--%';
      const dollarStr = (t.dollar_pnl !== undefined && t.dollar_pnl !== null) ? ` (${Number(t.dollar_pnl) < 0 ? '-' : '+'}$${Math.abs(Number(t.dollar_pnl)).toFixed(2)})` : '';
      tr.innerHTML = `
        <td>${t.date || '--'}</td>
        <td>${regStr}</td>
        <td><span class="direction-badge ${t.direction === 'LONG' ? 'badge-long' : 'badge-short'}">${t.direction || '--'}</span></td>
        <td>${confStr}</td>
        <td>${threshStr}</td>
        <td class="${pnlCls} font-mono">${pnlSign}${pnl.toFixed(2)}%${dollarStr}</td>
        <td><span class="badge ${t.result === 'WIN' ? 'badge-long' : 'badge-short'}">${t.result || 'DONE'}</span></td>
      `;
      tbody.appendChild(tr);
    });
  }
}

async function executeBacktest() {
  const assetId = document.getElementById('bt-asset-select').value;
  const testFrac = parseFloat(document.getElementById('bt-fraction-select').value);
  const btn = document.getElementById('btn-run-backtest');

  if (btn) {
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner" style="width:14px;height:14px;margin:0 4px;"></span> Testing...';
  }
  showToast(`Running causal walk-forward backtest on ${assetId}...`);

  try {
    const res = await fetch(`/api/backtest/${assetId}?test_fraction=${testFrac}&force_rerun=true`, { method: 'POST' });
    const data = await res.json();
    if (!data.success || !data.backtest) {
      throw new Error(data.detail || 'Backtest failed');
    }

    renderBacktestData(data.backtest);
    showToast(`Backtest complete! Profit Factor: ${data.backtest.profit_factor}, Win Rate: ${data.backtest.win_rate_pct}%`);
  } catch (err) {
    console.error('Backtest error:', err);
    showToast(`Backtest error: ${err.message}`, 'error');
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = '<span class="btn-icon">⚡</span> Execute Backtest';
    }
  }
}

async function executeModelOptimization(targetAssetId = null) {
  const assetId = targetAssetId || document.getElementById('bt-asset-select')?.value || document.getElementById('cfg-opt-asset-select')?.value || 'BTC';
  
  // Keep dropdowns in sync
  const selBt = document.getElementById('bt-asset-select');
  if (selBt) selBt.value = assetId;
  const selOpt = document.getElementById('cfg-opt-asset-select');
  if (selOpt) selOpt.value = assetId;

  const btnStudio = document.getElementById('btn-optimize-model');
  const btnSettings = document.getElementById('btn-settings-optimize-model');
  const badge = document.getElementById('asset-tuning-status-badge');

  [btnStudio, btnSettings].forEach(btn => {
    if (btn) {
      btn.disabled = true;
      btn.innerHTML = '<span class="spinner" style="width:14px;height:14px;margin:0 4px;"></span> Optimizing 196 Features...';
    }
  });

  if (badge) {
    badge.textContent = `Model: Optimizing ${assetId} (~60-90s)...`;
    badge.style.color = '#f59e0b';
    badge.style.borderColor = 'rgba(245, 158, 11, 0.4)';
    badge.style.background = 'rgba(245, 158, 11, 0.1)';
  }

  showToast(`Starting native feature screening & 63-model ensemble optimization for ${assetId}... This takes ~60-90s.`, 'info');

  try {
    const res = await fetch(`/api/pipeline/optimize/${assetId}`, { method: 'POST' });
    const data = await res.json();
    if (!data.success) {
      throw new Error(data.detail || 'Model optimization failed');
    }

    if (data.backtest && Object.keys(data.backtest).length > 0) {
      renderBacktestData(data.backtest);
    }
    showToast(`Native optimization for ${assetId} complete! New Accuracy: ${data.historical_accuracy?.directional_accuracy_pct || '--'}% (PF: ${data.historical_accuracy?.profit_factor || '--'})`);
    
    // Update tuning badge
    if (badge) {
      badge.textContent = `Model: ${assetId} Native Tuned (63 Models)`;
      badge.style.color = 'var(--emerald)';
      badge.style.borderColor = 'rgba(0, 230, 118, 0.3)';
      badge.style.background = 'rgba(0, 230, 118, 0.1)';
    }

    // Refresh Market Matrix to display updated accuracy badges
    loadAssetsMatrix();
  } catch (err) {
    console.error('Optimization error:', err);
    showToast(`Optimization error: ${err.message}`, 'error');
    if (badge) {
      badge.textContent = `Model: Optimization Failed`;
      badge.style.color = 'var(--rose)';
      badge.style.borderColor = 'rgba(255, 23, 68, 0.3)';
    }
  } finally {
    [btnStudio, btnSettings].forEach(btn => {
      if (btn) {
        btn.disabled = false;
        btn.innerHTML = '<span class="btn-icon">🔬</span> Optimize Native Features';
      }
    });
  }
}

