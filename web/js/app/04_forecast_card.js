// --- Forecast & Trade Card Engine ---

// --- Forecast & Trade Card Engine ---

let _allocInFlight = false;
async function renderAllocationWidget() {
  const summaryEl = document.getElementById('alloc-summary');
  const rowsEl = document.getElementById('alloc-rows');
  const notesEl = document.getElementById('alloc-notes');
  if (!summaryEl || !rowsEl || _allocInFlight) return;
  _allocInFlight = true;
  try {
    const res = await fetch('/api/allocation');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const a = await res.json();
    const s = a.summary || {};
    const usd = (v) => `$${Number(v || 0).toLocaleString(undefined, { maximumFractionDigits: 2 })}`;
    rowsEl.replaceChildren();
    if (!a.allocations || a.allocations.length === 0) {
      summaryEl.textContent = `No active trades to size. Keep ${usd(a.capital)} in cash.`;
    } else {
      summaryEl.textContent =
        `Margin ${usd(s.total_margin_usd)} of ${usd(a.capital)} (${usd(s.cash_reserve_usd)} cash) | ` +
        `worst case if all stops hit: -${usd(s.portfolio_heat_usd)} (${s.portfolio_heat_pct}%) | ` +
        `expected 21d: ${usd(s.expected_return_usd_21d)}`;
      a.allocations.forEach((r) => {
        const row = document.createElement('div');
        row.className = 'k-metric';
        const lbl = document.createElement('span');
        lbl.className = 'k-lbl';
        const byEvo = r.sized_by === 'evo';
        lbl.textContent = `${r.asset_id} ${r.direction}${byEvo ? ' (evolved strategy)' : (r.edge_proven ? '' : ' (probe, edge unproven)')}`;
        const val = document.createElement('span');
        val.className = 'k-val text-emerald';
        val.textContent = `${usd(r.margin_usd)} margin`;
        const sub = document.createElement('span');
        sub.className = 'k-sub';
        sub.textContent = byEvo
          ? `notional ${usd(r.notional_usd)} (effective ${Number(r.leverage).toFixed(2)}x on the whole share) | worst case ${usd(r.risk_usd)} (${r.risk_pct}%) | the strategy's own size`
          : `notional ${usd(r.notional_usd)} | risk ${usd(r.risk_usd)} (${r.risk_pct}%) | p_win ${(r.p_win_used * 100).toFixed(1)}%`;
        row.append(lbl, val, sub);
        rowsEl.appendChild(row);
      });
    }
    if (notesEl) {
      const bind = (s.binding_constraints || []).join('; ');
      notesEl.textContent = (bind ? `Limits hit: ${bind}. ` : '') + (a.assumptions || '');
    }
  } catch (e) {
    summaryEl.textContent = `Allocation unavailable: ${e.message}`;
  } finally {
    _allocInFlight = false;
  }
}

// Forecast range: since 2026-10-02 the calibrated 21-day band from volatility-routed experts IS the fan's P5 / P25 / P75 / P95 and the card's stop-loss
// (signal.range_source === 'moe'); the KNN's old band is shown for comparison. Scored on the forward ledger.
function renderMoeCard(signal) {
  const card = document.getElementById('moe-card');
  const legend = document.getElementById('legend-moe');
  const moe = signal && signal.moe_forecast;
  if (!card) return;
  renderRangeLegend(signal);
  if (!moe || !moe.terminal_pct) {
    card.style.display = 'none';
    return;
  }
  const f = (x, d = 1) => (typeof x === 'number' && isFinite(x)) ? `${x >= 0 ? '+' : ''}${x.toFixed(d)}%` : 'n/a';
  const usedByFan = signal.range_source === 'moe';
  const avgFan = signal.range_source === 'timescales';
  const srcTag = document.getElementById('moe-source-tag');
  if (srcTag) srcTag.textContent = usedByFan ? 'mixture of experts: the range the fan, the stop-loss and the card use'
    : (avgFan ? 'mixture of experts (shown for comparison: the fan and the stop-loss use the average of the KNNs)' : 'mixture of experts (shown for comparison: this run kept the KNN band)');
  const t = moe.terminal_pct;
  const set = (id, html) => { const el = document.getElementById(id); if (el) el.innerHTML = html; };
  set('moe-range-line', `5%: <strong>${f(t.p5)}</strong> &nbsp;|&nbsp; 25%: ${f(t.p25)} &nbsp;|&nbsp; median <strong>${f(t.p50)}</strong> &nbsp;|&nbsp; 75%: ${f(t.p75)} &nbsp;|&nbsp; 95%: <strong>${f(t.p95)}</strong> &nbsp;<span style="color:#94A3B8">(from the last closed bar ${moe.as_of}; a 90% range, not a forecast of direction)</span>`);
  const k = moe.knn_band;
  if (k && typeof k.p5_pct === 'number') {
    const ratio = (moe.width_vs_knn != null) ? ` The KNN fan is ${moe.width_vs_knn >= 1 ? 'narrower' : 'wider'} by a factor of ${(moe.width_vs_knn >= 1 ? moe.width_vs_knn : 1 / moe.width_vs_knn).toFixed(2)}.` : '';
    const above = k.p5_pct > 0 ? ' <strong style="color:#FBBF24">Its 5% line was above today\'s price: it claimed a 95% chance of a rise.</strong>' : '';
    const why = (usedByFan || avgFan) ? '' : ` <strong style="color:#FBBF24">This run kept the KNN band${signal.range_note ? ` (${signal.range_note})` : ''}.</strong>`;
    set('moe-vs-knn-line', `${usedByFan ? 'Previous KNN band' : (avgFan ? 'Daily KNN&#39;s own band' : 'KNN band')} (p5 to p95): ${f(k.p5_pct)} to ${f(k.p95_pct)}.${ratio}${above}${why}`);
  } else {
    set('moe-vs-knn-line', '');
  }
  const r = moe.regime || {};
  const g = (moe.experts && moe.experts.groups) || {};
  const names = { A: 'plain analogs', T: 'trust-weighted analogs', N: 'neural', B: 'empirical shape', V: 'volatility model' };
  const mix = Object.entries(g).sort((a, b) => b[1] - a[1]).map(([key, w]) => `${names[key] || key} ${(w * 100).toFixed(0)}%`).join(', ');
  const pct = (x) => (typeof x === 'number') ? `${Math.round(x * 100)}th pct` : 'n/a';
  set('moe-regime-line', `Volatility regime: ${assetLabel(signal)} <strong>${r.asset_regime || 'n/a'}</strong> (${pct(r.asset_pct)}), market <strong>${r.global_regime || 'n/a'}</strong> (${pct(r.global_pct)}) &nbsp;|&nbsp; experts called: ${mix || 'n/a'}${moe.stale ? ' &nbsp;|&nbsp; <strong style="color:#FBBF24">stale: retrain</strong>' : ''}`);
  const ev = moe.evidence || {};
  const pooled = ev.pooled, asset = ev.asset;
  const parts = [];
  if (asset && typeof asset.cov90_pct === 'number') {
    parts.push(`${signal.asset_id || 'this asset'}, out of time ${ev.years || ''}: the 90% band held ${asset.cov90_pct.toFixed(0)}% of outcomes${typeof asset.knn_cov90_pct === 'number' ? ` (plain-KNN-style band: ${asset.knn_cov90_pct.toFixed(0)}%)` : ''}`);
  }
  if (pooled && typeof pooled.pinball_gain_vs_knn_pct === 'number') {
    parts.push(`all nine assets: ${pooled.pinball_gain_vs_knn_pct >= 0 ? '+' : ''}${pooled.pinball_gain_vs_knn_pct.toFixed(1)}% better range score than the plain KNN band`);
  }
  const rs = signal.regime_context && signal.regime_context.live_track && signal.regime_context.live_track.range_scorecard;
  if (rs && rs.rows > 0 && rs.moe && rs.knn) {
    parts.push(`live since go-live: ${rs.independent_windows} independent windows resolved, the 90% band held ${rs.moe.coverage90_pct}% (KNN fan ${rs.knn.coverage90_pct}%), verdict ${String(rs.verdict).startsWith('withheld') ? 'withheld until 100 windows' : 'available'}`);
  } else {
    parts.push('live record: nothing resolved yet (the first outcomes arrive about 2026-10-31)');
  }
  parts.push(avgFan ? '<em>a range, not a direction; this run the fan, take-profit and stop-loss come from the average of the KNNs</em>'
    : '<em>a range, not a direction: no direction skill; the KNN still makes the call and sets the take-profit</em>');
  set('moe-evidence-line', parts.join(' &nbsp;|&nbsp; '));
  const body = document.getElementById('moe-analogs-body');
  if (body) {
    const sim = (x) => (typeof x === 'number') ? x.toFixed(2) : '–';
    body.innerHTML = (moe.analogs || []).map(a => `<tr style="border-top: 1px solid rgba(255,255,255,0.06);"><td style="padding: 3px 6px;">${a.asset}</td><td style="padding: 3px 6px;">${a.date}</td><td style="padding: 3px 6px;">${a.trust_pct}%</td><td style="padding: 3px 6px;">${sim(a.sim_shape)}</td><td style="padding: 3px 6px;">${sim(a.sim_indicators)}</td><td style="padding: 3px 6px;">${sim(a.sim_context)}</td><td style="padding: 3px 6px;">${f(a.fwd21_pct)}</td></tr>`).join('');
  }
  card.style.display = 'block';
}

// Legend for the fan's lines: where the band comes from this run (the KNN average, the mixture of experts or the daily KNN's own band).
function renderRangeLegend(signal) {
  const src = signal && signal.range_source;
  const n = (signal && signal.fan_knns && signal.fan_knns.length) || 0;
  const tag = src === 'timescales' ? `, average of ${n} KNNs` : (src === 'moe' ? ', mixture of experts' : '');
  const l90 = document.getElementById('legend-range-90');
  const l50 = document.getElementById('legend-range-50');
  const lmed = document.getElementById('legend-median');
  if (l90) l90.textContent = `90% Limits (P5 / P95)${tag}`;
  if (l50) l50.textContent = `50% Core (P25 / P75)${tag}`;
  if (lmed) lmed.textContent = src === 'timescales' ? `Median (P50), average of ${n} KNNs` : 'Median (P50)';
  const legend = document.getElementById('legend-moe');
  const lbl = document.getElementById('legend-moe-label');
  if (legend) legend.style.display = (src === 'moe' || src === 'timescales') && signal.knn_fan ? 'inline-flex' : 'none';
  if (lbl) lbl.textContent = src === 'timescales' ? 'Daily KNN alone (median, P5 / P95)' : 'Previous KNN band (P5 / P95)';
}

// Timescale KNNs (MATLAB multiscale_knn.m / stride_knn.m): weekly and 2- to 6-bar (every k-th daily close), their
// agreement, and each one's walk-forward record for this asset. When signal.range_source === 'timescales' the fan is their average.
function renderMultiscaleBar(signal) {
  const bar = document.getElementById('multiscale-info-bar');
  const ms = signal && signal.multiscale_knn;
  const f = (x) => (typeof x === 'number' && isFinite(x)) ? `${x >= 0 ? '+' : ''}${x.toFixed(1)}%` : 'n/a';
  const set = (id, html) => { const el = document.getElementById(id); if (el) el.innerHTML = html; };
  const show = (id, on) => { const el = document.getElementById(id); if (el) el.style.display = on ? 'inline-flex' : 'none'; };
  if (!ms) { if (bar) bar.style.display = 'none'; show('legend-ms-weekly', false); show('legend-ms-strides', false); return; }

  const w = ms.weekly;
  const wOk = !!(w && w.available);
  show('legend-ms-weekly', wOk);
  if (wOk) {
    const knots = (w.knot_dates || []).map((d, i) => `${d} ${Number(w.knot_mean[i]).toLocaleString(undefined, { maximumFractionDigits: 2 })}`).join(', ');
    set('multiscale-weekly-line', `<strong style="color:${MULTISCALE_STYLES.weekly.color}">Weekly</strong> (weekly closes, ${w.k} closest of ${w.library} past windows): `
      + `mean <strong>${f(w.ret_mean_pct)}</strong> / median <strong>${f(w.ret_median_pct)}</strong>, 90% band ${f(w.ret_p5_pct)} to ${f(w.ret_p95_pct)}, ${Math.round(w.analogs_up_pct)}% of analogs up`
      + `<span style="color:#94A3B8"> &nbsp;|&nbsp; predicted weekly closes (mean): ${knots}</span>`);
  } else {
    set('multiscale-weekly-line', w ? `<strong>Weekly</strong>: not available (${w.note || 'too little history'})` : '');
  }

  const strides = [2, 3, 4, 5, 6].map(k => [k, ms[`s${k}`]]).filter(([, r]) => r);
  const sOk = strides.filter(([, r]) => r.available);
  show('legend-ms-strides', sOk.length > 0);
  set('multiscale-strides-line', sOk.length
    ? `<strong style="color:${MULTISCALE_STYLES.strides.color}">2- to 6-bar</strong> (every k-th daily close, 20 analogs each, at least 21 bars apart): `
      + sOk.map(([k, r]) => `${k}-bar <strong>${f(r.ret_mean_pct)}</strong> <span style="color:#94A3B8">(median ${f(r.ret_median_pct)}, 90% ${f(r.ret_p5_pct)} to ${f(r.ret_p95_pct)})</span>`).join(' &nbsp;·&nbsp; ')
    : (strides.length ? `<strong>2- to 6-bar</strong>: not available (${strides[0][1].note || 'too little history'})` : ''));

  const ag = ms.agreement;
  const names = { daily: 'daily', weekly: 'weekly', s2: '2-bar', s3: '3-bar', s4: '4-bar', s5: '5-bar', s6: '6-bar' };
  let agTxt = '';
  if (ag && ag.n_voices) {
    const votes = (ag.voices || []).map((v, i) => `${names[v] || v} ${ag.votes[i] > 0 ? '▲' : (ag.votes[i] < 0 ? '▼' : '–')}`).join(', ');
    agTxt = `Agreement: <strong>${ag.n_up} up, ${ag.n_down} down</strong> of ${ag.n_voices} KNNs${ag.all_agree ? ' (all agree)' : ''} <span style="color:#94A3B8">(${votes})</span>`;
  }
  const gateOn = !(HubState.settings && HubState.settings.timescale_agreement_gate === false);
  const minAgree = Number((((signal.tuned_gates || {}).params || {}).min_agree) || 7);   // trade_signal.m: the tuned count, else all 7
  const fanTxt = (signal.range_source === 'timescales'
    ? ` &nbsp;|&nbsp; <strong>The fan is the average of ${(signal.fan_knns || []).length} KNNs' lines; take-profit = its P95 (P5 for a short), stop = its P5 (P95), minimum risk:reward 1:1.0</strong>`
    : ` &nbsp;|&nbsp; the fan does not use them this run${signal.range_note ? ` (${signal.range_note})` : ''}`)
    + (gateOn ? ` &nbsp;|&nbsp; <strong>agreement gate on</strong>: the daily vote becomes a trade only when ${minAgree >= 7 ? 'all 7' : `${minAgree} of 7`} point its way (up for a LONG, down for a SHORT)`
      : ' &nbsp;|&nbsp; agreement gate off: the daily vote decides alone');
  set('multiscale-agreement-line', agTxt + fanTxt);

  const ev = [];
  [['weekly', 'weekly'], ...[2, 3, 4, 5, 6].map(k => [`s${k}`, `${k}-bar`])].forEach(([key, label]) => {
    const e = ms[key] && ms[key].evidence;
    const m = e && e.mean;
    if (m && m.available) {
      const band = (typeof e.band90_held_pct === 'number') ? `, 90% band held ${e.band90_held_pct}%` : '';
      ev.push(`${label} ${m.accuracy_pct}% vs ${m.always_long_pct}%${band}`);
    }
  });
  set('multiscale-evidence-line', (ev.length ? `Walk-forward, ${assetLabel(signal)} (right on direction vs always long): ${ev.join(' &nbsp;·&nbsp; ')} &nbsp;|&nbsp; ` : '')
    + '<em>scored live on the forward ledger</em>');
  if (bar) bar.style.display = (wOk || sOk.length) ? 'flex' : 'none';
}

function assetLabel(signal) {
  return signal && signal.asset_id ? signal.asset_id : 'asset';
}

function renderForecastSignal(signal) {
  if (!signal) return;
  const assetId = signal.asset_id || HubState.selectedAsset;
  const panelTitle = document.getElementById('fc-panel-title');
  const regimeBadge = document.getElementById('fc-regime-badge');
  const asciiDisplay = document.getElementById('ascii-card-display');
  const cardGlow = document.getElementById('trade-card-glow');
  const dirBadge = document.getElementById('card-dir-badge');

  if (panelTitle) panelTitle.textContent = `${assetId} Analog Trajectory Projection`;
  if (regimeBadge) {
    regimeBadge.textContent = `${signal.regime_name || 'Regime ' + signal.regime} (Regime ${signal.regime})`;
    regimeBadge.className = `badge ${signal.regime === 1 ? 'badge-neutral' : (signal.regime === 2 ? 'badge-long' : 'badge-short')}`;
  }

  // 1. Update Prediction Timeline & Horizon Metadata
  const sigDate = signal.date || new Date().toISOString().substring(0, 10);
  const exitDate = (signal.dates && signal.dates.length > 0) ? signal.dates[signal.dates.length - 1] : '+21 Days';
  const entryPr = signal.entry_price ? fmtPriceLevel(signal.entry_price) : '$--';

  const cardTsPill = document.getElementById('card-timestamp-pill');
  if (cardTsPill) cardTsPill.textContent = `📅 Prediction: ${sigDate}`;

  const fcTsPill = document.getElementById('fc-timestamp-pill');
  const fcTimesfmPill = document.getElementById('fc-timesfm-pill');
  const legendTimesfm = document.getElementById('legend-timesfm');

  if (signal.timesfm_validation && fcTimesfmPill) {
    const tfmDesc = document.getElementById('timesfm-status-desc');
    const val = signal.timesfm_validation;
    if (tfmDesc) {
      const sign = val.blended_return_pct >= 0 ? '+' : '';
      const agreeText = val.agreement.includes('AGREE') ? 'Strong Consensus Confirmation' : (val.agreement.includes('SHORT') ? 'Contrarian Short flag (information only, not a veto)' : 'Model Divergence');
      tfmDesc.innerHTML = `OmniKNN 70% + TimesFM 30% Blended Return: <strong>${sign}${val.blended_return_pct}%</strong> | Stance: <strong>${val.agreement}</strong> (${agreeText}) | Conviction Multiplier: <strong>${val.confidence_multiplier}x</strong>`;
    }
    const sign = val.blended_return_pct >= 0 ? '+' : '';
    const agreeIcon = val.agreement.includes('AGREE') ? '🟢' : '⚠️';
    fcTimesfmPill.textContent = `🤖 TimesFM 70/30: ${sign}${val.blended_return_pct}% ${agreeIcon} (${val.agreement})`;
    fcTimesfmPill.style.display = 'inline-flex';
  } else if (fcTimesfmPill) {
    fcTimesfmPill.style.display = 'none';
  }

  // Pretrained global network: a third voice next to the KNN and TimesFM. Information only; judged on the forward ledger.
  const nnBar = document.getElementById('nn-info-bar');
  const nnDesc = document.getElementById('nn-status-desc');
  if (nnBar && nnDesc) {
    const nn = signal.nn_forecast;
    if (nn && typeof nn.p_up === 'number') {
      const stale = nn.stale ? ' | <strong>stale: retrain</strong>' : '';
      nnDesc.innerHTML = `P(up over 21 bars) <strong>${(nn.p_up * 100).toFixed(1)}%</strong> (${nn.direction}; ${nn.n_models} models, trained on data to ${nn.trained_through || '?'})${stale} | <em>information only: no demonstrated timing skill, scored on the forward ledger</em>`;
      nnBar.style.display = 'flex';
    } else {
      nnBar.style.display = 'none';
    }
  }

  renderMoeCard(signal);
  renderMultiscaleBar(signal);

  if (legendTimesfm) {
    legendTimesfm.style.display = (signal.timesfm_forecast && signal.timesfm_forecast.trajectory) ? 'inline-flex' : 'none';
  }
  if (fcTsPill) fcTsPill.textContent = `📅 Prediction: ${sigDate} (21D Horizon)`;

  const metaDate = document.getElementById('meta-sig-date');
  if (metaDate) metaDate.textContent = sigDate;

  const metaHorizon = document.getElementById('meta-sig-horizon');
  if (metaHorizon) metaHorizon.textContent = '21 Days';

  const metaExit = document.getElementById('meta-sig-exit');
  if (metaExit) metaExit.textContent = exitDate;

  const metaEntry = document.getElementById('meta-sig-entry');
  if (metaEntry) metaEntry.textContent = entryPr;

  const acc = signal.historical_accuracy || {};
  const metaAcc = document.getElementById('meta-sig-accuracy');
  const fcAccPill = document.getElementById('fc-accuracy-pill');
  if (acc && acc.available && acc.directional_accuracy_pct > 0) {
    if (metaAcc) {
      metaAcc.textContent = `${acc.directional_accuracy_pct.toFixed(1)}%`;
      const level = acc.edge_status && acc.edge_status.level;
      // Green only when the walk-forward check also supports an edge; a bare backtest number is not enough.
      metaAcc.className = `exec-val ${level === 'supported' ? 'text-emerald' : (level === 'no_edge' ? 'text-rose' : 'text-amber')}`;
      metaAcc.title = `Backtest on ${acc.active_trades} trades over the last 20% of history (PF: ${acc.profit_factor}); `
        + 'thresholds were tuned on earlier data, but the sample is small and one lucky stretch can dominate. '
        + 'See Held-out Accuracy for the honest figure.';
    }
    if (fcAccPill) {
      const wfTxt = (acc.walk_forward_accuracy_pct != null)
        ? ` · Held-out ${Number(acc.walk_forward_accuracy_pct).toFixed(1)}% (${acc.walk_forward_independent_trades ?? '?'} trades)`
        : '';
      fcAccPill.textContent = `🎯 Backtest ${acc.directional_accuracy_pct.toFixed(1)}% (${acc.active_trades} trades)${wfTxt}`;
      fcAccPill.title = "Backtest = last 20% of history. Held-out = MATLAB's own calls on the validation + test years of the asset's picked year permutation; the honest figure. Compare with a direction-blind caller before trusting either.";
    }
  } else {
    if (metaAcc) {
      metaAcc.textContent = 'Calibrating...';
      metaAcc.className = 'exec-val text-slate';
    }
    if (fcAccPill) {
      fcAccPill.textContent = '🎯 Backtest Accuracy: not available yet';
    }
  }
  renderTrustStrip(acc, signal.regime_context);
  applyModuleExecMeta(signal, fcAccPill);

  const metaStatus = document.getElementById('meta-sig-status');
  if (metaStatus) {
    if (signal.position_blocked) {
      if (signal.position_block_code === 'already_open' || signal.already_open) {
        const holdDir = (signal.direction === 'LONG' || signal.direction === 'SHORT') ? ` ${signal.direction}` : '';
        metaStatus.textContent = `Position Already Open (HOLD${holdDir})`;
        metaStatus.className = 'exec-val text-amber';
      } else if (signal.position_block_code === 'cluster_cap') {
        metaStatus.textContent = 'Blocked (Cluster Full)';
        metaStatus.className = 'exec-val text-slate';
      } else {
        metaStatus.textContent = signal.status_badge || 'Blocked (Limit)';
        metaStatus.className = 'exec-val text-slate';
      }
    } else if (signal.direction === 'ABSTAIN') {
      if (signal.risk_gate || signal.status_badge === 'ABSTAIN (Risk Gate)') {
        metaStatus.textContent = 'Abstain (Risk Gate)';
        metaStatus.className = 'exec-val text-amber';
      } else {
        metaStatus.textContent = 'Abstaining (Safe)';
        metaStatus.className = 'exec-val text-slate';
      }
    } else if (signal.direction === 'LONG') {
      metaStatus.textContent = 'Active LONG ▲';
      metaStatus.className = 'exec-val text-emerald';
    } else if (signal.direction === 'SHORT') {
      metaStatus.textContent = 'Active SHORT ▼';
      metaStatus.className = 'exec-val text-rose';
    } else {
      metaStatus.textContent = 'Abstaining (Safe)';
      metaStatus.className = 'exec-val text-slate';
    }
  }

  // Clear overlays if asset switched
  if (HubState._lastRenderedAsset && HubState._lastRenderedAsset !== assetId) {
    HubState.activeOverlays.clear();
    clearAllAnalogOverlaysFromChart();
  }
  HubState._lastRenderedAsset = assetId;

  // 2. Render Fan Chart if in forecast mode
  if (HubState.activeHorizon === 'forecast') {
    renderForecastChart(signal, HubState.activeOverlays);
  }
  updateActiveOverlaysLegend(signal);

  // 3. Render ASCII Card
  if (asciiDisplay) {
    asciiDisplay.textContent = signal.card_text || 'No trade card available.';
  }

  // 4. Update Direction Badge & Glow
  const dir = signal.direction || 'ABSTAIN';
  const isBlocked = !!signal.position_blocked;
  const isRiskGate = dir === 'ABSTAIN' && (signal.risk_gate || signal.status_badge === 'ABSTAIN (Risk Gate)');

  if (dirBadge) {
    if (isBlocked) {
      const holdBadge = (dir === 'LONG' || dir === 'SHORT') ? `[HOLD ${dir}]` : '[HOLD]';
      const bText = (signal.position_block_code === 'already_open' || signal.already_open) ? holdBadge : (signal.position_block_code === 'cluster_cap' ? '[BLOCKED (Cluster)]' : '[BLOCKED]');
      dirBadge.textContent = bText;
      dirBadge.className = `card-direction-badge ${(signal.position_block_code === 'already_open' || signal.already_open) ? 'badge-hold' : 'badge-blocked'}`;
      dirBadge.title = signal.governance_note || '';
    } else if (isRiskGate) {
      dirBadge.textContent = '[ABSTAIN (Risk Gate)]';
      dirBadge.className = 'card-direction-badge badge-abstain badge-risk-gate';
      dirBadge.title = signal.risk_gate || '';
    } else {
      dirBadge.textContent = `[${dir}]`;
      dirBadge.className = `card-direction-badge ${dir === 'LONG' ? 'badge-long' : (dir === 'SHORT' ? 'badge-short' : 'badge-abstain')}`;
      dirBadge.title = '';
    }
  }
  if (cardGlow) {
    if (isBlocked) {
      cardGlow.className = `card-glow-border ${(signal.position_block_code === 'already_open' || signal.already_open) ? 'glow-hold' : 'glow-blocked'}`;
    } else if (isRiskGate) {
      cardGlow.className = 'card-glow-border';
    } else {
      cardGlow.className = `card-glow-border ${dir === 'LONG' ? 'glow-long' : (dir === 'SHORT' ? 'glow-short' : '')}`;
    }
  }

  // 5. Position size: margin as % of capital (Settings), and what the stop-loss / take-profit do to the capital
  // a strategy signal from a server that predates the order fields gets them derived (evoOrderNumbers, 03_data_loaders.js)
  const ps = signal.position_size ? (signal.trade_module === 'evo' ? evoOrderNumbers(signal) : signal.position_size) : null;
  const pctTxt = (v) => `${v > 0 ? '+' : ''}${Number(v || 0).toFixed(1)}%`;
  // Evolved strategy (order_pct set, 2026-11-16): the order exactly as placed: size, leverage to set, margin to add
  const evoOrder = !!(ps && ps.order_pct !== undefined && ps.order_pct !== null);
  const addMargin = evoOrder ? Number(ps.add_margin_pct || 0) : 0;
  const elKPosLbl = document.getElementById('k-pos-lbl');
  if (elKPosLbl) elKPosLbl.textContent = evoOrder ? 'Order size' : 'Margin';
  const elKPosUsd = document.getElementById('k-pos-usd');
  if (elKPosUsd) elKPosUsd.textContent = ps ? `${evoOrder ? ps.order_pct : ps.margin_pct}%` : 'No trade';
  // dollars on the capital next to every % (Settings capital, $1,000: 17.73% = $177.30; user 2026-11-17)
  const usd = (v) => capUsd(v, ps && ps.capital);
  const elKPosPct = document.getElementById('k-pos-pct');
  if (elKPosPct) elKPosPct.textContent = ps
    ? (evoOrder
      ? `of capital = ${usd(ps.order_pct)} of ${usd(100)} (${dir}) | margin ${ps.total_margin_pct}% (${usd(ps.total_margin_pct)}) in total${addMargin > 0.005 ? `: a new order takes ${ps.order_margin_pct}% (${usd(ps.order_margin_pct)}), add ${ps.add_margin_pct}% (${usd(ps.add_margin_pct)})` : ' (the order itself)'}`
      : ps.whole_share_margin
      ? `of capital = ${usd(ps.margin_pct)}, the asset's whole share | notional ${ps.notional_pct}% (${usd(ps.notional_pct)})`
      : `of capital = ${usd(ps.margin_pct)} of ${usd(100)} | notional ${ps.notional_pct}% (${usd(ps.notional_pct)})${ps.short_probe_scale ? ' (short probe)' : ''}${ps.trend_label ? ` | base ${ps.base_margin_pct}% x${ps.trend_mult} ${ps.trend_mult >= 1 ? 'with' : 'against'} the 200-day trend` : ''}`)
    : 'Capital stays in cash';
  const elKRiskUsd = document.getElementById('k-risk-usd');
  if (elKRiskUsd) elKRiskUsd.textContent = ps ? `${pctTxt(ps.loss_at_stop_pct)} (${usd(ps.loss_at_stop_pct)})` : '--';
  // The strategy has no take-profit; below its share it has no stop either, and the most it can lose is the isolated margin
  const evoStop = evoOrder && Number(signal.stop_loss) > 0;
  const elKRiskLbl = document.getElementById('k-risk-lbl');
  if (elKRiskLbl) elKRiskLbl.textContent = (evoOrder && !evoStop) ? 'Most at Risk' : 'At the Stop-Loss';
  const elKRiskPct = document.getElementById('k-risk-pct');
  if (elKRiskPct) elKRiskPct.textContent = !ps ? 'of capital'
    : (evoOrder
      ? (evoStop ? 'of capital (no take-profit: it ends flat or flip)' : 'of capital: the margin (no stop at this size, no take-profit)')
      : `of capital (take-profit ${pctTxt(ps.gain_at_tp_pct)} = ${usd(ps.gain_at_tp_pct)})`);
  const elKLev = document.getElementById('k-leverage');
  if (elKLev) elKLev.textContent = ps
    ? (evoOrder ? `${ps.exchange_leverage}x`
      : ps.whole_share_margin ? `set ${ps.exchange_leverage}x (effective ${Number(ps.leverage).toFixed(2)}x)` : `${ps.leverage}x`)
    : '--';
  const elKLevSub = document.getElementById('k-lev-sub');
  if (elKLevSub) elKLevSub.textContent = evoOrder
    ? `set it, isolated margin${addMargin > 0.005 ? `; then add ${ps.add_margin_pct}% (${usd(ps.add_margin_pct)}) margin` : '; nothing to add'}`
    : (signal.trade_module === 'evo' ? 'no position: the strategy is flat' : 'reduced when the stop lies beyond liquidation');

  renderAllocationWidget();

  // 6. Update Top Analogs Table
  const analogsTbody = document.getElementById('analogs-table-body');
  if (analogsTbody && signal.primary_analogs) {
    analogsTbody.innerHTML = '';
    signal.primary_analogs.forEach(ana => {
      const isOverlaid = HubState.activeOverlays.has(ana.rank);
      const colorObj = getAnalogOverlayColor(ana.rank);
      const tr = document.createElement('tr');
      tr.className = `analog-row ${isOverlaid ? 'row-overlaid' : ''}`;
      tr.style.setProperty('--row-accent', colorObj.border);
      tr.setAttribute('data-rank', String(ana.rank));

      const retCls = ana.terminal_return_pct >= 0 ? 'text-emerald' : 'text-rose';
      const retSign = ana.terminal_return_pct >= 0 ? '+' : '';
      const simVal = (ana.similarity > 1 ? ana.similarity : ana.similarity * 100).toFixed(1);

      tr.innerHTML = `
        <td class="td-overlay-action">
          <button type="button" class="btn-analog-overlay ${isOverlaid ? 'active' : ''}" data-rank="${ana.rank}" style="${isOverlaid ? `--overlay-accent: ${colorObj.border};` : ''}" title="${isOverlaid ? 'Remove trajectory overlay from chart' : 'Overlay 21-day historical trajectory onto chart'}">
            <span class="overlay-icon">${isOverlaid ? '✓' : '+'}</span>
            <span class="overlay-txt">${isOverlaid ? 'Overlaid' : 'Overlay'}</span>
          </button>
        </td>
        <td><strong>#${ana.rank}</strong></td>
        <td><strong>${ana.date}</strong></td>
        <td><span class="text-indigo font-mono">${simVal}%</span></td>
        <td class="${retCls} font-mono">${retSign}${ana.terminal_return_pct.toFixed(2)}%</td>
        <td><span class="badge ${ana.terminal_return_pct >= 0 ? 'badge-long' : 'badge-short'}">${ana.terminal_return_pct >= 0 ? 'UP ↗' : 'DOWN ↘'}</span></td>
      `;

      // Clicking button or row toggles overlay
      const btn = tr.querySelector('.btn-analog-overlay');
      if (btn) {
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          handleToggleAnalogOverlay(ana.rank, signal);
        });
      }

      tr.addEventListener('click', (e) => {
        handleToggleAnalogOverlay(ana.rank, signal);
      });

      analogsTbody.appendChild(tr);
    });
  }
}

function handleToggleAnalogOverlay(rank, signal) {
  if (!signal) {
    signal = HubState.signalsCache[HubState.selectedAsset];
  }
  if (!signal || !signal.primary_analogs) return;

  const ana = signal.primary_analogs.find(a => a.rank === rank);
  if (!ana) return;

  const entryPrice = signal.entry_price || 0;
  const isCurrentlyOverlaid = HubState.activeOverlays.has(rank);

  if (isCurrentlyOverlaid) {
    HubState.activeOverlays.delete(rank);
    toggleAnalogOverlayOnChart(ana, entryPrice, false);
  } else {
    // If not in forecast view, switch to forecast horizon so user can see it!
    if (HubState.activeHorizon !== 'forecast') {
      const forecastBtn = document.querySelector('.tf-btn[data-tf="forecast"]');
      if (forecastBtn) forecastBtn.click();
    }
    HubState.activeOverlays.add(rank);
    toggleAnalogOverlayOnChart(ana, entryPrice, true);
  }

  updateAnalogTableOverlayStates();
  updateActiveOverlaysLegend(signal);
}

function updateAnalogTableOverlayStates() {
  const rows = document.querySelectorAll('#analogs-table-body tr.analog-row');
  rows.forEach(tr => {
    const rank = parseInt(tr.getAttribute('data-rank'));
    const isOverlaid = HubState.activeOverlays.has(rank);
    const btn = tr.querySelector('.btn-analog-overlay');
    const icon = tr.querySelector('.overlay-icon');
    const txt = tr.querySelector('.overlay-txt');
    const colorObj = getAnalogOverlayColor(rank);

    if (isOverlaid) {
      tr.classList.add('row-overlaid');
      if (btn) {
        btn.classList.add('active');
        btn.style.setProperty('--overlay-accent', colorObj.border);
        btn.title = 'Remove trajectory overlay from chart';
        if (icon) icon.textContent = '✓';
        if (txt) txt.textContent = 'Overlaid';
      }
    } else {
      tr.classList.remove('row-overlaid');
      if (btn) {
        btn.classList.remove('active');
        btn.style.removeProperty('--overlay-accent');
        btn.title = 'Overlay 21-day historical trajectory onto chart';
        if (icon) icon.textContent = '+';
        if (txt) txt.textContent = 'Overlay';
      }
    }
  });
}

/**
 * Honest track record + market context strip on the trade card.
 * `acc` is the signal's historical_accuracy (edge_status, walk-forward numbers), `ctx` its regime_context.
 * Everything shown is walk-forward and always next to the number it has to beat.
 */
// One execution cell: its label (the KNN's label is kept in data-knn-label and put back when `label` is null), value, class, hover.
function setExecCell(id, label, text, cls, title) {
  const el = document.getElementById(id);
  if (!el) return;
  const lbl = el.previousElementSibling;
  if (lbl) {
    if (lbl.dataset.knnLabel === undefined) lbl.dataset.knnLabel = lbl.textContent;
    lbl.textContent = label != null ? label : lbl.dataset.knnLabel;
  }
  if (text != null) el.textContent = text;
  if (cls != null) el.className = cls;
  if (title != null) el.title = title;
}

// The execution strips follow the module that trades the asset. The KNN fills them above; an asset on the evolved strategy shows
// the strategy's own numbers instead: no 21-day horizon or target exit (it re-reads every close and ends flat or flip), and its
// record on the held-out years against holding the asset in place of the KNN's accuracy. The strips serve every asset, so the
// KNN's labels are put back for KNN assets.
function applyModuleExecMeta(signal, fcAccPill) {
  const ids = ['meta-sig-horizon', 'meta-sig-exit', 'meta-sig-accuracy', 'meta-edge-status', 'meta-wf-accuracy', 'meta-context-record'];
  if (!signal || signal.trade_module !== 'evo') {
    ids.forEach((id) => setExecCell(id, null));
    return;
  }
  const e = signal.evo_strategy || {};
  const st = e.stats || {};
  const v = st.validation || {};
  const t = st.test || {};
  const yr = (x) => (x == null ? '--' : `${Number(x) >= 0 ? '+' : ''}${Number(x).toFixed(1)}%`);
  const beats = (x) => x.growth != null && x.hold != null && x.growth > x.hold;
  const rule = 'Yearly growth with trading costs and funding. The strategy was fitted on the train years and picked on the validation years; the test years were never used.';
  setExecCell('meta-sig-horizon', 'Holding Period', 'Until flat or flip', 'exec-val',
    'No fixed horizon: the strategy re-reads every closed bar.');
  setExecCell('meta-sig-exit', 'Exit', 'Flat or flip', 'exec-val text-indigo',
    'No take-profit and no target date: the journal closes the whole position at the close where the strategy goes flat or changes side.');
  if (t.growth == null) {
    setExecCell('meta-sig-accuracy', 'Test Years', '--', 'exec-val text-slate', 'No strategy record in the reading.');
    setExecCell('meta-edge-status', 'Strategy vs Hold', '--', 'exec-val exec-wrap text-slate', '');
    setExecCell('meta-wf-accuracy', 'Validation Years', '--', 'exec-val exec-wrap text-slate', '');
    setExecCell('meta-context-record', 'Largest Fall (test)', '--', 'exec-val exec-wrap text-slate', '');
    if (fcAccPill) fcAccPill.textContent = '🧬 Evolved strategy: no record in the reading';
    return;
  }
  const both = beats(t) && beats(v);
  setExecCell('meta-sig-accuracy', 'Test Years', `${yr(t.growth)}/yr`, `exec-val ${beats(t) ? 'text-emerald' : (t.growth > 0 ? 'text-amber' : 'text-rose')}`,
    `${rule} Holding the asset: ${yr(t.hold)} a year.`);
  setExecCell('meta-edge-status', 'Strategy vs Hold',
    both ? 'Beats hold on validation and test' : (beats(t) ? 'Beats hold on test only' : (beats(v) ? 'Beats hold on validation only' : 'Below hold')),
    `exec-val exec-wrap ${both ? 'text-emerald' : (beats(t) || beats(v) ? 'text-amber' : 'text-rose')}`, rule);
  setExecCell('meta-wf-accuracy', 'Validation Years', `${yr(v.growth)}/yr (hold ${yr(v.hold)})`,
    `exec-val exec-wrap ${beats(v) ? 'text-emerald' : 'text-amber'}`, rule);
  setExecCell('meta-context-record', 'Largest Fall (test)', `${Number(t.drawdown || 0).toFixed(0)}% (hold ${Number(t.hold_drawdown || 0).toFixed(0)}%)`,
    'exec-val exec-wrap text-slate', 'Deepest fall from a peak on the test years, the strategy against holding the asset.');
  if (fcAccPill) {
    fcAccPill.textContent = `🧬 Strategy: test ${yr(t.growth)}/yr (hold ${yr(t.hold)}) · validation ${yr(v.growth)}/yr (hold ${yr(v.hold)})`;
    fcAccPill.title = rule;
  }
}

function renderTrustStrip(acc, ctx) {
  const set = (id, text, cls, title) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text;
    el.className = `exec-val exec-wrap ${cls}`;
    el.title = title || '';
  };
  const levelCls = { no_edge: 'text-rose', unproven: 'text-amber', supported: 'text-emerald' };

  const edge = acc && acc.edge_status;
  if (edge) {
    set('meta-edge-status', edge.label, levelCls[edge.level] || 'text-slate', edge.reason);
  } else {
    set('meta-edge-status', '--', 'text-slate', 'Run a Scenario 2 full reset to build the walk-forward validation.');
  }

  if (acc && acc.walk_forward_accuracy_pct != null) {
    const ci = acc.walk_forward_ci95 || {};
    const blind = acc.walk_forward_baseline_pct;
    set('meta-wf-accuracy',
      `${Number(acc.walk_forward_accuracy_pct).toFixed(1)}% on ${acc.walk_forward_independent_trades} trades (blind guess: ${blind != null ? blind + '%' : '--'})`,
      edge ? (levelCls[edge.level] || 'text-slate') : 'text-slate',
      `95% CI ${ci.low}-${ci.high}%. Always long would have scored ${acc.always_long_pct ?? '--'}% over the same period.`);
  } else {
    set('meta-wf-accuracy', '--', 'text-slate', 'No walk-forward result yet.');
  }

  if (!ctx) {
    set('meta-context', 'Not built yet', 'text-slate', 'The market-context model is fitted after each Scenario 2 (full reset) run.');
    set('meta-context-record', '--', 'text-slate', '');
    return;
  }
  const pUp = (ctx.p_up_context * 100).toFixed(0);
  const fav = ctx.context === 'FAVORABLE';
  set('meta-context', `${fav ? 'Favorable' : 'Neutral'} · P(up) ${pUp}%`, fav ? 'text-emerald' : 'text-slate',
    `Model P(up in 21 days) from volatility, credit, curve, dollar and rotation as of ${ctx.panel_date}. `
    + `Favorable = top 30% of this asset's own history. ${ctx.note}`);

  // Live forward test (journal/forward_ledger.csv): what happened to readings logged since the model was fitted.
  const lt = ctx.live_track || {};
  let liveTxt = '';
  if (lt.resolved_rows > 0 && lt.favorable && lt.favorable.rows > 0 && lt.all_rows) {
    liveTxt = ` Live since ${lt.first_logged}: favorable rose ${lt.favorable.up_rate_pct}% (${lt.favorable.rows} rows, ~${lt.favorable.independent_trades} independent) vs ${lt.all_rows.up_rate_pct}% for all. ${lt.status || ''}`;
  } else if (lt.logged_rows > 0) {
    liveTxt = ` Live forward test running: ${lt.logged_rows} readings logged since ${lt.first_logged}, first outcomes expected ${lt.first_resolved_expected}.`;
  }

  const up = ctx.historical_up_rate_pct;
  const n = ctx.historical_independent_trades;
  const ci = ctx.historical_ci95 || {};
  const base = ctx.base_rate_pct;
  const scope = ctx.historical_scope ? ` [${ctx.historical_scope}]` : '';
  const tierLabel = { HIGH: 'Context + KNN long', CONTEXT_ONLY: 'Context favorable', NONE: 'No alignment' }[ctx.tier] || ctx.tier;
  if (up == null) {
    set('meta-context-record', tierLabel, 'text-slate', liveTxt.trim());
  } else {
    const better = base != null && up > base + 2;
    set('meta-context-record',
      `${tierLabel}: rose ${up}% (~${n} trades${scope}) vs ${base != null ? base + '%' : '--'} base rate`,
      ctx.tier === 'NONE' ? 'text-slate' : (better ? 'text-emerald' : 'text-amber'),
      `95% CI ${ci.low}-${ci.high}%. Long-side only; past hit rate, not a promise.${liveTxt}`);
  }
}

function updateActiveOverlaysLegend(signal) {
  const container = document.getElementById('active-overlays-legend');
  if (!container) return;

  if (!HubState.activeOverlays || HubState.activeOverlays.size === 0) {
    container.style.display = 'none';
    container.innerHTML = '';
    return;
  }

  container.style.display = 'inline-flex';
  container.innerHTML = '';

  const ranks = Array.from(HubState.activeOverlays).sort((a, b) => a - b);
  ranks.forEach(rank => {
    const ana = signal?.primary_analogs?.find(a => a.rank === rank);
    const colorObj = getAnalogOverlayColor(rank);
    const dateStr = ana?.date || `Analog #${rank}`;

    const chip = document.createElement('span');
    chip.className = 'overlay-legend-chip';
    chip.style.setProperty('--chip-color', colorObj.border);
    chip.innerHTML = `
      <span class="chip-dot" style="background: ${colorObj.border};"></span>
      <span class="chip-label">#${rank} (${dateStr})</span>
      <button type="button" class="chip-remove" title="Remove overlay" data-rank="${rank}">✕</button>
    `;

    chip.querySelector('.chip-remove').addEventListener('click', (e) => {
      e.stopPropagation();
      handleToggleAnalogOverlay(rank, signal);
    });

    container.appendChild(chip);
  });
}

// Shows an asset's saved forecast. Runs (and their Discord posts) only go through background jobs
// (Run All / Refresh Forecast), so opening an asset never starts one.
async function loadForecast(assetId) {
  if (HubState.signalsCache[assetId]) {
    renderForecastSignal(HubState.signalsCache[assetId]);
    loadCachedBacktest(assetId);
    return;
  }

  const asciiDisplay = document.getElementById('ascii-card-display');
  if (asciiDisplay) {
    asciiDisplay.textContent = `Loading the saved forecast for ${assetId}...`;
  }

  try {
    const url = `/api/pipeline/run/${assetId}?force_refresh=false&scenario=1&dispatch_discord=false`;
    const res = await fetch(url, { method: 'POST' });
    const data = await res.json();

    if (!data.success || !data.signal) {
      throw new Error(data.detail || 'Failed to load forecast.');
    }

    const signal = data.signal;
    HubState.signalsCache[assetId] = signal;
    updateHeaderStats();
    renderForecastSignal(signal);
    renderAssetsGrid();
    loadCachedBacktest(assetId);
  } catch (err) {
    console.error('Forecast failed:', err);
    if (asciiDisplay) asciiDisplay.textContent = `Error: ${err.message}`;
    showToast(`Forecast failed for ${assetId}: ${err.message}`, 'error');
  }
}

