// =========================================================================
// Multi-Timeframe Horizon Handlers (1D, 7D, 30D, 1Y, ALL)
// =========================================================================
let modalActiveAsset = 'BTC';

function initHorizonToolbars() {
  const pills = document.querySelectorAll('#forecast-tf-pills .tf-btn');
  pills.forEach(btn => {
    btn.addEventListener('click', async () => {
      pills.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const tf = btn.getAttribute('data-tf');
      HubState.activeHorizon = tf;
      await switchForecastHorizon(tf);
    });
  });

  const modalPills = document.querySelectorAll('#modal-tf-pills .tf-btn');
  modalPills.forEach(btn => {
    btn.addEventListener('click', async () => {
      modalPills.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const tf = btn.getAttribute('data-tf');
      await loadModalHistory(modalActiveAsset, tf);
    });
  });
}

async function switchForecastHorizon(tf) {
  const statsBanner = document.getElementById('tf-stats-banner');
  const legend = document.querySelector('.chart-legend-custom');
  const assetId = HubState.selectedAsset;

  if (tf === 'forecast') {
    if (statsBanner) statsBanner.style.display = 'none';
    if (legend) legend.style.display = 'flex';
    const sig = HubState.signalsCache[assetId];
    if (sig) {
      renderForecastChart(sig);
    } else {
      loadForecast(assetId);
    }
    return;
  }

  // Display historical time series
  if (statsBanner) statsBanner.style.display = 'flex';
  if (legend) legend.style.display = 'none';

  try {
    const res = await fetch(`/api/assets/${assetId}/history?timeframe=${tf}`);
    const data = await res.json();
    if (data.success && data.history) {
      const h = data.history;
      renderHistoricalChart('forecastChart', h);

      const labels = { '1d': 'Last 24 Hours (15m)', '7d': 'Last 7 Days (1h)', '30d': 'Last 30 Days', '1y': 'Last 1 Year', 'all': 'All History' };
      document.getElementById('tf-stat-horizon').textContent = labels[tf] || tf.toUpperCase();
      const chg = h.change_pct || 0;
      const chgEl = document.getElementById('tf-stat-change');
      chgEl.textContent = `${chg >= 0 ? '+' : ''}${chg.toFixed(2)}%`;
      chgEl.className = chg >= 0 ? 'text-emerald' : 'text-rose';
      document.getElementById('tf-stat-high').textContent = `$${h.high.toLocaleString()}`;
      document.getElementById('tf-stat-low').textContent = `$${h.low.toLocaleString()}`;
      document.getElementById('tf-stat-volume').textContent = `$${Math.round(h.volume_total).toLocaleString()}`;
    }
  } catch (err) {
    showToast(`Failed to load ${tf} history for ${assetId}`, 'error');
  }
}

async function openHistoryModal(assetId) {
  modalActiveAsset = assetId;
  const modal = document.getElementById('modal-history-viewer');
  const title = document.getElementById('hist-modal-title');
  const sub = document.getElementById('hist-modal-sub');
  if (title) title.textContent = `${assetId} Historical Price Action`;
  if (sub) sub.textContent = `Multi-Timeframe OHLCV & Volume (${assetId})`;

  document.querySelectorAll('#modal-tf-pills .tf-btn').forEach(b => {
    b.classList.toggle('active', b.getAttribute('data-tf') === '30d');
  });

  if (modal) modal.classList.add('active');
  await loadModalHistory(assetId, '30d');
}

async function loadModalHistory(assetId, tf) {
  try {
    const res = await fetch(`/api/assets/${assetId}/history?timeframe=${tf}`);
    const data = await res.json();
    if (data.success && data.history) {
      const h = data.history;
      renderHistoricalChart('modalHistoryChart', h);

      document.getElementById('modal-stat-price').textContent = `$${h.current_price.toLocaleString()}`;
      const chg = h.change_pct || 0;
      const chgEl = document.getElementById('modal-stat-change');
      chgEl.textContent = `${chg >= 0 ? '+' : ''}${chg.toFixed(2)}%`;
      chgEl.className = chg >= 0 ? 'text-emerald' : 'text-rose';
      document.getElementById('modal-stat-high').textContent = `$${h.high.toLocaleString()}`;
      document.getElementById('modal-stat-low').textContent = `$${h.low.toLocaleString()}`;
      document.getElementById('modal-stat-volume').textContent = `$${Math.round(h.volume_total).toLocaleString()}`;
    }
  } catch (err) {
    showToast(`Failed to load history for ${assetId}`, 'error');
  }
}


function copyTradeCardToClipboard() {
  const cardText = document.getElementById('ascii-card-display').textContent;
  if (!cardText || cardText.startsWith('Select an asset')) {
    showToast('No trade card available to copy', 'error');
    return;
  }
  navigator.clipboard.writeText(cardText).then(() => {
    showToast('Trade Signal Card copied to clipboard!');
  }).catch(() => {
    showToast('Failed to copy to clipboard', 'error');
  });
}

