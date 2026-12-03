// =========================================================================
// History modal of the Market Matrix cards (1D, 7D, 30D, 1Y, ALL)
// =========================================================================
let modalActiveAsset = 'BTC';

function initHistoryModalToolbar() {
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
