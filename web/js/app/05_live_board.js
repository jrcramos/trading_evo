// =========================================================================
// Real-Time Live Price Board Engine
// =========================================================================
let liveBoardInterval = null;
const previousPrices = {};
let quotesWs = null;
let quotesWsReconnectTimer = null;
let quotesWsActive = false;

async function initLivePriceBoard() {
  const wrapper = document.getElementById('ticker-marquee-wrapper');
  const track = document.getElementById('ticker-track');
  if (wrapper && track) {
    wrapper.addEventListener('mouseenter', () => { track.style.animationPlayState = 'paused'; });
    wrapper.addEventListener('mouseleave', () => { track.style.animationPlayState = 'running'; });
    wrapper.addEventListener('touchstart', () => { track.style.animationPlayState = 'paused'; }, { passive: true });
    wrapper.addEventListener('touchend', () => { track.style.animationPlayState = 'running'; }, { passive: true });
  }

  // Connect to persistent WebSocket stream
  initQuotesWebSocket();

  // Initial fetch so prices populate instantly while WebSocket connects
  await updateLivePriceBoard();
}

function updateWsStatusIndicator(isLive) {
  const syncLabel = document.getElementById('ticker-last-sync');
  if (!syncLabel) return;
  if (isLive) {
    const now = new Date();
    syncLabel.innerHTML = `<span class="ws-live-indicator">⚡ WS LIVE</span> ${now.toISOString().substring(11, 19)} UTC`;
    syncLabel.title = "Real-time streaming via WebSocket (/ws/live-quotes) — zero HTTP polling";
  } else {
    syncLabel.innerHTML = `Auto-Sync: 8s`;
    syncLabel.title = "Polling fallback active";
  }
}

function ensureHttpFallbackPolling() {
  if (quotesWsActive) return;
  if (!liveBoardInterval) {
    liveBoardInterval = setInterval(updateLivePriceBoard, 8000);
  }
}

function initQuotesWebSocket() {
  if (quotesWs) {
    try { quotesWs.close(); } catch (e) {}
    quotesWs = null;
  }

  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const host = window.location.host;
  const wsUrl = `${protocol}//${host}/ws/live-quotes`;

  try {
    quotesWs = new WebSocket(wsUrl);

    quotesWs.onopen = () => {
      quotesWsActive = true;
      console.log('⚡ Connected to Live Quotes WebSocket (/ws/live-quotes)');
      if (liveBoardInterval) {
        clearInterval(liveBoardInterval);
        liveBoardInterval = null;
      }
      updateWsStatusIndicator(true);
    };

    quotesWs.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'quotes' || data.type === 'quotes_snapshot') {
          applyLiveQuotesToDOM(data.board || [], data.timestamp);
        }
      } catch (err) {
        console.debug('Error parsing WebSocket quote message:', err);
      }
    };

    quotesWs.onerror = (err) => {
      console.warn('Quotes WebSocket error, falling back to HTTP:', err);
      quotesWsActive = false;
      updateWsStatusIndicator(false);
      ensureHttpFallbackPolling();
    };

    quotesWs.onclose = () => {
      quotesWsActive = false;
      updateWsStatusIndicator(false);
      ensureHttpFallbackPolling();
      if (!quotesWsReconnectTimer) {
        quotesWsReconnectTimer = setTimeout(() => {
          quotesWsReconnectTimer = null;
          initQuotesWebSocket();
        }, 3000);
      }
    };
  } catch (e) {
    console.warn('Could not initialize Quotes WebSocket:', e);
    ensureHttpFallbackPolling();
  }
}

function createTickerItemNode(item, flashClass = '') {
  const chg = item.change_24h_pct || 0;
  const chgClass = chg >= 0 ? 'text-emerald' : 'text-rose';
  const chgSign = chg >= 0 ? '+' : '';
  const formattedPrice = item.price > 1000 
    ? `$${item.price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
    : `$${item.price.toFixed(item.price < 1 ? 4 : 2)}`;

  const bidStr = item.bid ? `$${item.bid > 1000 ? Math.round(item.bid).toLocaleString() : item.bid.toFixed(2)}` : '';
  const askStr = item.ask ? `$${item.ask > 1000 ? Math.round(item.ask).toLocaleString() : item.ask.toFixed(2)}` : '';
  const spreadLabel = item.spread_pct ? `Spr: ${item.spread_pct.toFixed(2)}%` : '';
  const tooltip = `${item.name || item.id} | Price: ${formattedPrice}${bidStr ? ` | Bid: ${bidStr} / Ask: ${askStr}` : ''}${spreadLabel ? ` | ${spreadLabel}` : ''}`;

  const tickerDiv = document.createElement('div');
  tickerDiv.className = 'ticker-item';
  tickerDiv.title = tooltip;
  tickerDiv.dataset.asset = item.id;
  tickerDiv.innerHTML = `
    <span class="ticker-sym">${item.id}</span>
    <span class="ticker-price ${flashClass}">${formattedPrice}</span>
    <span class="ticker-chg ${chgClass}">${chgSign}${chg.toFixed(2)}%</span>
    <span class="ticker-range">H: $${Math.round(item.high_24h)} L: $${Math.round(item.low_24h)}</span>
    ${spreadLabel ? `<span class="ticker-spread-badge" title="Bid: ${bidStr} / Ask: ${askStr}">${spreadLabel}</span>` : ''}
  `;

  tickerDiv.addEventListener('click', () => {
    HubState.selectedAsset = item.id;
    const sel = document.getElementById('forecast-asset-select');
    if (sel) sel.value = item.id;
    switchTab('tab-forecast');
  });

  return tickerDiv;
}

function applyLiveQuotesToDOM(board, timestampStr) {
  const container = document.getElementById('ticker-items-container');
  const cloneContainer = document.getElementById('ticker-items-clone');
  const syncLabel = document.getElementById('ticker-last-sync');
  if (!container || !board || board.length === 0) return;

  if (syncLabel) {
    const timeDisplay = timestampStr ? timestampStr.substring(11, 19) + ' UTC' : new Date().toISOString().substring(11, 19) + ' UTC';
    if (quotesWsActive) {
      syncLabel.innerHTML = `<span class="ws-live-indicator">⚡ WS LIVE</span> ${timeDisplay}`;
      syncLabel.title = "Real-time streaming via WebSocket (/ws/live-quotes) — zero HTTP polling";
    } else {
      syncLabel.textContent = `Sync: ${timeDisplay}`;
    }
  }

  // Check if we need initial build or in-place DOM update
  const needsBuild = container.children.length !== board.length;

  if (needsBuild) {
    container.innerHTML = '';
    if (cloneContainer) cloneContainer.innerHTML = '';

    board.forEach(item => {
      previousPrices[item.id] = item.price;
      container.appendChild(createTickerItemNode(item, ''));
      if (cloneContainer) {
        cloneContainer.appendChild(createTickerItemNode(item, ''));
      }
    });
  } else {
    // In-place update to preserve seamless scrolling animation without DOM reset
    board.forEach((item, idx) => {
      const prevPrice = previousPrices[item.id];
      let flashClass = '';
      if (prevPrice !== undefined && item.price !== prevPrice) {
        flashClass = item.price > prevPrice ? 'flash-up' : 'flash-down';
      }
      previousPrices[item.id] = item.price;

      const chg = item.change_24h_pct || 0;
      const chgClass = chg >= 0 ? 'text-emerald' : 'text-rose';
      const chgSign = chg >= 0 ? '+' : '';
      const formattedPrice = item.price > 1000 
        ? `$${item.price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
        : `$${item.price.toFixed(item.price < 1 ? 4 : 2)}`;

      const bidStr = item.bid ? `$${item.bid > 1000 ? Math.round(item.bid).toLocaleString() : item.bid.toFixed(2)}` : '';
      const askStr = item.ask ? `$${item.ask > 1000 ? Math.round(item.ask).toLocaleString() : item.ask.toFixed(2)}` : '';
      const spreadLabel = item.spread_pct ? `Spr: ${item.spread_pct.toFixed(2)}%` : '';

      const targets = [container.children[idx]];
      if (cloneContainer && cloneContainer.children[idx]) {
        targets.push(cloneContainer.children[idx]);
      }

      targets.forEach(el => {
        if (!el) return;
        const priceEl = el.querySelector('.ticker-price');
        const chgEl = el.querySelector('.ticker-chg');
        const rangeEl = el.querySelector('.ticker-range');
        const spreadEl = el.querySelector('.ticker-spread-badge');
        if (priceEl) {
          priceEl.textContent = formattedPrice;
          if (flashClass) {
            priceEl.className = `ticker-price ${flashClass}`;
            setTimeout(() => { if (priceEl) priceEl.className = 'ticker-price'; }, 1200);
          }
        }
        if (chgEl) {
          chgEl.textContent = `${chgSign}${chg.toFixed(2)}%`;
          chgEl.className = `ticker-chg ${chgClass}`;
        }
        if (rangeEl) {
          rangeEl.textContent = `H: $${Math.round(item.high_24h)} L: $${Math.round(item.low_24h)}`;
        }
        if (spreadEl && spreadLabel) {
          spreadEl.textContent = spreadLabel;
          spreadEl.title = `Bid: ${bidStr} / Ask: ${askStr}`;
        }
      });
    });
  }

  // Flash and update corresponding Market Matrix Card Price
  board.forEach(item => {
    const prevPrice = previousPrices[item.id];
    let flashClass = '';
    if (prevPrice !== undefined && item.price !== prevPrice) {
      flashClass = item.price > prevPrice ? 'flash-up' : 'flash-down';
    }
    const chg = item.change_24h_pct || 0;
    const chgClass = chg >= 0 ? 'text-emerald' : 'text-rose';
    const chgSign = chg >= 0 ? '+' : '';
    const formattedPrice = item.price > 1000 
      ? `$${item.price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
      : `$${item.price.toFixed(item.price < 1 ? 4 : 2)}`;

    const cardPriceEl = document.querySelector(`#card-asset-${item.id} .asset-price`);
    const cardChgEl = document.querySelector(`#card-asset-${item.id} .asset-change`);
    if (cardPriceEl) {
      cardPriceEl.textContent = formattedPrice;
      if (flashClass) {
        cardPriceEl.classList.add(flashClass);
        setTimeout(() => cardPriceEl.classList.remove(flashClass), 1200);
      }
    }
    if (cardChgEl) {
      cardChgEl.textContent = `${chgSign}${chg.toFixed(2)}%`;
      cardChgEl.className = `asset-change ${chgClass}`;
    }
  });

  if (HubState.activeTab === 'tab-performance') {
    updatePerformanceLiveTicks(board);
  }
}

async function updateLivePriceBoard() {
  try {
    const res = await fetch('/api/live-prices');
    const data = await res.json();
    const board = data.board || [];
    applyLiveQuotesToDOM(board, new Date().toISOString());
  } catch (err) {
    console.error('Failed to update live price board:', err);
  }
}

