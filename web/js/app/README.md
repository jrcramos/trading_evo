# web/js/app/ — the client app

Split from the single `web/js/app.js` (6,300 lines) on 2026-10-23, at its section headers, **without changing a line**: the 13 files
concatenated in order are byte-for-byte the old file. They are plain scripts (not ES modules) that share their top-level functions and
variables, because `index.html` calls many of them from `onclick` attributes. `index.html` loads them in this order, after `charts.js`,
`drawings.js` and `studio_indicators.js` (see `docs/STUDIO.md` for the Studio):

| File | What it holds |
|---|---|
| `01_core.js` | API-key fetch interceptor, `HubState`, themes, authentication, `bootstrapApp` (run on `DOMContentLoaded`), clock, tabs, scenario / target selector, event wiring |
| `02_api_explorer.js` | Interactive API explorer and code snippets |
| `03_data_loaders.js` | API calls and data loaders, background readings refresh, market matrix, per-asset strips |
| `04_forecast_card.js` | Forecast & trade card, fan legend, timescale KNNs, allocation widget |
| `05_live_board.js` | Real-time live price board |
| `06_horizons.js` | Multi-timeframe horizon handlers |
| `07_jobs.js` | Discord dispatch, background jobs and progress banner, run forecasts |
| `08_backtest.js` | Backtest runner and cached loader |
| `09_journal.js` | Trade journal |
| `10_performance.js` | Live P&L and performance studio |
| `11_settings.js` | Settings and webhooks, API keys, backups, add asset, toasts |
| `12_studio.js` | TradingView studio and analog explorer |
| `13_portfolio.js` | Risk-managed portfolio (Trade Brain) |
| `14_studio_scales_types.js` | Studio chart types, 1D / 1W / 1M bars, log / % scales, axis drag |
| `15_studio_vpvr_overlays.js` | Studio VPVR, pro overlays (Ichimoku, Supertrend, ...), the ⚙ indicator settings popover |
| `16_studio_replay_compare.js` | Studio replay, compare, trade markers, PNG snapshot, fullscreen |
| `17_hub_pro_tools.js` | Position calculator, price alerts, correlation heatmap |
| `18_studio_indicator_library.js` | Studio indicator library (maths in `js/studio_indicators.js`): picker entries, overlays, stacked panes |
| `19_studio_layouts.js` | Studio saved and ready-made chart layouts |

Rules that keep the split safe:

* Code that runs while a file loads (not inside a function) may only use what that file or an earlier one defines. Today that is the
  fetch interceptor, `window.HubState` / `THEMES` / `setTheme` / `initTheme`, the `DOMContentLoaded` registration (all in `01_core.js`)
  and `loadSavedActiveIndicators()` with `window.StudioState` (both in `12_studio.js`). Everything else runs from `bootstrapApp` or from
  events, after every file has loaded.
* A new file goes into `index.html` in the right place; bump the `?v=` of the files you change so browsers do not keep an old copy.
* `tests/test_web_scripts_parse.py` runs `node --check` on every file here (one syntax error stops the whole page).
