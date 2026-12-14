# TradingView Studio

The **TradingView Studio** tab is the app's TradingView-style chart: price with indicators,
drawing tools, replay and compare. This page lists what it can do and where the code lives. Everything here is in the
web front end: no Python change, no trading logic, journal or Discord involved.

## Chart

| Feature | Where |
|---|---|
| **Chart types**: Candles, Line (area), Heikin Ashi, Hollow candles, OHLC bars, Baseline, **Step**, **Columns**, **High-Low** | type switch above the chart |
| **Bar interval**: 1D, 1W, 1M (bars built from the daily file) | `1D / 1W / 1M` |
| **Price scale**: Price ($), Normalized (P / max), Log, %, Auto fit | scale switch |
| **Crosshair readout**: O / H / L / C / volume of the bar under the pointer; values of every indicator pane at that bar | the line above the chart, the label at the top-left of each pane |
| **Compare**: overlay other assets (% from the first bar) with rolling correlation | `Compare` |
| **Replay**, journal **Trades** markers, **PNG** snapshot | buttons above the chart |
| **Fullscreen**: the whole Studio fills the screen (the browser goes fullscreen too): the asset, horizon, scale and chart-type controls and the indicators bar on top, the chart taking the room left, the panes capped at 28% of the height; Esc or `✕ Exit fullscreen` leaves | `⛶ Fullscreen` in the chart header (or `⛶` above the chart) |
| **Chart height**: `⤢ Fit` sizes the chart so the whole Studio, controls to panes, fits the window height (nothing to scroll; it follows the window; the panes capped as in fullscreen); or drag the bar under the chart for any height (double-click it for the normal size). Saved in this browser | chart header, bar under the chart |
| **Full width**: the chart uses the whole tab | |
| **Layouts**: save the current indicators (with their settings), chart type, scale and bar interval under a name and load them on any asset; five ready-made layouts (Trend, Momentum, Volatility, Volume, Bill Williams) | `▦ Layouts` next to `𝑓𝑥 Indicators` |

**Scrolling back in time**: dragging or Shift-scrolling past the first loaded bar, or zooming out past it, loads the next
longer history (7D → … → 1 YEAR → 3 YEARS → ALL) and keeps the view where it was, as TradingView loads history while you
scroll. The horizon pill follows (it shows what is loaded); the horizon you clicked stays the saved default for the next
open. Not during replay.

**Past today**: as in TradingView, the whole-window view ends with a little empty space after the last bar (6% of the
bars in view), so the newest candle is not flush against the price axis, and dragging, Shift-scrolling or zooming can
go further into that empty space, until the last bar is 20% of the width from the left edge. The time axis is Chart.js's
category scale extended for this (`studioBars` in `charts.js`); `studioMaxViewEnd` gives the limit.

**Price axis**: on Auto the axis fits the highest and lowest bar in view (wicks and price-scale indicators)
plus 5% headroom; on Log the 5% is taken on the log scale. Dragging the chart up or down moves the prices (as in
TradingView), and dragging the price axis or turning the mouse wheel over it stretches or squeezes it; either turns
Auto off, with no limit, also on Log. Such a range is kept **relative to the auto-fit**: zooming or scrolling in time
refits the axis to the bars in view and keeps your shift / stretch on top, so zooming out still shows the whole graph.
To fix the axis instead, type **Min** and **Max** in the boxes next to `Auto` and press Enter (blank = keep that end):
that range stays put whatever you zoom. The boxes always show the current range. Either kind lasts through zooming,
scrolling, loading more history and adding indicators, until `Auto`, a double-click on the price axis or
`↺ Reset View` puts the axis back on auto. A mostly sideways drag (under 8 px up / down) leaves Auto on.

**`↺ Reset View`** (bottom right of the chart; or double-click the chart) goes back to a fresh open of the horizon you
picked: the history that scrolling back loaded is dropped (ALL → your 1 YEAR), the whole window is in view and the price
axis is on Auto. The button shows whenever the view differs from that (zoomed, panned, more history loaded, or a price
range set by hand). Switching asset also opens on the horizon you picked. In replay it only resets the zoom and the
price axis.

The horizon you pick (1 YEAR = 365 calendar days) only sets what is **shown**. With the window the server also sends
every daily bar before it (`history` in `/api/assets/{id}/studio`), and the Studio's own indicators (the library, the
pro overlays, the EMA / SMA / BB lines) are computed from the asset's **first bar**, then cut to the window. A 200-bar
average is therefore already settled on the first visible bar, and a value on 1 YEAR is the same as on ALL for that
date. On 1W / 1M the earlier bars are resampled the same way; only the window's first bar can differ slightly when it is
a part week / month. Nothing after the last visible bar is used, so replay stays honest. The model's `make_inputs.m`
features were already computed on the whole history by the server.

## Indicators

`𝑓𝑥 Indicators` opens the searchable picker (search box, categories on the left, ★ favourites). It holds the
model's own `make_inputs.m` features (the strategies' price signals), the earlier pro overlays (Ichimoku, Supertrend, Parabolic
SAR, Keltner, Donchian, pivots, VPVR) and the **indicator library**: 108 classic indicators in the six
`Library: …` categories.

* **Add** puts an indicator where it belongs: price-scale lines (moving averages, bands, projections, pro overlays) on
  the price chart, everything else (model features, volume, oscillators) in **its own pane** under the chart. The
  picker shows which (`⧈ chart` / `⧉ pane`). Panes stack and the card grows with them; each pane has its own scale in
  the indicator's real values, its name and current value (under the crosshair), its reference levels (RSI 30 / 50 /
  70 ...) and the shaded zone between them.
* The `⧉ Pane` / `⧈ Chart` button on a chip moves the indicator between its pane and the price chart (on the chart a
  pane indicator is scaled 0-100%). It is shown only where both make sense: model features and library indicators.
* A model feature the data does not carry (`make_inputs.m` no longer computes it: the three `*_Regime_Flag` flags and
  `log_return_strech`) is marked **no data** in the picker, and its pane says so instead of staying blank.
* `⚙` on an indicator's chip edits its settings (lengths, multipliers, source, MA type) and its colour. Changes redraw
  at once and are kept in the browser (`studio_ind_params`).
* The settings, the list of active indicators and the layouts are per browser, the same on every asset.

Library (¹ = opens in its own pane):

**Moving Averages** (25): SMA, EMA, WMA, Wilder's RMA / SMMA, DEMA, TEMA, Hull (HMA), Volume-Weighted (VWMA), Arnaud
Legoux (ALMA), Kaufman Adaptive (KAMA), Tillson T3, Zero-Lag EMA, Triangular (TRIMA), Least Squares (LSMA), McGinley
Dynamic, VIDYA, Fractal Adaptive (FRAMA), Ehlers Super Smoother, Laguerre Filter, Moving Median, Moving Geometric Mean,
Moving Harmonic Mean, Sine-Weighted MA, Moving Average Cross (fast / slow, any MA type), Moving Average Ribbon.

**Bands, Channels & Stops** (14): Bollinger Bands, MA Envelope, Acceleration Bands, Mean Absolute Deviation Bands,
STARC Bands, Linear Regression Bands, MA Channel (high / low), Interquartile Range Bands, Rolling VWAP (with deviation
bands), Chandelier Exit, ATR Trailing Stop, Williams Alligator, Williams Fractals, Zig Zag.

**Oscillators** (35) ¹: RSI, Stochastic, Stochastic RSI, MACD, CCI, Williams %R, Rate of Change, Momentum, TRIX, True
Strength Index, PPO, Chande Momentum, Detrended Price Oscillator, Awesome Oscillator, Accelerator Oscillator, Ultimate
Oscillator, Fisher Transform, Schaff Trend Cycle, Stochastic Momentum Index, Connors RSI, Laguerre RSI, Relative Vigor
Index, DeMarker, Kairi Relative Index, Mass Index, Coppock Curve, Know Sure Thing, Relative Momentum Index, Relative
Volatility Index, Ehlers Center of Gravity, QStick, Balance of Power, Elder-Ray Bull / Bear Power, Trend Intensity Index,
Absolute Price Oscillator.

**Trend & Direction** (10) ¹: ADX / DMI, Aroon, Aroon Oscillator, Vortex, Choppiness Index, Vertical Horizontal Filter,
Random Walk Index, Linear Regression Slope, Mayer Multiple, Drawdown from the all-time high.

**Volume** (14) ¹: OBV, Accumulation / Distribution, Chaikin Money Flow, Chaikin Oscillator, Money Flow Index, Elder
Force Index, Ease of Movement, Price Volume Trend, Negative / Positive Volume Index, Klinger Oscillator, Percentage
Volume Oscillator, Volume-Weighted MACD, Net Volume.

**Volatility & Statistics** (10) ¹: ATR, Normalized ATR (%), Historical Volatility (annualised), Bollinger %B,
Bollinger BandWidth, Ulcer Index, Chaikin Volatility, Standard Deviation, Z-Score, Rolling Kurtosis & Skew.

Conventions are TradingView's (Pine v5): EMA and Wilder's RMA start from the SMA of their first N values, standard
deviation is the population one, and a value that cannot be computed yet is left blank.

## Drawing tools

The toolbar on the left of the chart. Every drawing is saved **per asset** in the browser (`studio_drawings_<ASSET>`),
in real prices and **dates**, so it stays put across horizons, bar intervals, scales and reloads: a drawing made on 3
YEARS sits just off the left edge on 1 YEAR and comes into view when you scroll back; on 1W / 1M a daily date lands
inside its week / month. Click a drawing to select it: drag it or its
handles, change colour / width / line style / text / levels on the floating bar, lock, hide, clone or delete it;
Ctrl+Z / Ctrl+Y undo and redo; the object tree lists them all. Starring a tool (★ in its menu) adds it to the **★
Favourites** menu in the left toolbar (it used to be a bar floating over the bottom of the chart).

* **Lines**: Trend Line, Ray, Info Line, Extended Line, **Trend Angle**, Horizontal Line / Ray, Vertical Line, Cross
  Line; channels: Parallel Channel, Regression Trend, Flat Top / Bottom, **Disjoint Channel**.
* **Fibonacci & Gann**: retracement, trend-based extension, channel, time zone, speed resistance fan / arcs,
  trend-based time, circles, spiral, wedge, pitchfan; Andrews', Schiff, modified Schiff and inside pitchforks; Gann
  box, square, fixed square, fan.
* **Position & measure**: Long / Short Position (risk, reward, R:R), Anchored VWAP, Fixed Range Volume Profile, Bars
  Pattern, Date & Price Range, **Price Range**, **Date Range**, Measure.
* **Shapes & notes**: Rectangle, Circle, **Ellipse**, Triangle, **Rotated Rectangle**, Curve, Polyline Path, Text Note,
  Price Label, Trend Arrow, **Callout**, **Flag Mark**, **Arrow Mark Up / Down**.
* **Patterns & cycles**: XABCD harmonic (names Gartley / Bat / Butterfly / Crab / Cypher), ABCD, Head & Shoulders,
  Three Drives, Elliott impulse / correction / triangle, **Cyclic Lines**, **Time Cycles**, **Sine Line**.
* **Shift** while placing or dragging a point snaps the segment to 0° / 45° / 90°. Magnet mode snaps points to the
  bar's open / high / low / close.

Shortcuts (Studio tab open): Alt+T trend line, Alt+H horizontal line, Alt+J horizontal ray, Alt+V vertical line,
Alt+F Fib retracement, Alt+R rectangle, Alt+L / Alt+S long / short position, Alt+W anchored VWAP, Esc cancels, Delete
removes the selected drawing.

## Code

| File | What it holds |
|---|---|
| `web/js/charts.js` | `renderStudioMainChart` (chart types, scales, overlays, `StudioDatasetHooks`), `renderStudioOscChart` (the pane card, `StudioOscHooks`) |
| `web/js/drawings.js` | `DrawingEngine`: every drawing tool, selection, handles, Shift snap, magnet, undo, per-asset storage |
| `web/js/studio_indicators.js` | the indicator library: pure maths, no page code; also loads under Node for the tests |
| `web/js/app/12_studio.js` | Studio controller, indicator picker, active-indicator chips |
| `web/js/app/14_studio_scales_types.js` | chart types, 1D / 1W / 1M, log / % scales |
| `web/js/app/15_studio_vpvr_overlays.js` | VPVR, pro overlays, the ⚙ settings popover and saved parameters |
| `web/js/app/16_studio_replay_compare.js` | replay, compare, trade markers, PNG, fullscreen, chart height (Fit, drag bar) |
| `web/js/app/18_studio_indicator_library.js` | puts the library in the picker, draws overlays and the stacked panes; `StudioWarmHistory` (history before the window + the window) |
| `web/js/app/19_studio_layouts.js` | saved and ready-made chart layouts |

The model's `make_inputs.m` features come from `matlab_engine/data/<ASSET>_studio_indicators.json` (~100 MB each). The
server reads them through a binary copy in `data_cache/studio_indicators/` (`load_studio_indicator_matrix` in
`core/data_engine.py`), rebuilt when MATLAB rewrites the file; the hub's background card warmer rebuilds the copies once a
run's files settle, so the first open after the daily run is fast too. The endpoint returns its JSON through orjson.
Opening an asset on 1 YEAR went from 3-17 s to about 0.5-1.2 s on the server.

Tests: `tests/test_studio_indicator_library.py` runs the library under Node and checks about 30 indicators against
references written separately in pandas / numpy, plus values worked out by hand, and checks the warm-up join (daily,
1W, replay); `tests/test_web_scripts_parse.py`
checks every script parses.

## Sources and licences

* **Indicator list**: chosen from [everget/tradingview-pinescript-indicators](https://github.com/everget/tradingview-pinescript-indicators)
  (Pine Script). That repository is **GPL-3.0**, so none of its code was copied or translated: each indicator in
  `studio_indicators.js` was written from its published formula (the authors are named in each indicator's
  description). The repository served only as the list of which indicators to offer.
* **Features and drawing tools**: compared with [dylanpersonguy/OpenCharts](https://github.com/dylanpersonguy/OpenCharts)
  (MIT licence; it renders with TradingView's Lightweight Charts, Apache-2.0). Its feature list was used as a checklist
  (Shift angle snap, ellipse, price / date range, chart layouts); no code was copied. The Studio keeps rendering with
  Chart.js.
