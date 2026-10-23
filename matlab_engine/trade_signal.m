% trade_signal.m
% Production Trade Signal Advisor
% Loads the latest forecast signal from data/last_signal.mat (produced by
% future_forecast_knn.m) and outputs an actionable Trade Card with entry,
% take-profit, stop-loss, risk/reward, and confidence metrics.
% Also appends each signal to the trade journal CSV.

clearvars -except asset_name scenario; 
if ~exist('asset_name', 'var')
    try
        asset_name = evalin('base', 'asset_name');
    catch
        asset_name = 'BTC';
    end
end
if isempty(asset_name), asset_name = 'BTC'; end
asset_name = upper(char(asset_name));

% =========================================================================
% Load Latest Signal
% =========================================================================
signal_file = fullfile('data', [asset_name '_last_signal.mat']);
if ~exist(signal_file, 'file')
    signal_file = fullfile('data', 'last_signal.mat');
end
if ~exist(signal_file, 'file')
    error('No signal file found for %s. Run the forecast pipeline first (run_pipeline.m).', asset_name);
end
load(signal_file, 'signal');
signal.asset = asset_name;

% =========================================================================
% Extract Core Signal Data
% =========================================================================
entry_price   = signal.entry_price;
forecast_len  = signal.forecast_len;
signal_date   = signal.date;
exit_date     = signal.exit_date;

% Price levels at end of horizon (day 21)
p5_end   = signal.predicted_p5(end);
p25_end  = signal.predicted_p25(end);
p50_end  = signal.predicted_p50(end);   % Median forecast = Take-Profit target
p75_end  = signal.predicted_p75(end);
p95_end  = signal.predicted_p95(end);
mean_end = signal.predicted_mean(end);

% Where the fan comes from: since 2026-10-06 (range_source 'timescales') its mean, median and P5 / P25 / P75 / P95 are the bar-by-bar
% average of the KNNs' own lines (take-profit = fan P95 / P5, stop = fan P5 / P95 path, see the bracket rule below) (daily, weekly, 2- to 6-bar); with that switched off the band is the mixture-of-experts
% range ('moe', 2026-10-02) or the daily KNN's own band ('knn'). The direction is always the daily vote. The daily KNN's own lines are in
% signal.knn_predicted_*.
range_tag = '';
if isfield(signal, 'range_source') && strcmp(signal.range_source, 'moe')
    range_tag = ' [mixture-of-experts range]';
elseif isfield(signal, 'range_source') && strcmp(signal.range_source, 'timescales')
    range_tag = sprintf(' [average of %d KNNs]', numel(signal.fan_knns));   % take-profit and stop come from that average too
end

% Worst-case price along the ENTIRE path (not just endpoint)
p5_worst  = min(signal.predicted_p5);    % Lowest point on the P5 path
p95_worst = max(signal.predicted_p95);   % Highest point on the P95 path

% Direction and confidence
v_sum       = signal.v_sum;
confidence  = signal.confidence;
conf_name   = signal.conf_name;
threshold   = signal.abstention_threshold;
analog_coherence = 1.0;
if isfield(signal, 'analog_coherence') && ~isempty(signal.analog_coherence)
    analog_coherence = signal.analog_coherence;
end
coherence_threshold = 0.0;
if isfield(signal, 'coherence_threshold') && ~isempty(signal.coherence_threshold)
    coherence_threshold = signal.coherence_threshold;
end
regime      = signal.current_regime;
num_models  = signal.num_models;
num_active  = signal.num_active;
num_agree   = signal.num_agree;

regime_names = {'LOW VOLATILITY', 'MEDIUM VOLATILITY', 'HIGH VOLATILITY'};
if regime >= 1 && regime <= 3
    regime_str = sprintf('%s (Regime %d)', regime_names{regime}, regime);
else
    regime_str = 'UNKNOWN';
end

% =========================================================================
% Dynamic Liquidity Sweep & Fakeout Advisor (Independent Side-System)
% =========================================================================
fakeout_active = false;
fakeout_dir = '';
fakeout_desc = '';
fakeout_entry = 0;
fakeout_tp = 0;
fakeout_sl = 0;
fo_rr = 0;
fo_tp_pct = 0;
fo_sl_pct = 0;

try
    if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
        hist_file = fullfile('data', 'BTCUSDT_1d.csv');
        if ~exist(hist_file, 'file')
            hist_file = fullfile('data', 'BTC_1d.csv');
        end
    else
        hist_file = fullfile('data', [asset_name '_1d.csv']);
    end
    if exist(hist_file, 'file')
        hist_opts = detectImportOptions(hist_file);
        hist_data = readtable(hist_file, hist_opts);
        
        hist_close = hist_data.Close;
        hist_high = hist_data.High;
        hist_low = hist_data.Low;
        
        % 1. Local 20-day Range Boundaries (Bollinger-style Support/Resistance)
        sma_20 = mean(hist_close(end-19:end));
        std_20 = std(hist_close(end-19:end));
        upper_bb = sma_20 + 2 * std_20;
        lower_bb = sma_20 - 2 * std_20;
        
        % 2. 14-day RSI (Exhaustion Filter)
        delta_p = diff(hist_close(end-30:end));
        gains = max(delta_p, 0);
        losses = abs(min(delta_p, 0));
        
        % Simple EWMA for RSI
        alpha_rsi_local = 1 / 14;
        avg_gain = mean(gains(1:14));
        avg_loss = mean(losses(1:14));
        for r_idx = 15:length(gains)
            avg_gain = alpha_rsi_local * gains(r_idx) + (1 - alpha_rsi_local) * avg_gain;
            avg_loss = alpha_rsi_local * losses(r_idx) + (1 - alpha_rsi_local) * avg_loss;
        end
        rs_val = avg_gain / (avg_loss + 1e-10);
        rsi_14 = 100 - (100 / (1 + rs_val));
        
        current_close_p = hist_close(end);
        current_high_p = hist_high(end);
        current_low_p = hist_low(end);
        
        % 3. Check for Sweep / Fakeout (Only relevant in Low Volatility Regime 1)
        if regime == 1
            % A. Bearish Fakeout (Sweep above Upper BB / Resistance, RSI Overbought)
            if current_high_p >= upper_bb - (upper_bb * 0.005) && rsi_14 >= 62
                fakeout_active = true;
                fakeout_dir = 'SHORT';
                fakeout_entry = current_high_p;
                fakeout_tp = min(sma_20, current_high_p * 0.99); % Target range mean, at least 1% below entry
                fakeout_sl = max(upper_bb * 1.015, current_high_p * 1.015); % Safe stop loss above upper BB and deviation peak
                
                fakeout_desc = sprintf('BEARISH FAKEOUT (Short Deviation sweep above upper boundary $%s | RSI = %.1f overbought). High probability wick rejection back to the 20-day mean range target of $%s.', ...
                    sprintf('%.0f', upper_bb), rsi_14, sprintf('%.0f', sma_20));
                    
            % B. Bullish Fakeout (Sweep below Lower BB / Support, RSI Oversold)
            elseif current_low_p <= lower_bb + (lower_bb * 0.005) && rsi_14 <= 38
                fakeout_active = true;
                fakeout_dir = 'LONG';
                fakeout_entry = current_low_p;
                fakeout_tp = max(sma_20, current_low_p * 1.01); % Target range mean, at least 1% above entry
                fakeout_sl = min(lower_bb * 0.985, current_low_p * 0.985); % Safe stop loss below lower BB and deviation trough
                
                fakeout_desc = sprintf('BULLISH SWEEP (Long Liquidity sweep below lower boundary $%s | RSI = %.1f oversold). High probability spring rejection back to the 20-day mean range target of $%s.', ...
                    sprintf('%.0f', lower_bb), rsi_14, sprintf('%.0f', sma_20));
            end
            
            if fakeout_active
                fo_reward = abs(fakeout_tp - fakeout_entry);
                fo_risk = abs(fakeout_entry - fakeout_sl);
                fo_rr = fo_reward / max(fo_risk, 1e-8);
                fo_tp_pct = abs(fakeout_tp - fakeout_entry) / fakeout_entry * 100;
                fo_sl_pct = abs(fakeout_sl - fakeout_entry) / fakeout_entry * 100;
            end
        end
    end
catch ME
    % Silently fail to not block main signal execution
end

% =========================================================================
% 21-Day Integrated Path & Risk Analysis
% =========================================================================
path_p50_returns = (signal.predicted_p50 - entry_price) / entry_price * 100;
average_path_p50 = mean(path_p50_returns);
min_path_p50     = min(path_p50_returns);
max_path_p50     = max(path_p50_returns);

% =========================================================================
% Per-asset tuned gates (2026-10-07, user decision; core/gate_tuner.py, refreshed by every Scenario 2). Since the same day the tuner
% picks only the directions traded (LONG and SHORT, LONG only, SHORT only); every other gate stays at the global settings. A gate
% file may still carry conf_gate_by_regime / min_rr / tp_cap_pct / min_agree: each is applied only when present. Used only in the
% averaged-fan mode and while the app setting tuned_gates_enabled is on (fan_settings.json tuned_gates).
% =========================================================================
tuned = [];
if isfield(signal, 'range_source') && strcmp(signal.range_source, 'timescales')
    tuned = read_tuned_gates(asset_name);
end
conf_check_on = true;
if tuned_has(tuned, 'conf_gate_by_regime') && regime >= 1 && regime <= 3
    conf_check_on = logical(tuned.params.conf_gate_by_regime(regime));
end

% =========================================================================
% Determine Trade Direction
% =========================================================================
if conf_check_on && (confidence < threshold || analog_coherence < coherence_threshold)
    direction = 0;       % ABSTAIN
    dir_str   = 'ABSTAIN';
    dir_icon  = '⊘';
elseif v_sum > 0
    direction = 1;       % LONG
    dir_str   = 'LONG';
    dir_icon  = '▲';
elseif v_sum < 0
    direction = -1;      % SHORT
    dir_str   = 'SHORT';
    dir_icon  = '▼';
else
    direction = 0;       % TIE
    dir_str   = 'NEUTRAL';
    dir_icon  = '—';
end
% The daily vote's own direction, shown even when it cannot trade (the card used to hide it behind ABSTAIN), and whether this
% regime is switched off: calibrate_asset_thresholds.m sets the threshold to 1.01 (above the maximum 1.00) when the regime
% showed no edge on the asset's tuning years.
if v_sum > 0
    vote_name = 'LONG ▲';
elseif v_sum < 0
    vote_name = 'SHORT ▼';
else
    vote_name = 'a tie';
end
regime_off = conf_check_on && threshold > 1;
dir_line = sprintf('%s %s', dir_str, dir_icon);
if strcmp(dir_str, 'ABSTAIN') && v_sum ~= 0
    dir_line = sprintf('ABSTAIN %s  (the daily vote itself is %s; see Advice Reason)', dir_icon, vote_name);
end

% =========================================================================
% Leverage, Capital & Funding Parameters (Configurable or Overridden by App)
% =========================================================================
% Default parameters
capital = 1000;
leverage = 5;
daily_funding = 0.03;
min_rr_gate = 1.2;   % Minimum risk:reward to publish a trade (synced from app settings)
max_risk_pct = 2.0;  % Max % of capital lost if the stop-loss is hit (sizes the position, never the stop)
margin_pct = 30;          % Position size on the card: margin as % of capital (synced from the app settings)
crypto_margin_pct = 10;   % the same for crypto assets
trend_sizing = true;      % trend-aligned sizing (2026-10-12): margin x trend_size_up with the 200-day trend, x trend_size_down against it
trend_size_up = 1.5;
trend_size_down = 0.5;
crypto_assets = {'BTC', 'ETH', 'SOL'};

% Load settings from app_settings.txt if it exists
settings_file = fullfile('data', 'app_settings.txt');
if exist(settings_file, 'file')
    try
        fid = fopen(settings_file, 'r');
        if fid ~= -1
            while ~feof(fid)
                line_str = strtrim(fgetl(fid));
                if isempty(line_str) || startsWith(line_str, '%') || startsWith(line_str, '#'), continue; end
                parts = strsplit(line_str, '=');
                if length(parts) == 2
                    key = strtrim(parts{1});
                    val = strtrim(parts{2});
                    switch key
                        case 'capital'
                            capital = str2double(val);
                        case 'leverage'
                            leverage = str2double(val);
                        case 'daily_funding'
                            daily_funding = str2double(val);
                        case 'min_risk_reward'
                            v_rr = str2double(val);
                            if ~isnan(v_rr) && v_rr >= 0, min_rr_gate = v_rr; end
                        case 'risk_per_trade_pct'
                            v_mr = str2double(val);
                            if ~isnan(v_mr) && v_mr > 0, max_risk_pct = v_mr; end
                        case 'margin_pct'
                            v_m = str2double(val);
                            if ~isnan(v_m) && v_m > 0 && v_m <= 100, margin_pct = v_m; end
                        case 'crypto_margin_pct'
                            v_m = str2double(val);
                            if ~isnan(v_m) && v_m > 0 && v_m <= 100, crypto_margin_pct = v_m; end
                        case 'trend_sizing'
                            trend_sizing = any(strcmpi(val, {'true', '1', 'yes', 'on'}));
                        case 'trend_size_up'
                            v_m = str2double(val);
                            if ~isnan(v_m) && v_m > 0 && v_m <= 3, trend_size_up = v_m; end
                        case 'trend_size_down'
                            v_m = str2double(val);
                            if ~isnan(v_m) && v_m > 0 && v_m <= 3, trend_size_down = v_m; end
                        case 'crypto_assets'
                            crypto_assets = strtrim(strsplit(upper(val), ','));
                    end
                end
            end
            fclose(fid);
        end
    catch
    end
end

% Overrides from base workspace (highest priority, e.g. for GUI callbacks/testing)
if evalin('base', "exist('app_capital', 'var')")
    capital = evalin('base', 'app_capital');
end
if evalin('base', "exist('app_leverage', 'var')")
    leverage = evalin('base', 'app_leverage');
end
if evalin('base', "exist('app_daily_funding_rate', 'var')")
    daily_funding = evalin('base', 'app_daily_funding_rate');
end

% Bracket rule: while the fan is the average of the 7 KNNs (range_source 'timescales') the take-profit is the fan's P95 for a
% LONG (P5 for a SHORT) and the stop the fan's P5 path (P95). The minimum risk:reward in this mode is the app setting
% fan_min_risk_reward (default 1.0, written to data/fan_settings.json as min_rr). The 1:0.5 skip and the "median path leans the
% wrong way" skip below do not apply in this mode.
fan_bracket = isfield(signal, 'range_source') && strcmp(signal.range_source, 'timescales');
if fan_bracket
    min_rr_gate = read_fan_min_rr();
    if tuned_has(tuned, 'min_rr')
        min_rr_gate = tuned.params.min_rr;
    end
    tp_tag = '  [fan P95: average of the KNNs]';
else
    tp_tag = '';
end

max_leveraged_risk = 15.0;   % Maximum tolerated loss in % on leveraged position
mmr                = 0.005;  % Maintenance Margin Ratio (0.5% for BTC)


% =========================================================================
% Compute Price Targets and Risk/Reward (Unleveraged and Leveraged)
% =========================================================================
if direction == 1  % LONG
    tp_price = max(ternary(fan_bracket, p95_end, p50_end), entry_price * 1.01);   % TP = median (fan P95 in the averaged-fan mode), min 1% above entry
    sl_price = min(p5_worst, entry_price * 0.99);        % Worst-case downside along entire path, max 1% below entry
    reward   = tp_price - entry_price;
    risk     = entry_price - sl_price;
    
    % Raw asset percent changes
    tp_pct     = (tp_price - entry_price) / entry_price * 100;
    sl_pct     = (sl_price - entry_price) / entry_price * 100;
    
    % Directional trade returns (unleveraged)
    unleveraged_tp = tp_pct;
    unleveraged_sl = sl_pct;
    
    % Isolated margin liquidation price (exact exchange formula: IM + UPnL = MM)
    liq_price = entry_price * (1 - 1/leverage) / (1 - mmr);
    liq_dist_pct = (liq_price - entry_price) / entry_price * 100;
    sl_cushion_pct = (sl_price - liq_price) / entry_price * 100;
    
    % Leverage-safe stop loss (caps leveraged loss at max_leveraged_risk %)
    safe_sl_price = entry_price * (1 - (max_leveraged_risk / 100) / leverage);
    
    % Maximum safe leverage where stop-loss is triggered before liquidation
    max_safe_lev = max(1, floor(1 / max(1e-6, 1 - (sl_price / entry_price) * (1 - mmr))));
    
    % Liquidation hazard check (active leverage)
    liq_hazard = (sl_price <= liq_price);
    
elseif direction == -1  % SHORT
    tp_price = min(ternary(fan_bracket, p5_end, p50_end), entry_price * 0.99);    % TP = median (fan P5 in the averaged-fan mode), max 1% below entry
    sl_price = max(p95_worst, entry_price * 1.01);       % Worst-case upside along entire path, min 1% above entry
    reward   = entry_price - tp_price;
    risk     = sl_price - entry_price;
    
    % Raw asset percent changes
    tp_pct     = (tp_price - entry_price) / entry_price * 100;
    sl_pct     = (sl_price - entry_price) / entry_price * 100;
    
    % Directional trade returns (unleveraged)
    unleveraged_tp = -tp_pct;
    unleveraged_sl = -sl_pct;
    
    % Isolated margin liquidation price (exact exchange formula: IM + UPnL = MM)
    liq_price = entry_price * (1 + 1/leverage) / (1 + mmr);
    liq_dist_pct = (liq_price - entry_price) / entry_price * 100;
    sl_cushion_pct = (liq_price - sl_price) / entry_price * 100;
    
    % Leverage-safe stop loss (caps leveraged loss at max_leveraged_risk %)
    safe_sl_price = entry_price * (1 + (max_leveraged_risk / 100) / leverage);
    
    % Maximum safe leverage where stop-loss is triggered before liquidation
    max_safe_lev = max(1, floor(1 / max(1e-6, (sl_price / entry_price) * (1 + mmr) - 1)));
    
    % Liquidation hazard check (active leverage)
    liq_hazard = (sl_price >= liq_price);
    
else  % ABSTAIN / NEUTRAL
    tp_price = p50_end;
    sl_price = entry_price;
    reward   = 0;
    risk     = 0;
    tp_pct   = 0;
    sl_pct   = 0;
    unleveraged_tp = 0;
    unleveraged_sl = 0;
    liq_price = 0;
    liq_dist_pct = 0;
    sl_cushion_pct = 0;
    safe_sl_price = entry_price;
    max_safe_lev = 10;
    liq_hazard = false;
    
    % Micro-scalp setup calculations are now deferred to the consolidated block below.
end

% Leverage auto-reduction: when the stop sits beyond the liquidation price at the configured
% leverage, the trade is no longer skipped; it is taken at the highest leverage whose liquidation lies beyond the stop
% (max_safe_lev, at least 1x). Every leveraged figure below (card, sizing, setups) then uses that leverage.
leverage_requested = leverage;
leverage_auto_reduced = false;
if direction ~= 0 && liq_hazard && max_safe_lev >= 1 && max_safe_lev < leverage
    leverage = max_safe_lev;
    leverage_auto_reduced = true;
    if direction == 1
        liq_price = entry_price * (1 - 1/leverage) / (1 - mmr);
        sl_cushion_pct = (sl_price - liq_price) / entry_price * 100;
        safe_sl_price = entry_price * (1 - (max_leveraged_risk / 100) / leverage);
        liq_hazard = (sl_price <= liq_price);
    else
        liq_price = entry_price * (1 + 1/leverage) / (1 + mmr);
        sl_cushion_pct = (liq_price - sl_price) / entry_price * 100;
        safe_sl_price = entry_price * (1 + (max_leveraged_risk / 100) / leverage);
        liq_hazard = (sl_price >= liq_price);
    end
    liq_dist_pct = (liq_price - entry_price) / entry_price * 100;
end

mean_pct = (mean_end - entry_price) / entry_price * 100;
leveraged_mean = mean_pct * leverage;

if direction == -1
    leveraged_mean = -mean_pct * leverage;
end

leveraged_tp = unleveraged_tp * leverage;
leveraged_sl = unleveraged_sl * leverage;

if risk > 0
    rr_ratio = reward / risk;
else
    rr_ratio = Inf;
end

% Take-profit cap (2026-10-07, user decision; scripts/research/rr_gate_grid_test.py): in the averaged-fan mode the trade closes
% at the fan's P95 (P5 for a SHORT) but never further than tp_cap_pct from the entry (app setting take_profit_cap_pct, default 5,
% 0 = off, written to data/fan_settings.json as tp_cap_pct). rr_ratio stays the fan's own reward:risk, so the R:R gate, the
% quality label and the Kelly sizing judge the setup as before; rr_trade is the reward:risk of the capped exit.
tp_cap_pct = 0;
tp_capped = false;
tp_fan_price = tp_price;
rr_trade = rr_ratio;
if fan_bracket && direction ~= 0
    tp_cap_pct = read_fan_tp_cap();
    if tuned_has(tuned, 'tp_cap_pct')
        tp_cap_pct = tuned.params.tp_cap_pct;
    end
    if tp_cap_pct > 0 && abs(tp_pct) > tp_cap_pct
        tp_capped = true;
        tp_price = entry_price * (1 + direction * tp_cap_pct / 100);
        tp_pct = (tp_price - entry_price) / entry_price * 100;
        unleveraged_tp = direction * tp_pct;
        leveraged_tp = unleveraged_tp * leverage;
        if risk > 0
            rr_trade = abs(tp_price - entry_price) / risk;
        end
        tp_tag = sprintf('  [capped at %+.0f%%; fan %s %s]', direction * tp_cap_pct, ternary(direction == 1, 'P95', 'P5'), format_usd(tp_fan_price));
    end
end

% =========================================================================
% Google TimesFM 3.0 Foundation Model & Forward Volatility Bridge
% =========================================================================
has_tfm = false;
tfm_forecast_file = fullfile('data', [asset_name '_timesfm_forecast.json']);

% Automatically invoke Python bridge worker to guarantee fresh forecast & volatility
try
    py_script = '';
    if exist(fullfile('..', 'core', 'export_timesfm.py'), 'file')
        py_script = fullfile('..', 'core', 'export_timesfm.py');
    elseif exist(fullfile('core', 'export_timesfm.py'), 'file')
        py_script = fullfile('core', 'export_timesfm.py');
    elseif exist(fullfile(pwd, 'core', 'export_timesfm.py'), 'file')
        py_script = fullfile(pwd, 'core', 'export_timesfm.py');
    elseif exist(fullfile(pwd, '..', 'core', 'export_timesfm.py'), 'file')
        py_script = fullfile(pwd, '..', 'core', 'export_timesfm.py');
    end
    if ~isempty(py_script)
        cmd_tfm = sprintf('python "%s" %s', py_script, asset_name);
        [st_tfm, out_tfm] = system(cmd_tfm);
        if st_tfm == 0
            fprintf('[TimesFM] Foundation & Volatility bridge updated for %s.\n', asset_name);
        else
            fprintf('[TimesFM] Bridge notice: %s\n', strtrim(out_tfm));
        end
    end
catch ME_tfm
    fprintf('[TimesFM] Bridge notice: %s\n', ME_tfm.message);
end

% Read and parse the bridge metadata
tfm_data = struct();
tfm_val = struct();
tfm_fc = struct();
tfm_vol = struct();
blended_return_pct = mean_pct;
tfm_return_pct = 0.0;
tfm_direction = 'NEUTRAL';
filter_contrarian_short = false;
% The TimesFM "contrarian short" flag is shown on the card but does NOT veto a trade. Historical out-of-sample test
% (2026-10-01, 9 assets): KNN shorts the filter blocks hit 39.1% vs 39.6% for the shorts it allows, i.e. it removes
% nothing worse than what it keeps. Set to true only after a test shows the filter helps.
tfm_veto_enabled = false;
tfm_agreement = 'NEUTRAL';
tfm_conf_mult = 1.0;
fwd_vol = 0.0;
vol_trend = 'FLAT';
vol_regime = regime_str;

if exist(tfm_forecast_file, 'file')
    try
        tfm_raw = fileread(tfm_forecast_file);
        tfm_data = jsondecode(tfm_raw);
        if isfield(tfm_data, 'timesfm_forecast') && isfield(tfm_data, 'timesfm_validation')
            has_tfm = true;
            tfm_fc = tfm_data.timesfm_forecast;
            tfm_val = tfm_data.timesfm_validation;
            tfm_return_pct = tfm_fc.predicted_return_pct;
            tfm_direction = tfm_fc.predicted_direction;
            
            % Dynamically compute exact 70/30 blended return with current mean_pct
            blended_return_pct = 0.70 * mean_pct + 0.30 * tfm_return_pct;
            
            % Check contrarian short trap: OmniKNN has negative lean (mean_pct < -0.05 or direction == -1)
            % but TimesFM detects positive continuation (tfm_return_pct > 0.05)
            if (mean_pct < -0.05 || direction == -1) && tfm_return_pct > 0.05
                filter_contrarian_short = true;
                tfm_agreement = 'CONTRARIAN_SHORT_CONFLICT';
                tfm_conf_mult = 0.50;
            elseif (mean_pct > 0.05 || direction == 1) && tfm_return_pct < -0.05
                filter_contrarian_short = false;
                tfm_agreement = 'CONTRARIAN_LONG_CONFLICT';
                tfm_conf_mult = 0.70;
            elseif (mean_pct >= 0 && tfm_return_pct >= 0) || (mean_pct <= 0 && tfm_return_pct <= 0)
                filter_contrarian_short = false;
                if mean_pct >= 0
                    tfm_agreement = 'AGREE_BULLISH';
                else
                    tfm_agreement = 'AGREE_BEARISH';
                end
                tfm_conf_mult = 1.15;
            else
                filter_contrarian_short = false;
                tfm_agreement = 'NEUTRAL';
                tfm_conf_mult = 1.0;
            end
            if isfield(tfm_data, 'timesfm_volatility')
                tfm_vol = tfm_data.timesfm_volatility;
                if isfield(tfm_vol, 'predicted_avg_volatility')
                    fwd_vol = tfm_vol.predicted_avg_volatility;
                end
                if isfield(tfm_vol, 'vol_trend')
                    vol_trend = tfm_vol.vol_trend;
                end
                if isfield(tfm_vol, 'regime_name')
                    vol_regime = tfm_vol.regime_name;
                end
            end
        end
    catch ME_dec
        fprintf('[TimesFM] JSON parse notice: %s\n', ME_dec.message);
    end
end

% =========================================================================
% Actionable Recommendation & Path Trajectory-Aware Overrides
% =========================================================================
actionable_recommendation = dir_str;
actionable_icon = dir_icon;
actionable_reason = 'Meets all risk management and trend alignment parameters.';

if direction == 1 % Raw model says LONG
    % No direction flips. A trade always has the direction the validated ensemble vote gave it: a path-shape heuristic
    % that reversed the vote (the old "tactical override") was never validated, so the walk-forward accuracy does not
    % describe it. A vote that the 21-day path strongly contradicts is skipped instead (next rule).
    if ~fan_bracket && (rr_ratio < 0.5 || average_path_p50 < -0.5)
        actionable_recommendation = 'ABSTAIN / SKIP';
        actionable_icon = '⊘';
        direction = 0; % Operational override to ABSTAIN
        if rr_ratio < 0.5 && average_path_p50 < -0.5
            actionable_reason = sprintf('CRITICAL: Violates Risk Management (Risk:Reward = 1:%.2f < 1:0.5) & Trajectory is heavily Bearish-Biased (average path return = %.2f%%). Price spends the vast majority of the 21 days in drawdown. Skip LONG trade.', rr_ratio, average_path_p50);
        elseif rr_ratio < 0.5
            actionable_reason = sprintf('WARNING: Violates Risk Management (Risk:Reward = 1:%.2f < 1:0.5). Downside tail risk is highly disproportionate to the target reward. Skip LONG trade.', rr_ratio);
        else
            actionable_reason = sprintf('WARNING: Trajectory is Bearish-Biased (average path return = %.2f%%). Price is expected to spend the vast majority of the 21 days in drawdown. Risk of early stop-out is extremely high. Skip LONG trade.', average_path_p50);
        end
    end
    
elseif direction == -1 % Raw model says SHORT
    % TimesFM Foundation AI Contrarian Short Trap Protection (disabled unless tfm_veto_enabled; see above)
    if has_tfm && filter_contrarian_short && tfm_veto_enabled
        actionable_recommendation = 'ABSTAIN / SHORT BLOCKED';
        actionable_icon = '🛡️';
        actionable_reason = sprintf('CONTRARIAN SHORT FILTER: OmniKNN signals SHORT (%+.1f%%), but TimesFM projects upward momentum (%+.2f%%). Trade filtered to prevent short squeeze trap.', mean_pct, tfm_return_pct);
        direction = 0; % Operational override to ABSTAIN
    % No direction flips. A trade always has the direction the validated ensemble vote gave it: a path-shape heuristic
    % that reversed the vote (the old "tactical override") was never validated, so the walk-forward accuracy does not
    % describe it. A vote that the 21-day path strongly contradicts is skipped instead (next rule).
    elseif ~fan_bracket && (rr_ratio < 0.5 || average_path_p50 > 0.5)
        actionable_recommendation = 'ABSTAIN / SKIP';
        actionable_icon = '⊘';
        direction = 0; % Operational override to ABSTAIN
        if rr_ratio < 0.5 && average_path_p50 > 0.5
            actionable_reason = sprintf('CRITICAL: Violates Risk Management (Risk:Reward = 1:%.2f < 1:0.5) & Trajectory is heavily Bullish-Biased (average path return = %.2f%%). Price spends the vast majority of the 21 days in drawdown for SHORT. Skip SHORT trade.', rr_ratio, average_path_p50);
        elseif rr_ratio < 0.5
            actionable_reason = sprintf('WARNING: Violates Risk Management (Risk:Reward = 1:%.2f < 1:0.5). Downside tail risk is highly disproportionate to the target reward. Skip SHORT trade.', rr_ratio);
        else
            actionable_reason = sprintf('WARNING: Trajectory is Bullish-Biased (average path return = %.2f%%). Price is expected to spend the vast majority of the 21 days in drawdown for SHORT. Risk of early stop-out is extremely high. Skip SHORT trade.', average_path_p50);
        end
    end
else % direction == 0 (Raw model says ABSTAIN / NEUTRAL)
    if has_tfm && filter_contrarian_short && tfm_veto_enabled
        actionable_recommendation = 'ABSTAIN / SHORT BLOCKED';
        actionable_icon = '🛡️';
        actionable_reason = sprintf('CONTRARIAN TRAP GUARD: Weak/chop consensus with negative lean (%+.1f%%), but TimesFM forecasts upward momentum (%+.2f%%). Range shorting is strictly blocked.', mean_pct, tfm_return_pct);
    else
        actionable_recommendation = 'ABSTAIN / SKIP';
        actionable_icon = '⊘';
        if regime_off
            actionable_reason = sprintf(['REGIME OFF: the daily vote is %s (%d of %d models), but %s does not trade in %s: ' ...
                'at its last Full Reset no confidence level showed an edge there on its tuning years (best below 52%% right, or too ' ...
                'few signals), so its threshold is %.2f, above the maximum 1.00.'], vote_name, num_agree, num_active, asset_name, ...
                regime_str, threshold);
        elseif v_sum == 0
            actionable_reason = 'NEUTRAL: the daily vote is a tie.';
        elseif conf_check_on && confidence < threshold
            actionable_reason = sprintf('LOW CONFIDENCE: the daily vote is %s with %s %.3f, below this regime''s threshold %.3f.', ...
                vote_name, conf_name, confidence, threshold);
        elseif conf_check_on && analog_coherence < coherence_threshold
            actionable_reason = sprintf(['LOW COHERENCE: the daily vote is %s, but its analogs are split (coherence %.2f, this regime ' ...
                'needs %.2f; 1 = all point the same way, 0 = half each way).'], vote_name, analog_coherence, coherence_threshold);
        else
            actionable_reason = 'Low model consensus / confidence below trading threshold.';
        end
    end
end

% Risk gates (enforced at signal time, not just advisory text):
%   1) stop-loss must be hit BEFORE liquidation at the configured leverage
%   2) risk:reward must meet the configured minimum (min_risk_reward)
risk_gate_hit = false;
if direction ~= 0 && ~contains(upper(actionable_recommendation), 'ABSTAIN') && ~contains(upper(actionable_recommendation), 'SKIP')
    if liq_hazard
        risk_gate_hit = true;
        actionable_recommendation = 'ABSTAIN / SKIP';
        actionable_icon = '⊘';
        actionable_reason = sprintf('RISK GATE: Stop-Loss (%.1f%% away) would be hit AFTER liquidation at %dx leverage. Max safe leverage is %dx.', abs(sl_pct), leverage, max_safe_lev);
    elseif isfinite(rr_ratio) && rr_ratio < min_rr_gate
        % Judged on the fan's own reward:risk (rr_ratio), not the capped exit (rr_trade): with a +5% cap the capped R:R
        % blocks every call whose stop lies beyond 5% (all BTC / ETH / NVDA / GOOGL / WTOIL calls in the 2020-26
        % walk-forward; 2026-10-09 check), the setup rejected on 2026-10-07 (rr_gate_grid_test.py).
        risk_gate_hit = true;
        actionable_recommendation = 'ABSTAIN / SKIP';
        actionable_icon = '⊘';
        actionable_reason = sprintf('RISK GATE: Risk:Reward 1:%.2f is below the minimum 1:%.2f.', rr_ratio, min_rr_gate);
    end
end

% Timescale agreement gate: a LONG / SHORT is taken only when all seven KNNs (daily vote, weekly, 2- to 6-bar) point the same way
% as the call. Switch: data/fan_settings.json agreement_gate (timescale_agreement_gate in the app settings; missing file = on).
agreement_gate_hit = false;
min_agree = 7;
if tuned_has(tuned, 'min_agree')
    min_agree = tuned.params.min_agree;
end
if direction ~= 0 && ~contains(upper(actionable_recommendation), 'ABSTAIN') && ~contains(upper(actionable_recommendation), 'SKIP') ...
        && (read_gate_setting() || tuned_has(tuned, 'min_agree'))
    gate_ok = false;
    gate_txt = 'the timescale KNN readings are missing';
    if isfield(signal, 'multiscale') && isstruct(signal.multiscale) && isfield(signal.multiscale, 'agreement')
        gate_ag = signal.multiscale.agreement;
        gate_with = sum(gate_ag.votes == direction);
        gate_ok = gate_ag.n_voices == 7 && gate_with >= min_agree;
        gate_txt = sprintf('%d of %d KNNs point %s', gate_with, gate_ag.n_voices, ternary(direction == 1, 'UP with the LONG call', 'DOWN with the SHORT call'));
    end
    if ~gate_ok
        agreement_gate_hit = true;
        actionable_recommendation = 'ABSTAIN / SKIP';
        actionable_icon = '⊘';
        actionable_reason = sprintf('TIMESCALE GATE: only %s; a trade needs %d of 7 (daily, weekly, 2- to 6-bar) to agree%s.', ...
            gate_txt, min_agree, ternary(tuned_has(tuned, 'min_agree'), ' (tuned for this asset)', ''));
    end
end

% Tuned directions / no-trade (per asset, from core/gate_tuner.py)
tuned_gate_hit = false;
if ~isempty(tuned) && direction ~= 0 && ~contains(upper(actionable_recommendation), 'ABSTAIN') && ~contains(upper(actionable_recommendation), 'SKIP')
    if ~tuned.trade
        tuned_gate_hit = true;
        actionable_reason = 'TUNED GATE: no gate setting made money on this asset''s walk-forward history, so it is set to not trade (Scenario 2 re-tunes it).';
    elseif strcmp(tuned.params.directions, 'long') && direction == -1
        tuned_gate_hit = true;
        actionable_reason = 'TUNED GATE: this asset is tuned to trade LONG only (SHORT calls lost on its walk-forward history).';
    elseif strcmp(tuned.params.directions, 'short') && direction == 1
        tuned_gate_hit = true;
        actionable_reason = 'TUNED GATE: this asset is tuned to trade SHORT only (LONG calls lost on its walk-forward history).';
    end
    if tuned_gate_hit
        actionable_recommendation = 'ABSTAIN / SKIP';
        actionable_icon = '⊘';
    end
end
agreement_gate_hit = agreement_gate_hit || tuned_gate_hit;

% Universal Guard: Any ABSTAIN, SKIP, or NO_TRADE advice strictly zeroes out active direction
if contains(upper(actionable_recommendation), 'ABSTAIN') || contains(upper(actionable_recommendation), 'SKIP') || contains(upper(actionable_recommendation), 'NO TRADE') || contains(upper(actionable_recommendation), 'NO_TRADE')
    direction = 0;
end

if direction ~= 0 && leverage_auto_reduced
    actionable_reason = sprintf('%s Leverage auto-reduced from %dx to %dx: at %dx the liquidation price lies before the Stop-Loss.', ...
        actionable_reason, leverage_requested, leverage, leverage_requested);
end

% Trade quality assessment (Leverage-Aware status overrides)
if direction == 0
    if risk_gate_hit || agreement_gate_hit
        status = ['NO TRADE — ', actionable_reason];
    elseif has_tfm && filter_contrarian_short && tfm_veto_enabled
        status = sprintf('NO TRADE — Contrarian Short Trap Guarded (OmniKNN %+.1f%% vs TimesFM %+.2f%%)', mean_pct, tfm_return_pct);
    elseif regime_off && strcmp(dir_str, 'ABSTAIN')
        status = sprintf('NO TRADE — %s does not trade in %s (regime switched off)', asset_name, regime_str);
    else
        status = ['NO TRADE — ', actionable_reason];
    end
elseif strcmp(actionable_recommendation, 'ABSTAIN / SKIP') || contains(actionable_recommendation, 'ABSTAIN')
    status = ['NO TRADE — ', actionable_reason];
elseif liq_hazard
    status = sprintf('CRITICAL LEVERAGE HAZARD — %dx leverage liquidates before Stop-Loss! Cap leverage at ≤%dx.', leverage, max_safe_lev);
elseif rr_ratio >= 2.0
    status = 'STRONG TRADE — Excellent risk/reward';
elseif rr_ratio >= 1.5
    status = 'GOOD TRADE — Favorable risk/reward';
elseif rr_ratio >= 1.0
    status = 'MARGINAL — Risk/reward is acceptable but not ideal';
else
    status = 'CAUTION — Risk exceeds reward, consider skipping';
end

% Append drawdown advisory if leveraged stop-loss loss is heavy (>50% margin)
if direction ~= 0 && ~liq_hazard && abs(leveraged_sl) > 50.0 && ~strcmp(actionable_recommendation, 'ABSTAIN / SKIP')
    status = sprintf('%s (Drawdown Advisory: Consider ≤%dx leverage for capital protection)', status, min(3, max_safe_lev));
end

% =========================================================================
% Kelly Criterion Sizing & Funding Rate Calculations
% =========================================================================
% Win probability: the ensemble "confidence" is a vote share, NOT a probability (it saturates at
% 100%), so it must not be fed to Kelly. Use the asset's backtest directional accuracy instead,
% shrunk halfway toward 50% and hard-capped, because backtest accuracy is optimistic.
% Preferred source: core/validation.py walk-forward result, written to <ASSET>_honest_validation.json,
% with SEPARATE win probabilities for longs and shorts (each shrunk toward how often the market moved
% that way anyway). Fallback: shrunk backtest accuracy.
p_win = 0.55;
p_win_source = 'default';
edge_proven = false;
p_side = struct('long', struct('p', NaN, 'proven', false), 'short', struct('p', NaN, 'proven', false));
try
    hv_file = fullfile('data', [asset_name '_honest_validation.json']);
    if exist(hv_file, 'file')
        hv = jsondecode(fileread(hv_file));
        if isfield(hv, 'sizing_inputs') && isfield(hv.sizing_inputs, 'p_win')
            si = hv.sizing_inputs;
            p_win = si.p_win;
            p_win_source = si.source;
            edge_proven = logical(si.edge_proven);
            for side_c = {'long', 'short'}
                sd = side_c{1};
                if isfield(si, sd) && isfield(si.(sd), 'p_win')
                    p_side.(sd).p = si.(sd).p_win;
                    p_side.(sd).proven = logical(si.(sd).edge_proven);
                end
            end
        end
    end
    if strcmp(p_win_source, 'default')
        bt_file_k = fullfile('data', [asset_name '_backtest.json']);
        if exist(bt_file_k, 'file')
            bt_k = jsondecode(fileread(bt_file_k));
            if isfield(bt_k, 'directional_accuracy_pct') && isnumeric(bt_k.directional_accuracy_pct)
                p_win = 0.5 + 0.5 * (bt_k.directional_accuracy_pct / 100 - 0.5);
                p_win_source = 'backtest_shrunk';
            end
        end
    end
catch
end
% Pick the side that matches the trade actually being taken (after overrides and gates).
side_name = '';
if direction == 1
    side_name = 'long';
elseif direction == -1
    side_name = 'short';
end
if ~isempty(side_name) && ~isnan(p_side.(side_name).p)
    p_win = p_side.(side_name).p;
    edge_proven = p_side.(side_name).proven;
    p_win_source = [p_win_source ' ' side_name];
end
% Below 50% is allowed on purpose: a short against an up-drifting asset may genuinely lose more often
% than it wins, and Kelly then correctly sizes it to zero.
p_win = max(0.30, min(0.65, p_win));
% Without a proven out-of-sample edge the position is only a probe (same rule as core/allocation.py).
unproven_risk_scale = 0.35;
if edge_proven
    main_risk_scale = 1.0;
else
    main_risk_scale = unproven_risk_scale;
end
b_payoff = rr_ratio;
if isinf(b_payoff) || isnan(b_payoff) || b_payoff <= 0
    kelly_f = 0;
else
    kelly_f = p_win - (1 - p_win) / b_payoff;
    kelly_f = max(0, kelly_f);
end

% Safety fractions
kelly_full = kelly_f;
kelly_half = 0.5 * kelly_f;
kelly_quarter = 0.25 * kelly_f;

% Per-trade risk cap: margin * leverage * stop-distance <= max_risk_pct of capital.
% The stop stays wide (volatility-appropriate for the 21-day horizon); only the position shrinks.
stop_dist_frac = abs(unleveraged_sl) / 100;
if direction ~= 0 && stop_dist_frac > 0 && leverage > 0
    margin_cap = min(capital, capital * (max_risk_pct / 100) * main_risk_scale / (leverage * stop_dist_frac));
else
    margin_cap = 0;
end

% USD Margins
margin_full = min(capital * kelly_full, margin_cap);
margin_half = min(capital * kelly_half, margin_cap);
margin_quarter = min(capital * kelly_quarter, margin_cap);
% Effective kelly fractions after the cap (downstream cards/JSON read these)
if capital > 0
    kelly_full = margin_full / capital;
    kelly_half = margin_half / capital;
    kelly_quarter = margin_quarter / capital;
end

% USD Notional Sizing
notional_full = margin_full * leverage;
notional_half = margin_half * leverage;
notional_quarter = margin_quarter * leverage;

% Position Size (BTC)
btc_size_full = notional_full / entry_price;
btc_size_half = notional_half / entry_price;
btc_size_quarter = notional_quarter / entry_price;

% Funding accumulation (for 21-day horizon)
D_horizon = forecast_len;
funding_acc_pct = daily_funding * D_horizon; % In % of position value
funding_acc_val = entry_price * (funding_acc_pct / 100);

if direction == 1 % LONG
    % LONG pays positive funding
    net_unleveraged_tp = unleveraged_tp - funding_acc_pct;
    net_unleveraged_sl = unleveraged_sl - funding_acc_pct;
    net_tp_price = tp_price - funding_acc_val;
    net_sl_price = sl_price - funding_acc_val;
elseif direction == -1 % SHORT
    % SHORT receives positive funding
    % A short is NOT credited funding (positive funding is not guaranteed; the journal charges longs only)
    net_unleveraged_tp = unleveraged_tp;
    net_unleveraged_sl = unleveraged_sl;
    net_tp_price = tp_price;
    net_sl_price = sl_price;
else
    net_unleveraged_tp = 0;
    net_unleveraged_sl = 0;
    net_tp_price = entry_price;
    net_sl_price = entry_price;
end

net_leveraged_tp = net_unleveraged_tp * leverage;
net_leveraged_sl = net_unleveraged_sl * leverage;

% Position size: the % of capital to put in as margin (app settings; crypto separately), and what the stop-loss and the
% take-profit then do to the whole capital (funding-discounted, at the leverage actually used; a loss never exceeds the margin).
is_crypto_asset = any(strcmpi(asset_name, crypto_assets));
pos_margin_pct = ternary(is_crypto_asset, crypto_margin_pct, margin_pct);
if direction == 0, pos_margin_pct = 0; end
% Trend-aligned sizing (2026-10-12, user decision; scratch/papers_2026-10-12/battery.py H5): the margin is multiplied by trend_size_up when
% the call goes with the 200-day trend (LONG above the 200-day average of closed daily closes, SHORT below it) and by trend_size_down when
% it goes against it. Same calls, same stops: only the size changes.
pos_margin_base_pct = pos_margin_pct;
pos_trend_mult = 1;
pos_trend_side = 0;
pos_trend_dist_pct = NaN;
pos_trend_label = '';
if trend_sizing && direction ~= 0
    [pos_trend_side, pos_trend_dist_pct] = read_trend_side(asset_name);
    if pos_trend_side ~= 0
        if direction * pos_trend_side > 0
            pos_trend_mult = trend_size_up;
        else
            pos_trend_mult = trend_size_down;
        end
        pos_margin_pct = min(pos_margin_base_pct * pos_trend_mult, 100);
        pos_trend_label = sprintf('%s %s its 200-day average (%+.1f%%): %s the trend, margin x%g', ...
            ternary(direction == 1, 'LONG', 'SHORT'), ternary(pos_trend_side > 0, 'above', 'below'), pos_trend_dist_pct, ...
            ternary(direction * pos_trend_side > 0, 'WITH', 'AGAINST'), pos_trend_mult);
    else
        pos_trend_label = 'trend unknown (fewer than 200 closed daily bars): base size';
    end
end
pos_notional_pct = pos_margin_pct * leverage;
pos_loss_at_sl_pct = pos_margin_pct * max(net_leveraged_sl, -100) / 100;
pos_gain_at_tp_pct = pos_margin_pct * net_leveraged_tp / 100;

% =========================================================================
% Sizing & Funding Calculations for Optional Setups
% =========================================================================

% 1. Optional Limit-Entry Setup (Dip-Buying / Rally-Selling)
dip_direction = 0;
dip_entry = 0;
dip_tp = 0;
dip_sl = 0;
dip_reward = 0;
dip_risk = 0;
dip_rr = 0;
dip_tp_pct = 0;
dip_sl_pct = 0;
dip_net_unleveraged_tp = 0;
dip_net_unleveraged_sl = 0;
dip_net_tp_price = 0;
dip_net_sl_price = 0;
dip_leveraged_tp = 0;
dip_leveraged_sl = 0;
dip_net_leveraged_tp = 0;
dip_net_leveraged_sl = 0;
dip_liq_price = 0;
dip_funding_acc_val = 0;
dip_kelly_f = 0;
dip_margin_full = 0; dip_margin_half = 0; dip_margin_quarter = 0;
dip_notional_full = 0; dip_notional_half = 0; dip_notional_quarter = 0;
dip_btc_size_full = 0; dip_btc_size_half = 0; dip_btc_size_quarter = 0;

if strcmp(actionable_recommendation, 'ABSTAIN / SKIP')
    if v_sum > 0 % Raw LONG skipped
        dip_direction = 1;
        dip_entry = p5_end;
        dip_tp = p50_end;
        % The stop sits at least 1% beyond the limit entry, like the main trade's. A quantile band that only widens (the mixture-of-experts range)
        % has its lowest P5 point AT the entry, which would otherwise mean a zero-risk trade with an absurd risk:reward and no size.
        dip_sl = min(p5_worst, dip_entry * 0.99);
        dip_reward = dip_tp - dip_entry;
        dip_risk = dip_entry - dip_sl;
    elseif v_sum < 0 % Raw SHORT skipped
        dip_direction = -1;
        dip_entry = p95_end;
        dip_tp = p50_end;
        dip_sl = max(p95_worst, dip_entry * 1.01);
        dip_reward = dip_entry - dip_tp;
        dip_risk = dip_sl - dip_entry;
    end
    
    if dip_direction ~= 0
        dip_rr = dip_reward / max(dip_risk, 1e-8);
        dip_tp_pct = dip_reward / dip_entry * 100;
        dip_sl_pct = -dip_risk / dip_entry * 100;
        dip_funding_acc_val = dip_entry * (funding_acc_pct / 100);
        
        if dip_direction == 1
            dip_net_unleveraged_tp = dip_tp_pct - funding_acc_pct;
            dip_net_unleveraged_sl = dip_sl_pct - funding_acc_pct;
            dip_net_tp_price = dip_tp - dip_funding_acc_val;
            dip_net_sl_price = dip_sl - dip_funding_acc_val;
            dip_liq_price = dip_entry * (1 - 1/leverage) / (1 - mmr);
        else
            dip_net_unleveraged_tp = dip_tp_pct + funding_acc_pct;
            dip_net_unleveraged_sl = dip_sl_pct + funding_acc_pct;
            dip_net_tp_price = dip_tp + dip_funding_acc_val;
            dip_net_sl_price = dip_sl + dip_funding_acc_val;
            dip_liq_price = dip_entry * (1 + 1/leverage) / (1 + mmr);
        end
        
        dip_leveraged_tp = dip_tp_pct * leverage;
        dip_leveraged_sl = dip_sl_pct * leverage;
        dip_net_leveraged_tp = dip_net_unleveraged_tp * leverage;
        dip_net_leveraged_sl = dip_net_unleveraged_sl * leverage;
        
        % Kelly Position Sizing for Limit-Entry: same calibrated win probability and per-trade risk
        % cap as the main trade (never the raw vote share). The limit fill is uncertain, so the risk
        % budget is halved on top of the edge-proven scaling.
        if dip_direction == 1, dip_side = 'long'; else, dip_side = 'short'; end
        dip_p_win = p_side.(dip_side).p;
        if isnan(dip_p_win), dip_p_win = p_win; end
        dip_p_win = max(0.30, min(0.65, dip_p_win));
        [dip_kelly_f, dip_margin_full, dip_margin_half, dip_margin_quarter] = size_setup( ...
            dip_p_win, dip_rr, abs(dip_sl_pct) / 100, capital, leverage, max_risk_pct, 0.5 * main_risk_scale);

        dip_notional_full = dip_margin_full * leverage;
        dip_notional_half = dip_margin_half * leverage;
        dip_notional_quarter = dip_margin_quarter * leverage;
        
        dip_btc_size_full = dip_notional_full / dip_entry;
        dip_btc_size_half = dip_notional_half / dip_entry;
        dip_btc_size_quarter = dip_notional_quarter / dip_entry;
    end
end

% 2. Optional Range-Bound Micro-Scalp Setup
scalp_direction = 0;
scalp_dir_str = '';
scalp_tp = 0;
scalp_sl = 0;
scalp_reward = 0;
scalp_risk = 0;
scalp_rr = 0;
scalp_tp_pct = 0;
scalp_sl_pct = 0;
scalp_net_unleveraged_tp = 0;
scalp_net_unleveraged_sl = 0;
scalp_net_tp_price = 0;
scalp_net_sl_price = 0;
scalp_leveraged_tp = 0;
scalp_leveraged_sl = 0;
scalp_net_leveraged_tp = 0;
scalp_net_leveraged_sl = 0;
scalp_liq_price = 0;
scalp_funding_acc_val = 0;
scalp_kelly_f = 0;
scalp_margin_full = 0; scalp_margin_half = 0; scalp_margin_quarter = 0;
scalp_notional_full = 0; scalp_notional_half = 0; scalp_notional_quarter = 0;
scalp_btc_size_full = 0; scalp_btc_size_half = 0; scalp_btc_size_quarter = 0;

if direction == 0
    if v_sum >= 0
        scalp_direction = 1;
        scalp_dir_str = 'LONG ▲';
        scalp_tp = max(p75_end, entry_price * 1.005); % Target expected range high, min 0.5% above entry
        scalp_sl = min(p25_end, entry_price * 0.995); % Invalidation range low, max 0.5% below entry
        scalp_reward = scalp_tp - entry_price;
        scalp_risk = entry_price - scalp_sl;
    else
        scalp_direction = -1;
        scalp_dir_str = 'SHORT ▼';
        scalp_tp = min(p25_end, entry_price * 0.995); % Target expected range low, max 0.5% below entry
        scalp_sl = max(p75_end, entry_price * 1.005); % Invalidation range high, min 0.5% above entry
        scalp_reward = entry_price - scalp_tp;
        scalp_risk = scalp_sl - entry_price;
    end
    
    scalp_rr = scalp_reward / max(scalp_risk, 1e-8);
    scalp_tp_pct = scalp_reward / entry_price * 100;
    scalp_sl_pct = -scalp_risk / entry_price * 100;
    scalp_funding_acc_val = entry_price * (funding_acc_pct / 100);
    
    if scalp_direction == 1
        scalp_net_unleveraged_tp = scalp_tp_pct - funding_acc_pct;
        scalp_net_unleveraged_sl = scalp_sl_pct - funding_acc_pct;
        scalp_net_tp_price = scalp_tp - scalp_funding_acc_val;
        scalp_net_sl_price = scalp_sl - scalp_funding_acc_val;
        scalp_liq_price = entry_price * (1 - 1/leverage) / (1 - mmr);
    else
        scalp_net_unleveraged_tp = scalp_tp_pct + funding_acc_pct;
        scalp_net_unleveraged_sl = scalp_sl_pct + funding_acc_pct;
        scalp_net_tp_price = scalp_tp + scalp_funding_acc_val;
        scalp_net_sl_price = scalp_sl + scalp_funding_acc_val;
        scalp_liq_price = entry_price * (1 + 1/leverage) / (1 + mmr);
    end
    
    scalp_leveraged_tp = scalp_tp_pct * leverage;
    scalp_leveraged_sl = scalp_sl_pct * leverage;
    scalp_net_leveraged_tp = scalp_net_unleveraged_tp * leverage;
    scalp_net_leveraged_sl = scalp_net_unleveraged_sl * leverage;
    
    % Kelly Position Sizing for Micro-Scalp. This setup has no backtest behind it, so it gets no
    % edge (p_win = 50%) and a quarter of the normal risk budget: a probe, not a conviction trade.
    scalp_p_win = 0.50;
    [scalp_kelly_f, scalp_margin_full, scalp_margin_half, scalp_margin_quarter] = size_setup( ...
        scalp_p_win, scalp_rr, abs(scalp_sl_pct) / 100, capital, leverage, max_risk_pct, 0.25);

    scalp_notional_full = scalp_margin_full * leverage;
    scalp_notional_half = scalp_margin_half * leverage;
    scalp_notional_quarter = scalp_margin_quarter * leverage;
    
    scalp_btc_size_full = scalp_notional_full / entry_price;
    scalp_btc_size_half = scalp_notional_half / entry_price;
    scalp_btc_size_quarter = scalp_notional_quarter / entry_price;
end

% 3. Complementary Liquidity Sweep & Fakeout Advisor Setup
fo_net_unleveraged_tp = 0;
fo_net_unleveraged_sl = 0;
fo_net_tp_price = 0;
fo_net_sl_price = 0;
fo_leveraged_tp = 0;
fo_leveraged_sl = 0;
fo_net_leveraged_tp = 0;
fo_net_leveraged_sl = 0;
fo_liq_price = 0;
fo_funding_acc_val = 0;
fo_kelly_f = 0;
fo_margin_full = 0; fo_margin_half = 0; fo_margin_quarter = 0;
fo_notional_full = 0; fo_notional_half = 0; fo_notional_quarter = 0;
fo_btc_size_full = 0; fo_btc_size_half = 0; fo_btc_size_quarter = 0;

if fakeout_active
    fo_tp_pct_net = fo_tp_pct;
    fo_sl_pct_net = -fo_sl_pct;
    fo_funding_acc_val = fakeout_entry * (funding_acc_pct / 100);
    
    if strcmp(fakeout_dir, 'LONG')
        fo_net_unleveraged_tp = fo_tp_pct_net - funding_acc_pct;
        fo_net_unleveraged_sl = fo_sl_pct_net - funding_acc_pct;
        fo_net_tp_price = fakeout_tp - fo_funding_acc_val;
        fo_net_sl_price = fakeout_sl - fo_funding_acc_val;
        fo_liq_price = fakeout_entry * (1 - 1/leverage) / (1 - mmr);
        
        fo_leveraged_tp = fo_tp_pct_net * leverage;
        fo_leveraged_sl = fo_sl_pct_net * leverage;
    else % SHORT
        fo_net_unleveraged_tp = fo_tp_pct_net + funding_acc_pct;
        fo_net_unleveraged_sl = fo_sl_pct_net + funding_acc_pct;
        fo_net_tp_price = fakeout_tp + fo_funding_acc_val;
        fo_net_sl_price = fakeout_sl + fo_funding_acc_val;
        fo_liq_price = fakeout_entry * (1 + 1/leverage) / (1 + mmr);
        
        fo_leveraged_tp = fo_tp_pct_net * leverage;
        fo_leveraged_sl = fo_sl_pct_net * leverage;
    end
    
    fo_net_leveraged_tp = fo_net_unleveraged_tp * leverage;
    fo_net_leveraged_sl = fo_net_unleveraged_sl * leverage;
    
    % Kelly Position Sizing for Liquidity Sweep. Unvalidated rule-based setup: no edge assumed
    % (p_win = 50%) and a quarter of the normal risk budget, same as the micro-scalp.
    fo_p_win = 0.50;
    [fo_kelly_f, fo_margin_full, fo_margin_half, fo_margin_quarter] = size_setup( ...
        fo_p_win, fo_rr, abs(fo_sl_pct) / 100, capital, leverage, max_risk_pct, 0.25);

    fo_notional_full = fo_margin_full * leverage;
    fo_notional_half = fo_margin_half * leverage;
    fo_notional_quarter = fo_margin_quarter * leverage;
    
    fo_btc_size_full = fo_notional_full / fakeout_entry;
    fo_btc_size_half = fo_notional_half / fakeout_entry;
    fo_btc_size_quarter = fo_notional_quarter / fakeout_entry;
end

% =========================================================================
% Print Trade Card
% =========================================================================
fprintf('\n');
card_buf = {};
card_buf{end+1} = '========================================================================';
card_buf{end+1} = sprintf('  TRADE SIGNAL CARD — %s', signal_date);
card_buf{end+1} = '========================================================================';
card_buf{end+1} = sprintf('  Raw Model Consensus: %s', dir_line);
card_buf{end+1} = sprintf('  Confidence:          %.1f%% (%s = %.3f, Threshold = %.3f%s)', ...
    confidence * 100, conf_name, confidence, threshold, ternary(regime_off, ': unreachable, this regime is switched off', ''));
if isfield(signal, 'regime_no_edge') && signal.regime_no_edge
    card_buf{end+1} = '  Regime Note:         this regime showed no edge on its training years (best threshold right < 52%), it trades anyway';
end
if has_tfm && fwd_vol > 0
    card_buf{end+1} = sprintf('  Regime:              %s | 21d Fwd Vol: %.1f%% (%s)', regime_str, fwd_vol, vol_trend);
else
    card_buf{end+1} = sprintf('  Regime:              %s', regime_str);
end
card_buf{end+1} = sprintf('  Model Agreement:     %d/%d active models agree (%.1f%%)', ...
    num_agree, num_active, num_agree / max(num_active, 1) * 100);
if isfield(signal, 'analog_n_days') && isfinite(signal.analog_n_days)
    card_buf{end+1} = sprintf('  Daily Analogs:       %d analogs from only %d distinct days in %d months; %.0f%% of their weight ends up', ...
        signal.analog_n, signal.analog_n_days, signal.analog_n_months, 100 * signal.analog_up_weight);
end
if ~isempty(tuned)
    card_buf{end+1} = tuned_card_line(tuned, regime, conf_check_on);
end
card_buf{end+1} = '';
card_buf{end+1} = sprintf('  ACTIONABLE ADVICE:   %s %s', actionable_recommendation, actionable_icon);
if ~strcmp(actionable_recommendation, dir_str) || ~isempty(actionable_reason)
    card_buf{end+1} = sprintf('  Advice Reason:       %s', actionable_reason);
end
card_buf{end+1} = '';
card_buf{end+1} = sprintf('  Entry Price:     %s  (current close)', format_usd(entry_price));
if direction ~= 0
    card_buf{end+1} = sprintf('  Take-Profit:     %s  (%+.1f%% asset, %+.1f%% leveraged)%s', ...
        format_usd(tp_price), tp_pct, leveraged_tp, tp_tag);
    card_buf{end+1} = sprintf('  Stop-Loss:       %s  (%+.1f%% asset, %+.1f%% leveraged)', ...
        format_usd(sl_price), sl_pct, leveraged_sl);
    if tp_capped
        card_buf{end+1} = sprintf('  Risk:Reward:     1 : %.2f at the capped take-profit  (gate judged on the fan: 1 : %.2f)', rr_trade, rr_ratio);
    else
        card_buf{end+1} = sprintf('  Risk:Reward:     1 : %.2f', rr_ratio);
    end
    
    card_buf{end+1} = '';
    card_buf{end+1} = sprintf('  FUNDING DISCOUNT ANALYSIS (%d-Day Horizon at %.4f%% daily):', forecast_len, daily_funding);
    card_buf{end+1} = sprintf('  Accumulated Funding:  %+.2f%% asset (%+.2f%% leveraged at %dx)', ...
        ternary(direction == 1, -funding_acc_pct, funding_acc_pct), ...
        ternary(direction == 1, -funding_acc_pct * leverage, funding_acc_pct * leverage), leverage);
    card_buf{end+1} = sprintf('  Net Take-Profit PnL:  %+.1f%% leveraged (Funding Discounted)', net_leveraged_tp);
    card_buf{end+1} = sprintf('  Net Stop-Loss PnL:    %+.1f%% leveraged (Funding Discounted)', net_leveraged_sl);
    
    card_buf{end+1} = '';
    card_buf{end+1} = sprintf('  POSITION SIZE (%% of your capital; Settings: %g%% per trade, %g%% for crypto):', margin_pct, crypto_margin_pct);
    card_buf{end+1} = sprintf('  - Margin:            %.1f%% of capital  (notional %.1f%% at %dx)', pos_margin_pct, pos_notional_pct, leverage);
    if ~isempty(pos_trend_label)
        card_buf{end+1} = sprintf('  - Trend sizing:      %s  (base %.1f%% -> %.1f%% of capital)', pos_trend_label, pos_margin_base_pct, pos_margin_pct);
    end
    card_buf{end+1} = sprintf('  - At the Stop-Loss:  %+.1f%% of capital  |  At the Take-Profit: %+.1f%% of capital', ...
        pos_loss_at_sl_pct, pos_gain_at_tp_pct);
    card_buf{end+1} = sprintf('  KELLY REFERENCE (margin as %% of capital | p_win = %.1f%% [%s]%s):', ...
        p_win * 100, strrep(p_win_source, '_', ' '), ternary(edge_proven, '', ', edge unproven: probe size'));
    if kelly_f > 0
        card_buf{end+1} = sprintf('  - Quarter Kelly %.1f%% | Half Kelly %.1f%% | Full Kelly %.1f%%', ...
            kelly_quarter * 100, kelly_half * 100, kelly_full * 100);
    else
        card_buf{end+1} = '  - No Kelly size: payoff ratio or win probability too low.';
    end
    
    card_buf{end+1} = '';
    card_buf{end+1} = sprintf('  Liquidation:     %s  (%+.1f%% from entry, at %dx leverage with %.1f%% MMR)', ...
        format_usd(liq_price), liq_dist_pct, leverage, mmr * 100);
else
    card_buf{end+1} = '  Take-Profit:     N/A (no trade)';
    card_buf{end+1} = '  Stop-Loss:       N/A (no trade)';
    card_buf{end+1} = '  Risk:Reward:     N/A';
    card_buf{end+1} = '  Liquidation:     N/A';
end
card_buf{end+1} = '';
if has_tfm
    card_buf{end+1} = sprintf('  Expected Move (Blended 70/30): %+.2f%% asset (%+.2f%% leveraged) over %d days', ...
        blended_return_pct, blended_return_pct * leverage, forecast_len);
    card_buf{end+1} = sprintf('    • OmniKNN Consensus:         %+.2f%%', mean_pct);
    card_buf{end+1} = sprintf('    • TimesFM Forecast:          %+.2f%% (%s)', tfm_return_pct, tfm_direction);
else
    card_buf{end+1} = sprintf('  Expected Move:   %+.1f%% asset (%+.1f%% leveraged) over %d days', ...
        mean_pct, leveraged_mean, forecast_len);
end
card_buf{end+1} = sprintf('  Forecast Range:  %s (P5) -> %s (P95)%s', format_usd_int(p5_end), format_usd_int(p95_end), range_tag);
card_buf{end+1} = '';

if direction ~= 0
    card_buf{end+1} = '========================================================================';
    card_buf{end+1} = '  LEVERAGE RISK ANALYSIS (Range: 2x - 7x)';
    card_buf{end+1} = '========================================================================';
    card_buf{end+1} = '  Multiplier  Leveraged TP  Leveraged SL  Liquidation Price  Liq Dist  SL Cushion  Risk Assessment';
    card_buf{end+1} = '  ----------  ------------  ------------  -----------------  --------  ----------  ---------------';
    for lev = [2, 3, 4, 5, 6, 7]
        if direction == 1
            lev_liq = entry_price * (1 - 1/lev) / (1 - mmr);
            lev_tp = tp_pct * lev;
            lev_sl = sl_pct * lev;
            lev_hazard = (sl_price <= lev_liq);
            lev_dist_pct = (lev_liq - entry_price) / entry_price * 100;
            lev_cushion_pct = (sl_price - lev_liq) / entry_price * 100;
        else
            lev_liq = entry_price * (1 + 1/lev) / (1 + mmr);
            lev_tp = -tp_pct * lev;
            lev_sl = -sl_pct * lev;
            lev_hazard = (sl_price >= lev_liq);
            lev_dist_pct = (lev_liq - entry_price) / entry_price * 100;
            lev_cushion_pct = (lev_liq - sl_price) / entry_price * 100;
        end
        
        dist_str = sprintf('%+6.1f%%', lev_dist_pct);
        cushion_str = sprintf('%+6.1f%%', lev_cushion_pct);
        
        if lev_hazard
            risk_label = '💀 LIQ HAZARD (Liquidates before SL!)';
        elseif lev_cushion_pct < 2.0
            risk_label = '⚠️ TIGHT CUSHION (<2% SL to Liq)';
        elseif abs(lev_sl) > 50.0
            risk_label = sprintf('⚠️ HIGH DRAWDOWN (%.0f%% loss)', abs(lev_sl));
        else
            risk_label = '✅ SAFE';
        end
        
        active_tag = '';
        if lev == leverage
            active_tag = ' (Active)';
        end
        
        lev_str = sprintf('%dx', lev);
        card_buf{end+1} = sprintf('     %-10s    %+9.1f%%    %9.1f%%     %17s    %8s  %10s  %s%s', ...
            lev_str, lev_tp, lev_sl, format_usd(lev_liq), dist_str, cushion_str, risk_label, active_tag);
    end
    card_buf{end+1} = '========================================================================';
    card_buf{end+1} = '  🎯 LEVERAGE & RISK MANAGEMENT ADVISORY:';
    card_buf{end+1} = sprintf('     Trade Stop-Loss:       %s  (%+.1f%% asset move)', ...
        format_usd(sl_price), ternary(direction == 1, sl_pct, -sl_pct));
    card_buf{end+1} = sprintf('     Maximum Safe Leverage: %dx  (At >%dx leverage, liquidation occurs BEFORE Stop-Loss!)', ...
        max_safe_lev, max_safe_lev);
    if leverage_auto_reduced
        card_buf{end+1} = sprintf('     Leverage Used:         %dx  (auto-reduced from %dx: at %dx the liquidation price lies before the Stop-Loss)', ...
            leverage, leverage_requested, leverage_requested);
    end
    
    if max_safe_lev < leverage
        card_buf{end+1} = sprintf('     🚨 HAZARD ALERT:       Active leverage (%dx) exceeds max safe leverage (%dx)!', ...
            leverage, max_safe_lev);
        card_buf{end+1} = sprintf('                            Downgrade leverage to ≤%dx to ensure Stop-Loss protection.', ...
            max_safe_lev);
    elseif max_safe_lev <= 3
        card_buf{end+1} = sprintf('     Recommended Leverage:  %dx  (Wide volatility stop restricts viable leverage to %dx)', ...
            max_safe_lev, max_safe_lev);
    else
        rec_lev_high = min(5, max_safe_lev);
        card_buf{end+1} = sprintf('     Recommended Leverage:  2x - %dx  (Maintains safe liquidation buffer & capital protection)', ...
            rec_lev_high);
    end
    card_buf{end+1} = '========================================================================';
    card_buf{end+1} = '';
end

if has_tfm
    card_buf{end+1} = '========================================================================';
    card_buf{end+1} = '  TIMESFM & VOLATILITY VALIDATION (70/30 Hybrid)';
    card_buf{end+1} = '========================================================================';
    card_buf{end+1} = sprintf('  TimesFM 21-Day Forecast:        %+.2f%% (%s)', tfm_return_pct, tfm_direction);
    if fwd_vol > 0
        card_buf{end+1} = sprintf('  Forward Realized Volatility:    %.1f%% annualized (Trend: %s)', fwd_vol, vol_trend);
    end
    card_buf{end+1} = sprintf('  Consensus Agreement:            %s', tfm_agreement);
    card_buf{end+1} = sprintf('  70/30 Blended Return:           %+.2f%%', blended_return_pct);
    card_buf{end+1} = sprintf('  Conviction Multiplier:          %.2fx', tfm_conf_mult);
    if filter_contrarian_short
        card_buf{end+1} = '  Contrarian Trap Flag:           SET (information only: back-tested, it does not improve short accuracy)';
    end
    card_buf{end+1} = '========================================================================';
    card_buf{end+1} = '';
end

% Timescale KNNs (future_forecast_knn.m -> multiscale_knn.m / stride_knn.m): their readings, their role this run (the fan is their average when
% range_source is 'timescales') and their agreement (the agreement gate above uses it).
if isfield(signal, 'multiscale') && isstruct(signal.multiscale)
    ms = signal.multiscale;
    if isfield(signal, 'range_source') && strcmp(signal.range_source, 'timescales')
        ms_role = 'part of the fan average';
    else
        ms_role = 'information only';
    end
    if isfield(ms, 'weekly') && ms.weekly.available
        card_buf{end+1} = sprintf('  Weekly KNN:              %+.1f%% mean / %+.1f%% median, %.0f%% of %d analogs up (%s)', ...
            ms.weekly.ret_mean_pct, ms.weekly.ret_median_pct, ms.weekly.analogs_up_pct, ms.weekly.K, ms_role); %#ok<SAGROW>
    end
    ms_parts = {};
    for ms_k = 2:6
        ms_f = sprintf('s%d', ms_k);
        if isfield(ms, ms_f) && ms.(ms_f).available
            ms_parts{end+1} = sprintf('%d-bar %+.1f%%', ms_k, ms.(ms_f).ret_mean_pct); %#ok<SAGROW>
        end
    end
    if ~isempty(ms_parts)
        card_buf{end+1} = sprintf('  2-6 bar KNNs (means):    %s (%s)', strjoin(ms_parts, ', '), ms_role); %#ok<SAGROW>
    end
    if isfield(ms, 'agreement')
        ag = ms.agreement;
        ag_txt = '';
        if ag.all_agree, ag_txt = ', all agree'; end
        if tuned_has(tuned, 'min_agree')
            ag_use = sprintf('tuned gate: a LONG needs %d of 7 up, a SHORT %d of 7 down', tuned.params.min_agree, tuned.params.min_agree);
        elseif read_gate_setting()
            ag_use = 'gate on: a LONG / SHORT needs all 7';
        else
            ag_use = 'information only: the agreement gate is off';
        end
        card_buf{end+1} = sprintf('  Timescale agreement:     %d up, %d down of %d KNNs%s (%s)', ag.n_up, ag.n_down, ag.n_voices, ag_txt, ag_use); %#ok<SAGROW>
    end
end
card_buf{end+1} = sprintf('  STATUS:          %s', status);
card_buf{end+1} = sprintf('  HORIZON:         Exit by %s if neither TP nor SL is hit', exit_date);
card_buf{end+1} = '========================================================================';

card_text_str = strjoin(card_buf, sprintf('\n'));

% Print to console
fprintf('\n%s\n\n', card_text_str);

% Save card text to file
card_file_path = fullfile('data', 'last_card_text.txt');
fid_card = fopen(card_file_path, 'w', 'native', 'UTF-8');
if fid_card ~= -1
    fprintf(fid_card, '%s', card_text_str);
    fclose(fid_card);
end
signal.card_text = card_text_str;

if direction == 0
    fprintf('========================================================================\n');
    fprintf('  💡 OPTIONAL RANGE-BOUND MICRO-SCALP SETUP\n');
    fprintf('  (For active traders wishing to trade the range despite ABSTAIN status)\n');
    fprintf('========================================================================\n');
    if has_tfm && filter_contrarian_short && tfm_veto_enabled && scalp_direction == -1
        fprintf('  Scalp Direction: %s\n', scalp_dir_str);
        fprintf('  ⚠️ HAZARD WARNING: Contrarian Short Trap Detected!\n');
        fprintf('     OmniKNN endpoints lean negative, but TimesFM predicts upward continuation (%+.2f%%).\n', tfm_return_pct);
        fprintf('     Shorting this chop has an asymmetric risk of getting squeezed. Trade BLOCKED.\n');
    else
        fprintf('  Scalp Direction: %s\n', scalp_dir_str);
        fprintf('  Take-Profit:     %s  (%+.1f%% asset, %+.1f%% leveraged at %dx)\n', ...
            format_usd(scalp_tp), scalp_tp_pct, scalp_leveraged_tp, leverage);
        fprintf('  Stop-Loss:       %s  (%+.1f%% asset, %+.1f%% leveraged at %dx)\n', ...
            format_usd(scalp_sl), scalp_sl_pct, scalp_leveraged_sl, leverage);
        fprintf('  Risk:Reward:     1 : %.2f\n', scalp_rr);
        fprintf('  Liquidation:     %s  (estimated at %dx leverage)\n', format_usd(scalp_liq_price), leverage);
        
        % Funding discounting metrics
        fprintf('\n  FUNDING DISCOUNT ANALYSIS (%d-Day Horizon at %.4f%% daily):\n', forecast_len, daily_funding);
        fprintf('  Accumulated Funding:  %+.2f%% asset (%+.2f%% leveraged at %dx)\n', ...
            ternary(scalp_direction == 1, -funding_acc_pct, funding_acc_pct), ...
            ternary(scalp_direction == 1, -funding_acc_pct * leverage, funding_acc_pct * leverage), leverage);
        fprintf('  Net Take-Profit PnL:  %+.1f%% leveraged (Funding Discounted)\n', scalp_net_leveraged_tp);
        fprintf('  Net Stop-Loss PnL:    %+.1f%% leveraged (Funding Discounted)\n', scalp_net_leveraged_sl);
        
        % Kelly Sizing recommendations
        fprintf('\n  KELLY CRITERION POSITION SIZING (Capital = %s | p_win = %.1f%%, unvalidated probe size):\n', format_usd(capital), scalp_p_win * 100);
        if scalp_kelly_f > 0
            fprintf('  - Quarter Kelly (25%%): Margin: %-11s | Notional: %-11s | Size: %.4f %s\n', ...
                format_usd(scalp_margin_quarter), format_usd(scalp_notional_quarter), scalp_btc_size_quarter, asset_name);
            fprintf('  - Half Kelly (50%%):    Margin: %-11s | Notional: %-11s | Size: %.4f %s\n', ...
                format_usd(scalp_margin_half), format_usd(scalp_notional_half), scalp_btc_size_half, asset_name);
            fprintf('  - Full Kelly (100%%):   Margin: %-11s | Notional: %-11s | Size: %.4f %s\n', ...
                format_usd(scalp_margin_full), format_usd(scalp_notional_full), scalp_btc_size_full, asset_name);
        else
            fprintf('  - No Kelly Sizing: Payoff ratio or win probability too low to justify position allocation.\n');
        end
        
        fprintf('\n  ⚠️  WARNING: In a sideways chop, tight stop-losses are highly vulnerable\n');
        fprintf('     to random noise hunt. Trade with reduced size and high caution!\n');
    end
    fprintf('========================================================================\n');
    fprintf('\n');
end

if strcmp(actionable_recommendation, 'ABSTAIN / SKIP')
    if v_sum > 0 % Raw LONG skipped
        fprintf('========================================================================\n');
        fprintf('  💡 OPTIONAL LIMIT-ENTRY DIP-BUYING SETUP (Buy-The-Dip)\n');
        fprintf('  (Designed to turn high drawdown risk into a premium Risk:Reward setup)\n');
        fprintf('========================================================================\n');
        fprintf('  Limit Entry:     %s  (P5 Forecast support / expected drop level)\n', format_usd(dip_entry));
        fprintf('  Take-Profit:     %s  (%+.1f%% asset, %+.1f%% leveraged at %dx)\n', ...
            format_usd(dip_tp), dip_tp_pct, dip_leveraged_tp, leverage);
        fprintf('  Stop-Loss:       %s  (%+.1f%% asset, %+.1f%% leveraged at %dx)\n', ...
            format_usd(dip_sl), dip_sl_pct, dip_leveraged_sl, leverage);
        fprintf('  Risk:Reward:     1 : %.2f  (Premium high-yield setup!)\n', dip_rr);
        fprintf('  Liquidation:     %s  (estimated at %dx leverage)\n', format_usd(dip_liq_price), leverage);
        
        % Funding discounting metrics
        fprintf('\n  FUNDING DISCOUNT ANALYSIS (%d-Day Horizon at %.4f%% daily):\n', forecast_len, daily_funding);
        fprintf('  Accumulated Funding:  %+.2f%% asset (%+.2f%% leveraged at %dx)\n', ...
            -funding_acc_pct, -funding_acc_pct * leverage, leverage);
        fprintf('  Net Take-Profit PnL:  %+.1f%% leveraged (Funding Discounted)\n', dip_net_leveraged_tp);
        fprintf('  Net Stop-Loss PnL:    %+.1f%% leveraged (Funding Discounted)\n', dip_net_leveraged_sl);
        
        % Kelly Sizing recommendations
        fprintf('\n  KELLY CRITERION POSITION SIZING (Capital = %s | p_win = %.1f%%):\n', format_usd(capital), dip_p_win * 100);
        if dip_kelly_f > 0
            fprintf('  - Quarter Kelly (25%%): Margin: %-11s | Notional: %-11s | Size: %.4f %s\n', ...
                format_usd(dip_margin_quarter), format_usd(dip_notional_quarter), dip_btc_size_quarter, asset_name);
            fprintf('  - Half Kelly (50%%):    Margin: %-11s | Notional: %-11s | Size: %.4f %s\n', ...
                format_usd(dip_margin_half), format_usd(dip_notional_half), dip_btc_size_half, asset_name);
            fprintf('  - Full Kelly (100%%):   Margin: %-11s | Notional: %-11s | Size: %.4f %s\n', ...
                format_usd(dip_margin_full), format_usd(dip_notional_full), dip_btc_size_full, asset_name);
        else
            fprintf('  - No Kelly Sizing: Payoff ratio or win probability too low to justify position allocation.\n');
        end
        fprintf('========================================================================\n');
        fprintf('\n');
        
    elseif v_sum < 0 % Raw SHORT skipped
        fprintf('========================================================================\n');
        fprintf('  💡 OPTIONAL LIMIT-ENTRY RALLY-SELLING SETUP (Short-The-Rally)\n');
        fprintf('  (Designed to turn high upside risk into a premium Risk:Reward setup)\n');
        fprintf('========================================================================\n');
        fprintf('  Limit Entry:     %s  (P95 Forecast resistance / expected spike level)\n', format_usd(dip_entry));
        fprintf('  Take-Profit:     %s  (%+.1f%% asset, %+.1f%% leveraged at %dx)\n', ...
            format_usd(dip_tp), dip_tp_pct, dip_leveraged_tp, leverage);
        fprintf('  Stop-Loss:       %s  (%+.1f%% asset, %+.1f%% leveraged at %dx)\n', ...
            format_usd(dip_sl), dip_sl_pct, dip_leveraged_sl, leverage);
        fprintf('  Risk:Reward:     1 : %.2f  (Premium high-yield setup!)\n', dip_rr);
        fprintf('  Liquidation:     %s  (estimated at %dx leverage)\n', format_usd(dip_liq_price), leverage);
        
        % Funding discounting metrics
        fprintf('\n  FUNDING DISCOUNT ANALYSIS (%d-Day Horizon at %.4f%% daily):\n', forecast_len, daily_funding);
        fprintf('  Accumulated Funding:  %+.2f%% asset (%+.2f%% leveraged at %dx)\n', ...
            funding_acc_pct, funding_acc_pct * leverage, leverage);
        fprintf('  Net Take-Profit PnL:  %+.1f%% leveraged (Funding Discounted)\n', dip_net_leveraged_tp);
        fprintf('  Net Stop-Loss PnL:    %+.1f%% leveraged (Funding Discounted)\n', dip_net_leveraged_sl);
        
        % Kelly Sizing recommendations
        fprintf('\n  KELLY CRITERION POSITION SIZING (Capital = %s | p_win = %.1f%%):\n', format_usd(capital), dip_p_win * 100);
        if dip_kelly_f > 0
            fprintf('  - Quarter Kelly (25%%): Margin: %-11s | Notional: %-11s | Size: %.4f %s\n', ...
                format_usd(dip_margin_quarter), format_usd(dip_notional_quarter), dip_btc_size_quarter, asset_name);
            fprintf('  - Half Kelly (50%%):    Margin: %-11s | Notional: %-11s | Size: %.4f %s\n', ...
                format_usd(dip_margin_half), format_usd(dip_notional_half), dip_btc_size_half, asset_name);
            fprintf('  - Full Kelly (100%%):   Margin: %-11s | Notional: %-11s | Size: %.4f %s\n', ...
                format_usd(dip_margin_full), format_usd(dip_notional_full), dip_btc_size_full, asset_name);
        else
            fprintf('  - No Kelly Sizing: Payoff ratio or win probability too low to justify position allocation.\n');
        end
        fprintf('========================================================================\n');
        fprintf('\n');
    end
end

if fakeout_active
    fprintf('========================================================================\n');
    fprintf('  💡 COMPLEMENTARY LIQUIDITY SWEEP & FAKEOUT ADVISOR (Side-Setup)\n');
    fprintf('  (Designed to catch highly profitable counter-trend wick deviations)\n');
    fprintf('========================================================================\n');
    fprintf('  Sweep Direction: %s %s\n', fakeout_dir, ternary(strcmp(fakeout_dir, 'LONG'), '▲', '▼'));
    fprintf('  Condition:       %s\n', fakeout_desc);
    fprintf('  Ideal Entry:     %s  (Sweep peak / wick boundary)\n', format_usd(fakeout_entry));
    fprintf('  Take-Profit:     %s  (Range mean target / 20-day SMA)\n', format_usd(fakeout_tp));
    fprintf('  Stop-Loss:       %s  (Deviation invalidation level)\n', format_usd(fakeout_sl));
    fprintf('  Risk:Reward:     1 : %.2f\n', fo_rr);
    fprintf('  Target PnL:      %+.1f%% asset (%+.1f%% leveraged at %dx)\n', ...
        fo_tp_pct_net, fo_leveraged_tp, leverage);
    fprintf('  Stop-Loss PnL:   %+.1f%% asset (%+.1f%% leveraged at %dx)\n', ...
        fo_sl_pct_net, fo_leveraged_sl, leverage);
    fprintf('  Liquidation:     %s  (estimated at %dx leverage)\n', format_usd(fo_liq_price), leverage);
    
    % Funding discounting metrics
    fprintf('\n  FUNDING DISCOUNT ANALYSIS (%d-Day Horizon at %.4f%% daily):\n', forecast_len, daily_funding);
    fprintf('  Accumulated Funding:  %+.2f%% asset (%+.2f%% leveraged at %dx)\n', ...
        ternary(strcmp(fakeout_dir, 'LONG'), -funding_acc_pct, funding_acc_pct), ...
        ternary(strcmp(fakeout_dir, 'LONG'), -funding_acc_pct * leverage, funding_acc_pct * leverage), leverage);
    fprintf('  Net Take-Profit PnL:  %+.1f%% leveraged (Funding Discounted)\n', fo_net_leveraged_tp);
    fprintf('  Net Stop-Loss PnL:    %+.1f%% leveraged (Funding Discounted)\n', fo_net_leveraged_sl);
    
    % Kelly Sizing recommendations
    fprintf('\n  KELLY CRITERION POSITION SIZING (Capital = %s | p_win = %.1f%%, unvalidated probe size):\n', format_usd(capital), fo_p_win * 100);
    if fo_kelly_f > 0
        fprintf('  - Quarter Kelly (25%%): Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
            format_usd(fo_margin_quarter), format_usd(fo_notional_quarter), fo_btc_size_quarter);
        fprintf('  - Half Kelly (50%%):    Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
            format_usd(fo_margin_half), format_usd(fo_notional_half), fo_btc_size_half);
        fprintf('  - Full Kelly (100%%):   Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
            format_usd(fo_margin_full), format_usd(fo_notional_full), fo_btc_size_full);
    else
        fprintf('  - No Kelly Sizing: Payoff ratio or win probability too low to justify position allocation.\n');
    end
    
    fprintf('\n  ⚠️  WARNING: Counter-trend scalps require razor-sharp execution.\n');
    fprintf('     Always use tight limit orders and a hard stop loss above the wick!\n');
    fprintf('========================================================================\n');
    fprintf('\n');
end

% =========================================================================
% Append to Trade Journal Text File
% =========================================================================
journal_file = fullfile('data', 'trade_journal.txt');

fid = fopen(journal_file, 'a', 'native', 'UTF-8');
fprintf(fid, '========================================================================\n');
fprintf(fid, '  TRADE SIGNAL JOURNAL ENTRY — %s\n', signal_date);
fprintf(fid, '========================================================================\n');
fprintf(fid, '  Raw Model Consensus: %s\n', dir_line);
fprintf(fid, '  Confidence:          %.1f%% (%s = %.3f, Threshold = %.3f)\n', ...
    confidence * 100, conf_name, confidence, threshold);
fprintf(fid, '  Regime:              %s\n', regime_str);
fprintf(fid, '  Model Agreement:     %d/%d active models agree (%.1f%%)\n', ...
    num_agree, num_active, num_agree / max(num_active, 1) * 100);
fprintf(fid, '\n');
fprintf(fid, '  ACTIONABLE ADVICE:   %s %s\n', actionable_recommendation, actionable_icon);
if ~strcmp(actionable_recommendation, dir_str)
    fprintf(fid, '  Advice Reason:       %s\n', actionable_reason);
end
fprintf(fid, '\n');
fprintf(fid, '  Entry Price:     %s  (current close)\n', format_usd(entry_price));
if direction ~= 0
    fprintf(fid, '  Take-Profit:     %s  (%+.1f%% asset, %+.1f%% leveraged)\n', ...
        format_usd(tp_price), tp_pct, leveraged_tp);
    fprintf(fid, '  Stop-Loss:       %s  (%+.1f%% asset, %+.1f%% leveraged)\n', ...
        format_usd(sl_price), sl_pct, leveraged_sl);
    if tp_capped
        fprintf(fid, '  Risk:Reward:     1 : %.2f at the capped take-profit  (gate judged on the fan: 1 : %.2f)\n', rr_trade, rr_ratio);
    else
        fprintf(fid, '  Risk:Reward:     1 : %.2f\n', rr_ratio);
    end
    
    % Print funding discounting metrics to journal
    fprintf(fid, '\n  FUNDING DISCOUNT ANALYSIS (%d-Day Horizon at %.4f%% daily):\n', forecast_len, daily_funding);
    fprintf(fid, '  Accumulated Funding:  %+.2f%% asset (%+.2f%% leveraged at %dx)\n', ...
        ternary(direction == 1, -funding_acc_pct, funding_acc_pct), ...
        ternary(direction == 1, -funding_acc_pct * leverage, funding_acc_pct * leverage), leverage);
    fprintf(fid, '  Net Take-Profit PnL:  %+.1f%% leveraged (Funding Discounted)\n', net_leveraged_tp);
    fprintf(fid, '  Net Stop-Loss PnL:    %+.1f%% leveraged (Funding Discounted)\n', net_leveraged_sl);
    
    % Print Kelly Sizing recommendations to journal
    fprintf(fid, '\n  KELLY CRITERION POSITION SIZING (Capital = %s):\n', format_usd(capital));
    if kelly_f > 0
        fprintf(fid, '  - Quarter Kelly (25%%): Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
            format_usd(margin_quarter), format_usd(notional_quarter), btc_size_quarter);
        fprintf(fid, '  - Half Kelly (50%%):    Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
            format_usd(margin_half), format_usd(notional_half), btc_size_half);
        fprintf(fid, '  - Full Kelly (100%%):   Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
            format_usd(margin_full), format_usd(notional_full), btc_size_full);
    else
        fprintf(fid, '  - No Kelly Sizing: Payoff ratio or win probability too low to justify position allocation.\n');
    end
    
    fprintf(fid, '\n  Liquidation:     %s  (%+.1f%% from entry, at %dx leverage with %.1f%% MMR)\n', ...
        format_usd(liq_price), liq_dist_pct, leverage, mmr * 100);
else
    fprintf(fid, '  Take-Profit:     N/A (no trade)\n');
    fprintf(fid, '  Stop-Loss:       N/A (no trade)\n');
    fprintf(fid, '  Risk:Reward:     N/A\n');
    fprintf(fid, '  Liquidation:     N/A\n');
end
fprintf(fid, '\n');
fprintf(fid, '  Expected Move:   %+.1f%% asset (%+.1f%% leveraged) over %d days\n', ...
    mean_pct, leveraged_mean, forecast_len);
fprintf(fid, '  Forecast Range:  %s (P5) -> %s (P95)%s\n', format_usd_int(p5_end), format_usd_int(p95_end), range_tag);
fprintf(fid, '  STATUS:          %s\n', status);

if direction ~= 0
    fprintf(fid, '========================================================================\n');
    fprintf(fid, '  LEVERAGE RISK ANALYSIS (Range: 2x - 7x)\n');
    fprintf(fid, '========================================================================\n');
    fprintf(fid, '  Multiplier  Leveraged TP  Leveraged SL  Liquidation Price  Liq Dist  SL Cushion  Risk Assessment\n');
    fprintf(fid, '  ----------  ------------  ------------  -----------------  --------  ----------  ---------------\n');
    for lev = [2, 3, 4, 5, 6, 7]
        if direction == 1
            lev_liq = entry_price * (1 - 1/lev) / (1 - mmr);
            lev_tp = tp_pct * lev;
            lev_sl = sl_pct * lev;
            lev_hazard = (sl_price <= lev_liq);
            lev_dist_pct = (lev_liq - entry_price) / entry_price * 100;
            lev_cushion_pct = (sl_price - lev_liq) / entry_price * 100;
        else
            lev_liq = entry_price * (1 + 1/lev) / (1 + mmr);
            lev_tp = -tp_pct * lev;
            lev_sl = -sl_pct * lev;
            lev_hazard = (sl_price >= lev_liq);
            lev_dist_pct = (lev_liq - entry_price) / entry_price * 100;
            lev_cushion_pct = (lev_liq - sl_price) / entry_price * 100;
        end
        
        dist_str = sprintf('%+6.1f%%', lev_dist_pct);
        cushion_str = sprintf('%+6.1f%%', lev_cushion_pct);
        
        if lev_hazard
            risk_label = '💀 LIQ HAZARD (Liquidates before SL!)';
        elseif lev_cushion_pct < 2.0
            risk_label = '⚠️ TIGHT CUSHION (<2% SL to Liq)';
        elseif abs(lev_sl) > 50.0
            risk_label = sprintf('⚠️ HIGH DRAWDOWN (%.0f%% loss)', abs(lev_sl));
        else
            risk_label = '✅ SAFE';
        end
        
        active_tag = '';
        if lev == leverage
            active_tag = ' (Active)';
        end
        
        lev_str = sprintf('%dx', lev);
        fprintf(fid, '     %-10s    %+9.1f%%    %9.1f%%     %17s    %8s  %10s  %s%s\n', ...
            lev_str, lev_tp, lev_sl, format_usd(lev_liq), dist_str, cushion_str, risk_label, active_tag);
    end
    fprintf(fid, '========================================================================\n');
    fprintf(fid, '  🎯 LEVERAGE & RISK MANAGEMENT ADVISORY:\n');
    fprintf(fid, '     Trade Stop-Loss:       %s  (%+.1f%% asset move)\n', ...
        format_usd(sl_price), ternary(direction == 1, sl_pct, -sl_pct));
    fprintf(fid, '     Maximum Safe Leverage: %dx  (At >%dx leverage, liquidation occurs BEFORE Stop-Loss!)\n', ...
        max_safe_lev, max_safe_lev);
    if leverage_auto_reduced
        fprintf(fid, '     Leverage Used:         %dx  (auto-reduced from %dx: at %dx the liquidation price lies before the Stop-Loss)\n', ...
            leverage, leverage_requested, leverage_requested);
    end
    
    if max_safe_lev < leverage
        fprintf(fid, '     🚨 HAZARD ALERT:       Active leverage (%dx) exceeds max safe leverage (%dx)!\n', ...
            leverage, max_safe_lev);
        fprintf(fid, '                            Downgrade leverage to ≤%dx to ensure Stop-Loss protection.\n', ...
            max_safe_lev);
    elseif max_safe_lev <= 3
        fprintf(fid, '     Recommended Leverage:  %dx  (Wide volatility stop restricts viable leverage to %dx)\n', ...
            max_safe_lev, max_safe_lev);
    else
        rec_lev_high = min(5, max_safe_lev);
        fprintf(fid, '     Recommended Leverage:  2x - %dx  (Maintains safe liquidation buffer & capital protection)\n', ...
            rec_lev_high);
    end
    fprintf(fid, '========================================================================\n');
end

if direction == 0
    fprintf(fid, '========================================================================\n');
    fprintf(fid, '  💡 OPTIONAL RANGE-BOUND MICRO-SCALP SETUP\n');
    fprintf(fid, '  (For active traders wishing to trade the range despite ABSTAIN status)\n');
    fprintf(fid, '========================================================================\n');
    fprintf(fid, '  Scalp Direction: %s\n', scalp_dir_str);
    fprintf(fid, '  Take-Profit:     %s  (%+.1f%% asset, %+.1f%% leveraged at %dx)\n', ...
        format_usd(scalp_tp), scalp_tp_pct, scalp_leveraged_tp, leverage);
    fprintf(fid, '  Stop-Loss:       %s  (%+.1f%% asset, %+.1f%% leveraged at %dx)\n', ...
        format_usd(scalp_sl), scalp_sl_pct, scalp_leveraged_sl, leverage);
    fprintf(fid, '  Risk:Reward:     1 : %.2f\n', scalp_rr);
    fprintf(fid, '  Liquidation:     %s  (estimated at %dx leverage)\n', format_usd(scalp_liq_price), leverage);
    
    % Funding discounting metrics to journal
    fprintf(fid, '\n  FUNDING DISCOUNT ANALYSIS (%d-Day Horizon at %.4f%% daily):\n', forecast_len, daily_funding);
    fprintf(fid, '  Accumulated Funding:  %+.2f%% asset (%+.2f%% leveraged at %dx)\n', ...
        ternary(scalp_direction == 1, -funding_acc_pct, funding_acc_pct), ...
        ternary(scalp_direction == 1, -funding_acc_pct * leverage, funding_acc_pct * leverage), leverage);
    fprintf(fid, '  Net Take-Profit PnL:  %+.1f%% leveraged (Funding Discounted)\n', scalp_net_leveraged_tp);
    fprintf(fid, '  Net Stop-Loss PnL:    %+.1f%% leveraged (Funding Discounted)\n', scalp_net_leveraged_sl);
    
    % Kelly Sizing recommendations to journal
    fprintf(fid, '\n  KELLY CRITERION POSITION SIZING (Capital = %s | p_win = %.1f%%, unvalidated probe size):\n', format_usd(capital), scalp_p_win * 100);
    if scalp_kelly_f > 0
        fprintf(fid, '  - Quarter Kelly (25%%): Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
            format_usd(scalp_margin_quarter), format_usd(scalp_notional_quarter), scalp_btc_size_quarter);
        fprintf(fid, '  - Half Kelly (50%%):    Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
            format_usd(scalp_margin_half), format_usd(scalp_notional_half), scalp_btc_size_half);
        fprintf(fid, '  - Full Kelly (100%%):   Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
            format_usd(scalp_margin_full), format_usd(scalp_notional_full), scalp_btc_size_full);
    else
        fprintf(fid, '  - No Kelly Sizing: Payoff ratio or win probability too low to justify position allocation.\n');
    end
    
    fprintf(fid, '\n  ⚠️  WARNING: In a sideways chop, tight stop-losses are highly vulnerable\n');
    fprintf(fid, '     to random noise hunt. Trade with reduced size and high caution!\n');
    fprintf(fid, '========================================================================\n');
end

if strcmp(actionable_recommendation, 'ABSTAIN / SKIP')
    if v_sum > 0 % Raw LONG skipped
        fprintf(fid, '\n');
        fprintf(fid, '========================================================================\n');
        fprintf(fid, '  💡 OPTIONAL LIMIT-ENTRY DIP-BUYING SETUP (Buy-The-Dip)\n');
        fprintf(fid, '========================================================================\n');
        fprintf(fid, '  Limit Entry:     %s  (P5 Forecast support / expected drop level)\n', format_usd(dip_entry));
        fprintf(fid, '  Take-Profit:     %s  (%+.1f%% asset, %+.1f%% leveraged at %dx)\n', ...
            format_usd(dip_tp), dip_tp_pct, dip_leveraged_tp, leverage);
        fprintf(fid, '  Stop-Loss:       %s  (%+.1f%% asset, %+.1f%% leveraged at %dx)\n', ...
            format_usd(dip_sl), dip_sl_pct, dip_leveraged_sl, leverage);
        fprintf(fid, '  Risk:Reward:     1 : %.2f  (Premium high-yield setup!)\n', dip_rr);
        fprintf(fid, '  Liquidation:     %s  (estimated at %dx leverage)\n', format_usd(dip_liq_price), leverage);
        
        % Funding discounting metrics to journal
        fprintf(fid, '\n  FUNDING DISCOUNT ANALYSIS (%d-Day Horizon at %.4f%% daily):\n', forecast_len, daily_funding);
        fprintf(fid, '  Accumulated Funding:  %+.2f%% asset (%+.2f%% leveraged at %dx)\n', ...
            -funding_acc_pct, -funding_acc_pct * leverage, leverage);
        fprintf(fid, '  Net Take-Profit PnL:  %+.1f%% leveraged (Funding Discounted)\n', dip_net_leveraged_tp);
        fprintf(fid, '  Net Stop-Loss PnL:    %+.1f%% leveraged (Funding Discounted)\n', dip_net_leveraged_sl);
        
        % Kelly Sizing recommendations to journal
        fprintf(fid, '\n  KELLY CRITERION POSITION SIZING (Capital = %s | p_win = %.1f%%):\n', format_usd(capital), dip_p_win * 100);
        if dip_kelly_f > 0
            fprintf(fid, '  - Quarter Kelly (25%%): Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
                format_usd(dip_margin_quarter), format_usd(dip_notional_quarter), dip_btc_size_quarter);
            fprintf(fid, '  - Half Kelly (50%%):    Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
                format_usd(dip_margin_half), format_usd(dip_notional_half), dip_btc_size_half);
            fprintf(fid, '  - Full Kelly (100%%):   Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
                format_usd(dip_margin_full), format_usd(dip_notional_full), dip_btc_size_full);
        else
            fprintf(fid, '  - No Kelly Sizing: Payoff ratio or win probability too low to justify position allocation.\n');
        end
        fprintf(fid, '========================================================================\n');
        
    elseif v_sum < 0 % Raw SHORT skipped
        fprintf(fid, '\n');
        fprintf(fid, '========================================================================\n');
        fprintf(fid, '  💡 OPTIONAL LIMIT-ENTRY RALLY-SELLING SETUP (Short-The-Rally)\n');
        fprintf(fid, '========================================================================\n');
        fprintf(fid, '  Limit Entry:     %s  (P95 Forecast resistance / expected spike level)\n', format_usd(dip_entry));
        fprintf(fid, '  Take-Profit:     %s  (%+.1f%% asset, %+.1f%% leveraged at %dx)\n', ...
            format_usd(dip_tp), dip_tp_pct, dip_leveraged_tp, leverage);
        fprintf(fid, '  Stop-Loss:       %s  (%+.1f%% asset, %+.1f%% leveraged at %dx)\n', ...
            format_usd(dip_sl), dip_sl_pct, dip_leveraged_sl, leverage);
        fprintf(fid, '  Risk:Reward:     1 : %.2f  (Premium high-yield setup!)\n', dip_rr);
        fprintf(fid, '  Liquidation:     %s  (estimated at %dx leverage)\n', format_usd(dip_liq_price), leverage);
        
        % Funding discounting metrics to journal
        fprintf(fid, '\n  FUNDING DISCOUNT ANALYSIS (%d-Day Horizon at %.4f%% daily):\n', forecast_len, daily_funding);
        fprintf(fid, '  Accumulated Funding:  %+.2f%% asset (%+.2f%% leveraged at %dx)\n', ...
            funding_acc_pct, funding_acc_pct * leverage, leverage);
        fprintf(fid, '  Net Take-Profit PnL:  %+.1f%% leveraged (Funding Discounted)\n', dip_net_leveraged_tp);
        fprintf(fid, '  Net Stop-Loss PnL:    %+.1f%% leveraged (Funding Discounted)\n', dip_net_leveraged_sl);
        
        % Kelly Sizing recommendations to journal
        fprintf(fid, '\n  KELLY CRITERION POSITION SIZING (Capital = %s | p_win = %.1f%%):\n', format_usd(capital), dip_p_win * 100);
        if dip_kelly_f > 0
            fprintf(fid, '  - Quarter Kelly (25%%): Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
                format_usd(dip_margin_quarter), format_usd(dip_notional_quarter), dip_btc_size_quarter);
            fprintf(fid, '  - Half Kelly (50%%):    Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
                format_usd(dip_margin_half), format_usd(dip_notional_half), dip_btc_size_half);
            fprintf(fid, '  - Full Kelly (100%%):   Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
                format_usd(dip_margin_full), format_usd(dip_notional_full), dip_btc_size_full);
        else
            fprintf(fid, '  - No Kelly Sizing: Payoff ratio or win probability too low to justify position allocation.\n');
        end
        fprintf(fid, '========================================================================\n');
    end
end

if fakeout_active
    fprintf(fid, '========================================================================\n');
    fprintf(fid, '  💡 COMPLEMENTARY LIQUIDITY SWEEP & FAKEOUT ADVISOR (Side-Setup)\n');
    fprintf(fid, '========================================================================\n');
    fprintf(fid, '  Sweep Direction: %s %s\n', fakeout_dir, ternary(strcmp(fakeout_dir, 'LONG'), '▲', '▼'));
    fprintf(fid, '  Condition:       %s\n', fakeout_desc);
    fprintf(fid, '  Ideal Entry:     %s  (Sweep peak / wick boundary)\n', format_usd(fakeout_entry));
    fprintf(fid, '  Take-Profit:     %s  (Range mean target / 20-day SMA)\n', format_usd(fakeout_tp));
    fprintf(fid, '  Stop-Loss:       %s  (Deviation invalidation level)\n', format_usd(fakeout_sl));
    fprintf(fid, '  Risk:Reward:     1 : %.2f\n', fo_rr);
    fprintf(fid, '  Target PnL:      %+.1f%% asset (%+.1f%% leveraged at %dx)\n', ...
        fo_tp_pct_net, fo_leveraged_tp, leverage);
    fprintf(fid, '  Stop-Loss PnL:   %+.1f%% asset (%+.1f%% leveraged at %dx)\n', ...
        fo_sl_pct_net, fo_leveraged_sl, leverage);
    fprintf(fid, '  Liquidation:     %s  (estimated at %dx leverage)\n', format_usd(fo_liq_price), leverage);
    
    % Funding discounting metrics to journal
    fprintf(fid, '\n  FUNDING DISCOUNT ANALYSIS (%d-Day Horizon at %.4f%% daily):\n', forecast_len, daily_funding);
    fprintf(fid, '  Accumulated Funding:  %+.2f%% asset (%+.2f%% leveraged at %dx)\n', ...
        ternary(strcmp(fakeout_dir, 'LONG'), -funding_acc_pct, funding_acc_pct), ...
        ternary(strcmp(fakeout_dir, 'LONG'), -funding_acc_pct * leverage, funding_acc_pct * leverage), leverage);
    fprintf(fid, '  Net Take-Profit PnL:  %+.1f%% leveraged (Funding Discounted)\n', fo_net_leveraged_tp);
    fprintf(fid, '  Net Stop-Loss PnL:    %+.1f%% leveraged (Funding Discounted)\n', fo_net_leveraged_sl);
    
    % Kelly Sizing recommendations to journal
    fprintf(fid, '\n  KELLY CRITERION POSITION SIZING (Capital = %s | p_win = %.1f%%, unvalidated probe size):\n', format_usd(capital), fo_p_win * 100);
    if fo_kelly_f > 0
        fprintf(fid, '  - Quarter Kelly (25%%): Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
            format_usd(fo_margin_quarter), format_usd(fo_notional_quarter), fo_btc_size_quarter);
        fprintf(fid, '  - Half Kelly (50%%):    Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
            format_usd(fo_margin_half), format_usd(fo_notional_half), fo_btc_size_half);
        fprintf(fid, '  - Full Kelly (100%%):   Margin: %-11s | Notional: %-11s | Size: %.4f BTC\n', ...
            format_usd(fo_margin_full), format_usd(fo_notional_full), fo_btc_size_full);
    else
        fprintf(fid, '  - No Kelly Sizing: Payoff ratio or win probability too low to justify position allocation.\n');
    end
    fprintf(fid, '========================================================================\n');
end

fprintf(fid, '\n');
fprintf(fid, '  HORIZON:         Exit by %s\n', exit_date);
fprintf(fid, '========================================================================\n\n\n');
fclose(fid);
fprintf('Signal appended to %s\n', journal_file);

% =========================================================================
% Update & Save Signal Struct with sizing & funding metrics for App
% =========================================================================
signal.capital = capital;
signal.position_margin_pct = pos_margin_pct;                 % the card's position size: margin as % of capital
signal.position_notional_pct = pos_notional_pct;
signal.position_loss_at_sl_pct = pos_loss_at_sl_pct;         % % of capital at the stop-loss (negative)
signal.position_gain_at_tp_pct = pos_gain_at_tp_pct;         % % of capital at the take-profit
signal.position_is_crypto = is_crypto_asset;
signal.position_margin_base_pct = pos_margin_base_pct;       % the Settings margin before the trend multiplier
signal.position_trend_mult = pos_trend_mult;                 % 1.5 with the 200-day trend, 0.5 against it (Settings), 1 when off / unknown
signal.position_trend_side = pos_trend_side;                 % +1 close above its 200-day average, -1 below, 0 unknown
signal.position_trend_dist_pct = pos_trend_dist_pct;         % % distance of the last closed daily close from the 200-day average
signal.position_trend_label = pos_trend_label;
signal.margin_pct_setting = margin_pct;
signal.crypto_margin_pct_setting = crypto_margin_pct;
signal.leverage = leverage;                                   % leverage actually used (auto-reduced when the stop lies beyond liquidation)
signal.leverage_requested = leverage_requested;               % the configured default leverage
signal.leverage_auto_reduced = leverage_auto_reduced;
signal.max_safe_leverage = max_safe_lev;
signal.leverage_hazard = liq_hazard;
signal.risk_gate_hit = risk_gate_hit;
signal.min_risk_reward = min_rr_gate;
signal.recommended_leverage = min(5, max_safe_lev);
signal.daily_funding = daily_funding;
signal.mmr = mmr;
signal.liq_price = liq_price;
signal.liq_dist_pct = liq_dist_pct;
signal.sl_cushion_pct = sl_cushion_pct;
signal.kelly_f = kelly_f;
signal.p_win = p_win;
signal.p_win_source = p_win_source;
signal.edge_proven = edge_proven;
signal.kelly_full = kelly_full;
signal.kelly_half = kelly_half;
signal.kelly_quarter = kelly_quarter;
signal.margin_quarter = margin_quarter;
signal.notional_quarter = notional_quarter;
signal.btc_size_quarter = btc_size_quarter;
signal.margin_half = margin_half;
signal.notional_half = notional_half;
signal.btc_size_half = btc_size_half;
signal.margin_full = margin_full;
signal.notional_full = notional_full;
signal.btc_size_full = btc_size_full;
signal.net_unleveraged_tp = net_unleveraged_tp;
signal.net_unleveraged_sl = net_unleveraged_sl;
signal.net_leveraged_tp = net_leveraged_tp;
signal.net_leveraged_sl = net_leveraged_sl;
signal.funding_acc_pct = funding_acc_pct;
if contains(upper(actionable_recommendation), 'ABSTAIN') || contains(upper(actionable_recommendation), 'SKIP') || contains(upper(actionable_recommendation), 'NO TRADE') || contains(upper(actionable_recommendation), 'NO_TRADE')
    direction = 0;
end
signal.direction_final = direction;
signal.actionable_recommendation = actionable_recommendation;
signal.actionable_reason = actionable_reason;
signal.status_str = status;
signal.actionable_direction = direction;

if has_tfm
    signal.has_timesfm = true;
    signal.timesfm_forecast = tfm_fc;
    signal.timesfm_volatility = tfm_vol;
    signal.timesfm_validation = tfm_val;
    signal.blended_return_pct = blended_return_pct;
    signal.filter_contrarian_short = filter_contrarian_short;
end

% The levels the card, the risk gate and the journal must all use (Python reads these instead of re-deriving them)
signal.tp_price = tp_price;
signal.min_rr_gate = min_rr_gate;                           % the minimum risk:reward this card was judged by (1.0 in the averaged-fan mode)
signal.bracket_rule = ternary(fan_bracket, 'fan_p95_p5', 'median_p5');
signal.sl_price = sl_price;
signal.risk_reward = min(rr_ratio, 999);                     % the fan's reward:risk: what the R:R gate judges
signal.risk_reward_trade = min(rr_trade, 999);               % reward:risk of the exit actually used (capped take-profit)
signal.tp_capped = tp_capped;
signal.tuned_gates = tuned;                                   % per-asset tuned gates used for this card (empty = global settings)
signal.conf_check_on = conf_check_on;                        % false when the tuned gates switch the confidence check off in this regime
signal.tp_cap_pct = tp_cap_pct;
signal.tp_fan_price = tp_fan_price;                          % the uncapped fan take-profit (P95 LONG / P5 SHORT)

% Save optional setup details for tracking/UI if needed
signal.dip_direction = dip_direction;
signal.dip_entry = dip_entry;
signal.dip_tp = dip_tp;
signal.dip_sl = dip_sl;
signal.dip_rr = dip_rr;
signal.dip_liq_price = dip_liq_price;
signal.dip_net_leveraged_tp = dip_net_leveraged_tp;
signal.dip_net_leveraged_sl = dip_net_leveraged_sl;
signal.dip_kelly_f = dip_kelly_f;
signal.dip_margin_quarter = dip_margin_quarter;
signal.dip_btc_size_quarter = dip_btc_size_quarter;

signal.scalp_direction = scalp_direction;
signal.scalp_tp = scalp_tp;
signal.scalp_sl = scalp_sl;
signal.scalp_rr = scalp_rr;
signal.scalp_liq_price = scalp_liq_price;
signal.scalp_net_leveraged_tp = scalp_net_leveraged_tp;
signal.scalp_net_leveraged_sl = scalp_net_leveraged_sl;
signal.scalp_kelly_f = scalp_kelly_f;
signal.scalp_margin_quarter = scalp_margin_quarter;
signal.scalp_btc_size_quarter = scalp_btc_size_quarter;

signal.fo_active = fakeout_active;
signal.fo_dir = fakeout_dir;
signal.fo_entry = fakeout_entry;
signal.fo_tp = fakeout_tp;
signal.fo_sl = fakeout_sl;
signal.fo_rr = fo_rr;
signal.fo_liq_price = fo_liq_price;
signal.fo_net_leveraged_tp = fo_net_leveraged_tp;
signal.fo_net_leveraged_sl = fo_net_leveraged_sl;
signal.fo_kelly_f = fo_kelly_f;
signal.fo_margin_quarter = fo_margin_quarter;
signal.fo_btc_size_quarter = fo_btc_size_quarter;

if evalin('base', "exist('scenario', 'var')")
    scenario_val = evalin('base', 'scenario');
else
    scenario_val = 1;
end
signal.scenario = scenario_val;

save(signal_file, 'signal');
if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    save(fullfile('data', 'last_signal.mat'), 'signal');
end
fprintf('Updated signal details saved to %s\n', signal_file);

% Save last_card_text.txt
card_file = fullfile('data', [asset_name '_last_card_text.txt']);
fid_c = fopen(card_file, 'w', 'native', 'UTF-8');
if fid_c ~= -1
    fprintf(fid_c, '%s\n', card_text_str);
    fclose(fid_c);
end
if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    fid_c0 = fopen(fullfile('data', 'last_card_text.txt'), 'w', 'native', 'UTF-8');
    if fid_c0 ~= -1
        fprintf(fid_c0, '%s\n', card_text_str);
        fclose(fid_c0);
    end
end

% Export JSON for Hub UI and API
try
    json_path = fullfile('data', [asset_name '_last_signal.json']);
    jstr = jsonencode(signal);
    fid_j = fopen(json_path, 'w');
    if fid_j ~= -1
        fwrite(fid_j, jstr, 'char');
        fclose(fid_j);
        fprintf('Signal JSON exported to %s\n', json_path);
    end
    if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
        fid_j0 = fopen(fullfile('data', 'last_signal.json'), 'w');
        if fid_j0 ~= -1
            fwrite(fid_j0, jstr, 'char');
            fclose(fid_j0);
        end
    end
catch ME_json
    fprintf('[JSON Export] Notice: %s\n', ME_json.message);
end

% Post signal card and forecast image to Discord.
% OPT-IN ONLY: the Python hub is the single Discord sender (it applies the
% governance/risk gates and journals the signal). To post from a manual MATLAB
% session, run:  matlab_post_discord = true;  before calling trade_signal.
matlab_may_post = false;
try
    matlab_may_post = logical(evalin('base', 'matlab_post_discord'));
catch
end
if matlab_may_post
    try
        send_discord_signal(asset_name);
    catch ME_disc
        fprintf('[Discord] Notice: %s\n', ME_disc.message);
    end
else
    fprintf('[Discord] MATLAB posting disabled (Python hub dispatches signals).\n');
end

% =========================================================================
% Helpers
% =========================================================================
function on = read_gate_setting()
% data/fan_settings.json, written by Python before every run from timescale_agreement_gate; missing or unreadable = on.
on = true;
f = fullfile('data', 'fan_settings.json');
if isfile(f)
    try
        st = jsondecode(fileread(f));
        if isfield(st, 'agreement_gate'), on = logical(st.agreement_gate); end
    catch
    end
end
end

function t = read_tuned_gates(asset_name)
% data/<ASSET>_gate_params.json (core/gate_tuner.py), used while fan_settings.json tuned_gates is on (missing = on).
t = [];
on = true;
f = fullfile('data', 'fan_settings.json');
if isfile(f)
    try
        st = jsondecode(fileread(f));
        if isfield(st, 'tuned_gates'), on = logical(st.tuned_gates); end
    catch
    end
end
g = fullfile('data', [asset_name '_gate_params.json']);
if ~on || ~isfile(g), return; end
try
    t = jsondecode(fileread(g));
    if ~isfield(t, 'trade'), t = []; return; end
    if t.trade
        p = t.params;
        if ~isstruct(p) || ~isfield(p, 'directions') ...
                || (isfield(p, 'conf_gate_by_regime') && numel(p.conf_gate_by_regime) ~= 3)
            t = [];
        end
    end
catch
    t = [];
end
end

function line = tuned_card_line(t, regime, conf_on)
% One card line naming the tuned gates and their backtest on this asset's history.
if ~t.trade
    line = '  Tuned Gates:         no setting made money on this asset''s history: not traded (Scenario 2 re-tunes)';
    return;
end
p = t.params;
onoff = {'off', 'on'};
parts = {};
if isfield(p, 'conf_gate_by_regime')
    parts{end+1} = sprintf('confidence check R1 %s / R2 %s / R3 %s (now regime %d: %s)', onoff{1 + p.conf_gate_by_regime(1)}, ...
        onoff{1 + p.conf_gate_by_regime(2)}, onoff{1 + p.conf_gate_by_regime(3)}, regime, onoff{1 + conf_on});
end
if isfield(p, 'min_rr'), parts{end+1} = sprintf('min R:R %.2f', p.min_rr); end
if isfield(p, 'tp_cap_pct')
    if p.tp_cap_pct > 0, parts{end+1} = sprintf('TP cap %g%%', p.tp_cap_pct); else, parts{end+1} = 'TP cap none'; end
end
if isfield(p, 'min_agree'), parts{end+1} = sprintf('%d of 7 agree', p.min_agree); end
dir_txt = struct('both', 'LONG and SHORT', 'long', 'LONG only', 'short', 'SHORT only');
if isfield(dir_txt, p.directions), parts{end+1} = dir_txt.(p.directions); else, parts{end+1} = p.directions; end
bt = '';
if isfield(t, 'backtest') && isstruct(t.backtest)
    bt = sprintf(' | backtest $100 -> $%.0f (hold $%.0f), %d trades, %.0f%% won', t.backtest.final_from_100, ...
        t.backtest.hold_from_100, t.backtest.trades, t.backtest.win_rate_pct);
end
line = sprintf('  Tuned Gates:         %s%s', strjoin(parts, ' | '), bt);
end

function yes = tuned_has(t, name)
% True when the tuned gate file is in use and sets this field (any other gate keeps its global setting).
yes = ~isempty(t) && t.trade && isstruct(t.params) && isfield(t.params, name);
end

function [side, dist_pct] = read_trend_side(asset_name)
% Side of the last CLOSED daily close relative to its 200-day average (the bar of today UTC is still forming and is left out).
side = 0;
dist_pct = NaN;
try
    [dn, closes] = load_daily_closes(asset_name);
    t_utc = datetime('now', 'TimeZone', 'UTC');
    today_dn = datenum(t_utc.Year, t_utc.Month, t_utc.Day);
    keep = dn < today_dn & isfinite(closes) & closes > 0;
    closes = closes(keep);
    if numel(closes) >= 200
        sma = mean(closes(end-199:end));
        dist_pct = (closes(end) / sma - 1) * 100;
        side = sign(log(closes(end) / sma));
    end
catch
end
end

function v = read_fan_tp_cap()
% data/fan_settings.json tp_cap_pct, written by Python before every run from take_profit_cap_pct; missing or unreadable = 0 (off,
% 2026-10-23: the +5% cap lost money on the held-out years); 0 = off.
v = 0;
f = fullfile('data', 'fan_settings.json');
if isfile(f)
    try
        st = jsondecode(fileread(f));
        if isfield(st, 'tp_cap_pct') && isnumeric(st.tp_cap_pct) && isfinite(st.tp_cap_pct) && st.tp_cap_pct >= 0, v = double(st.tp_cap_pct); end
    catch
    end
end
end

function v = read_fan_min_rr()
% data/fan_settings.json min_rr, written by Python before every run from fan_min_risk_reward; missing or unreadable = 1.0.
v = 1.0;
f = fullfile('data', 'fan_settings.json');
if isfile(f)
    try
        st = jsondecode(fileread(f));
        if isfield(st, 'min_rr') && isnumeric(st.min_rr) && isfinite(st.min_rr) && st.min_rr > 0, v = double(st.min_rr); end
    catch
    end
end
end

function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end

function [kelly_f, margin_full, margin_half, margin_quarter] = size_setup(p_win, rr, stop_frac, capital, leverage, max_risk_pct, risk_scale)
% Shared Kelly sizing for the dip / scalp / fakeout setups (the main trade uses the same rules inline).
%   kelly_f  : full-Kelly fraction of capital for payoff ratio rr and win probability p_win
%   margin_* : USD margin at 100/50/25% Kelly, each capped so that hitting the stop loses at most
%              max_risk_pct * risk_scale of capital (stop_frac is the unleveraged stop distance).
    if isinf(rr) || isnan(rr) || rr <= 0
        kelly_f = 0;
    else
        kelly_f = max(0, p_win - (1 - p_win) / rr);
    end
    if kelly_f > 0 && stop_frac > 0 && leverage > 0
        margin_cap = min(capital, capital * (max_risk_pct / 100) * risk_scale / (leverage * stop_frac));
    else
        margin_cap = 0;
    end
    margin_full = min(capital * kelly_f, margin_cap);
    margin_half = min(capital * 0.5 * kelly_f, margin_cap);
    margin_quarter = min(capital * 0.25 * kelly_f, margin_cap);
end

function str = format_usd(val)
    if isinf(val) || isnan(val) || val <= 0
        str = 'N/A';
        return;
    end
    parts = regexp(sprintf('%.2f', val), '\.', 'split');
    integer_part = parts{1};
    decimal_part = parts{2};
    
    len = length(integer_part);
    formatted_int = '';
    for i = 1:len
        formatted_int = [integer_part(end-i+1), formatted_int];
        if mod(i, 3) == 0 && i < len
            formatted_int = [',', formatted_int];
        end
    end
    str = ['$', formatted_int, '.', decimal_part];
end

function str = format_usd_int(val)
    if isinf(val) || isnan(val) || val <= 0
        str = 'N/A';
        return;
    end
    parts = regexp(sprintf('%.0f', val), '\.', 'split');
    integer_part = parts{1};
    
    len = length(integer_part);
    formatted_int = '';
    for i = 1:len
        formatted_int = [integer_part(end-i+1), formatted_int];
        if mod(i, 3) == 0 && i < len
            formatted_int = [',', formatted_int];
        end
    end
    str = ['$', formatted_int];
end
