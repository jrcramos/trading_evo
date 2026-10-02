function [X, Y, current_volatility, current_prices, actual_prices, target_returns, feature_names, start_price, X_raw] = make_inputs(prices, params, volume)
% =========================================================================
% Scale-Invariant State Space Transformation for Neural Network Training
% =========================================================================

% Detect target asset from caller or base workspace
target_asset = '';
try
    if exist('asset_name', 'var') && ~isempty(asset_name)
        target_asset = upper(char(asset_name));
    elseif evalin('caller', 'exist(''asset_name'', ''var'')')
        target_asset = upper(char(evalin('caller', 'asset_name')));
    elseif evalin('base', 'exist(''asset_name'', ''var'')')
        target_asset = upper(char(evalin('base', 'asset_name')));
    end
catch
end

if istable(prices)
    % Extract columns from table robustly
    varnames = prices.Properties.VariableNames;
    c_idx = find(strcmpi(varnames, 'Close'), 1);
    if isempty(c_idx), c_idx = find(strcmpi(varnames, 'AdjClose') | strcmpi(varnames, 'Adj_Close'), 1); end
    if ~isempty(c_idx), close_prices = prices{:, c_idx}; else, close_prices = prices{:, end}; end
    if iscell(close_prices), close_prices = str2double(string(close_prices)); else, close_prices = double(close_prices); end
    
    v_idx = find(strcmpi(varnames, 'Volume'), 1);
    if ~isempty(v_idx), volumes = prices{:, v_idx}; else, volumes = ones(size(close_prices)); end
    if iscell(volumes), volumes = str2double(string(volumes)); else, volumes = double(volumes); end
    
    h_idx = find(strcmpi(varnames, 'High'), 1);
    if ~isempty(h_idx), highs = prices{:, h_idx}; else, highs = close_prices; end
    if iscell(highs), highs = str2double(string(highs)); else, highs = double(highs); end
    
    l_idx = find(strcmpi(varnames, 'Low'), 1);
    if ~isempty(l_idx), lows = prices{:, l_idx}; else, lows = close_prices; end
    if iscell(lows), lows = str2double(string(lows)); else, lows = double(lows); end
    
    o_idx = find(strcmpi(varnames, 'Open'), 1);
    if ~isempty(o_idx), opens = prices{:, o_idx}; else, opens = close_prices; end
    if iscell(opens), opens = str2double(string(opens)); else, opens = double(opens); end
    
    raw_d = [];
    d_idx = find(strcmpi(varnames, 'Date') | strcmpi(varnames, 'OpenTime') | strcmpi(varnames, 'Time'), 1);
    if ~isempty(d_idx), raw_d = string(prices{:, d_idx}); end
    asset_dates = [];
    if ~isempty(raw_d)
        try
            asset_dates = datetime(extractBefore(raw_d, 11), 'InputFormat', 'yyyy-MM-dd');
        catch
            try
                asset_dates = datetime(raw_d);
            catch
                asset_dates = [];
            end
        end
    end
else
    % Backward compatibility with double vector
    % Check if we can dynamically load the CSV to reconstruct OHLCV and dates
    csv_file = '';
    if ~isempty(target_asset)
        cand_f1 = fullfile('data', [target_asset '_1d.csv']);
        cand_f2 = fullfile(cd, 'data', [target_asset '_1d.csv']);
        if exist(cand_f1, 'file'), csv_file = cand_f1;
        elseif exist(cand_f2, 'file'), csv_file = cand_f2;
        end
    end
    if isempty(csv_file)
        cand_btc = fullfile('data', 'BTCUSDT_1d.csv');
        if exist(cand_btc, 'file'), csv_file = cand_btc;
        else, csv_file = fullfile(cd, 'data', 'BTCUSDT_1d.csv');
        end
    end

    if exist(csv_file, 'file')
        try
            opts = detectImportOptions(csv_file);
            hist_data = readtable(csv_file, opts);
            N_hist = height(hist_data);
            N_curr = length(prices);
            
            close_prices = prices;
            opens = close_prices;
            highs = close_prices;
            lows = close_prices;
            volumes = ones(size(close_prices));
            
            % Fill historical elements
            use_len = min(N_hist, N_curr);
            opens(1:use_len) = hist_data.Open(1:use_len);
            highs(1:use_len) = hist_data.High(1:use_len);
            lows(1:use_len) = hist_data.Low(1:use_len);
            volumes(1:use_len) = hist_data.Volume(1:use_len);
            
            % Extract dates if present
            raw_d = [];
            if ismember('Date', hist_data.Properties.VariableNames)
                raw_d = string(hist_data.Date);
            elseif ismember('OpenTime', hist_data.Properties.VariableNames)
                raw_d = string(hist_data.OpenTime);
            end
            if ~isempty(raw_d)
                try
                    d_parsed = datetime(extractBefore(raw_d, 11), 'InputFormat', 'yyyy-MM-dd');
                catch
                    try
                        d_parsed = datetime(raw_d);
                    catch
                        d_parsed = [];
                    end
                end
                if ~isempty(d_parsed) && length(d_parsed) >= use_len
                    asset_dates = d_parsed(1:use_len);
                    if N_curr > use_len
                        extra_days = (1:(N_curr - use_len))';
                        asset_dates = [asset_dates; asset_dates(end) + caldays(extra_days)];
                    end
                end
            end
            
            % Handle any appended forecast elements (t > N_hist)
            if N_curr > N_hist
                for t = N_hist+1 : N_curr
                    opens(t) = close_prices(t-1);
                    highs(t) = close_prices(t);
                    lows(t) = close_prices(t);
                    volumes(t) = mean(volumes(t-21:t-1));
                end
            end
        catch
            close_prices = prices;
            opens = close_prices;
            highs = close_prices;
            lows = close_prices;
            volumes = ones(size(close_prices));
        end
    else
        close_prices = prices;
        opens = close_prices;
        highs = close_prices;
        lows = close_prices;
        volumes = ones(size(close_prices));
    end
    
    % If manual volume vector is supplied
    if nargin >= 3 && ~isempty(volume)
        volumes = volume;
    end
end

prices = double(close_prices);
highs = double(highs);
lows = double(lows);
opens = double(opens);
volumes = max(double(volumes), 1e-4);
N = length(prices);

% Preallocate State Vector arrays
log_returns = zeros(N, 1);
z_target    = NaN(N, 1);
epsilon     = 1e-8;
feature_names={};

% =========================================================================
% Tunable Parameters (overridable via params struct)
% =========================================================================
if nargin < 2, params = struct(); end
span_rsi = 144;
span_vol = 21;
span_macro = 365;
span_monthly = 30;
span_vol_short = 14;
span_vol_long = 89;
span_vol_super_long = 233;
span_macd_fast = 21;
span_macd_slow = 89;
span_macd_sig = 7;
span_drawdown = 233;
% Apply overrides
if isfield(params,'span_rsi'), span_rsi = params.span_rsi; end
if isfield(params,'span_vol'), span_vol = params.span_vol; end
if isfield(params,'span_macro'), span_macro = params.span_macro; end
if isfield(params,'span_monthly'), span_monthly = params.span_monthly; end
if isfield(params,'span_vol_short'), span_vol_short = params.span_vol_short; end
if isfield(params,'span_vol_long'), span_vol_long = params.span_vol_long; end
if isfield(params,'span_vol_super_long'), span_vol_super_long = params.span_vol_super_long; end
if isfield(params,'span_macd_fast'), span_macd_fast = params.span_macd_fast; end
if isfield(params,'span_macd_slow'), span_macd_slow = params.span_macd_slow; end
if isfield(params,'span_macd_sig'), span_macd_sig = params.span_macd_sig; end
if isfield(params,'span_drawdown'), span_drawdown = params.span_drawdown; end

% =========================================================================
% Step 1: Log Returns
% =========================================================================
log_returns(2:end) = log(prices(2:end) ./ prices(1:end-1));

% =========================================================================
% Step 2: Exponential Moving Average Distance
% =========================================================================
span_ema =[5, 8, 13, 21, 34, 55, 89, 144, 233];
ema_dist_all = zeros(N, numel(span_ema));
for i = 1:numel(span_ema)
    feature_names{end+1} = sprintf('EMA_Dist_%d', span_ema(i));
    alpha_ema = 2 / (span_ema(i) + 1);
    ema = zeros(N, 1);
    ema(1) = prices(1);
    for t = 2:N
        ema(t) = alpha_ema * prices(t) + (1 - alpha_ema) * ema(t-1);
    end
    ema_dist = (prices - ema) ./ ema;
    ema_dist_all(:,i) = ema_dist;
end

% =========================================================================
% Step 3: Relative Strength Index (RSI)
% =========================================================================
% span_rsi and span_rsi_long set in parameter block above

alpha_rsi = 1 / span_rsi;

delta = [0; diff(prices)];
up_moves = max(delta, 0);
down_moves = abs(min(delta, 0));

rs_up = zeros(N, 1);
rs_down = zeros(N, 1);

rs_up(1) = mean(up_moves(1:span_rsi));
rs_down(1) = mean(down_moves(1:span_rsi));

for t = 2:N
    rs_up(t) = alpha_rsi * up_moves(t) + (1 - alpha_rsi) * rs_up(t-1);
    rs_down(t) = alpha_rsi * down_moves(t) + (1 - alpha_rsi) * rs_down(t-1);
end

rs = rs_up ./ (rs_down + 1e-10);
rsi = 100 - (100 ./ (1 + rs));
rsi_norm = rsi / 100;

feature_names{end+1} = 'RSI_norm_144';

% =========================================================================
% Step 4: EWMA Volatility of Log Returns
% =========================================================================
% span_vol set in parameter block above
alpha_vol = 2 / (span_vol + 1);
ewma_var = zeros(N, 1);
ewma_var(1) = var(log_returns(1:span_vol));

for t = 2:N
    ewma_var(t) = alpha_vol * (log_returns(t)^2) + (1 - alpha_vol) * ewma_var(t-1);
end
ewma_vol = sqrt(ewma_var);

% =========================================================================
% Step 5: Macro Yearly Position (0 to 1 scale)
% =========================================================================
% span_macro set in parameter block above
macro_pos = zeros(N, 1);
for t = span_macro:N
    recent_prices = prices(t-span_macro+1 : t);
    min_p = min(recent_prices);
    max_p = max(recent_prices);
    if max_p > min_p
        macro_pos(t) = (prices(t) - min_p) / (max_p - min_p);
    else
        macro_pos(t) = 0.5; % Fallback for completely flat price
    end
end
feature_names{end+1} = 'Macro_Yearly';

% =========================================================================
% Step 5b: Macro Monthly Position (0 to 1 scale)
% =========================================================================
% span_monthly set in parameter block above
monthly_macro_pos = zeros(N, 1);
for t = span_monthly:N
    recent_prices = prices(t-span_monthly+1 : t);
    min_p = min(recent_prices);
    max_p = max(recent_prices);
    if max_p > min_p
        monthly_macro_pos(t) = (prices(t) - min_p) / (max_p - min_p);
    else
        monthly_macro_pos(t) = 0.5;
    end
end
feature_names{end+1} = 'Macro_Monthly';


% =========================================================================
% Step 5d: Volatility Compression Ratio (14-day vs 89-day vs 233-day)
% =========================================================================
% Measures if the market is unusually quiet (compression) or loud (expansion)
% span_vol_short, span_vol_long, span_vol_super_long set in parameter block above
vol_short = movstd(log_returns, [span_vol_short-1 0]);
vol_long  = movstd(log_returns, [span_vol_long-1  0]);
vol_super_long= movstd(log_returns, [span_vol_super_long-1  0]);
vol_ratio_l = vol_short ./ (vol_long + 1e-10);
vol_ratio_sl = vol_long ./ (vol_super_long + 1e-10);
feature_names{end+1} = 'Vol_Compression_long';feature_names{end+1} = 'Vol_Compression_super_long';

% =========================================================================
% Step 5e: Momentum Acceleration (MACD Histogram style)
% =========================================================================
% span_macd_fast, span_macd_slow, span_macd_sig set in parameter block above

alpha_fast = 2 / (span_macd_fast + 1);
alpha_slow = 2 / (span_macd_slow + 1);
alpha_sig  = 2 / (span_macd_sig + 1);

ema_fast = zeros(N, 1);
ema_slow = zeros(N, 1);
macd_sig = zeros(N, 1);

ema_fast(1) = prices(1);
ema_slow(1) = prices(1);

for t = 2:N
    ema_fast(t) = alpha_fast * prices(t) + (1 - alpha_fast) * ema_fast(t-1);
    ema_slow(t) = alpha_slow * prices(t) + (1 - alpha_slow) * ema_slow(t-1);
end

macd = ema_fast - ema_slow;
macd_sig(1) = macd(1);

for t = 2:N
    macd_sig(t) = alpha_sig * macd(t) + (1 - alpha_sig) * macd_sig(t-1);
end

% Normalize histogram by price to keep it scale-invariant
macd_hist = (macd - macd_sig) ./ prices;
feature_names{end+1} = 'Momentum_Acceleration';

% =========================================================================
% Step 5f: Drawdown from Rolling High (233-day)
% =========================================================================
% span_drawdown set in parameter block above
rolling_max = movmax(prices, [span_drawdown-1 0]);
drawdown_233 = (prices - rolling_max) ./ (rolling_max + 1e-10);
feature_names{end+1} = 'Drawdown_233';

% =========================================================================
% Step 5g: Causal FFT-Based High-Frequency Residual (Mean Reversion)
% =========================================================================
% To prevent look-ahead bias, we apply the FFT decomposition on a rolling window.
% This calculates how far extended the price is from its macro frequency trend.
window_fft = 365; % Rolling window size
fft_ratio = zeros(N, 1);
cutoff = floor(window_fft / 28);

mask = zeros(window_fft, 1);
mask(1:cutoff) = 1;
mask(end-cutoff+2:end) = 1;

for t = window_fft:N
    recent_prices = prices(t-window_fft+1 : t);
    frequencies = fft(recent_prices);
    frequencies_filtered = frequencies .* mask;
    reconstructed = real(ifft(frequencies_filtered));
    
    % The causally valid smoothed price for 'today' is the last point of the window
    smoothed_today = reconstructed(end); 
    
    % Ratio of FFT Smoothed Trend to Real Price
    fft_ratio(t) = smoothed_today / prices(t);
end
feature_names{end+1} = 'FFT_Ratio';


%%%% Find valid start of input based on construction of inputs %%%%
warmup_period = max([span_ema, span_rsi, span_vol, span_macro, span_monthly, span_vol_super_long, span_macd_slow, span_drawdown, window_fft]);
valid_idx = warmup_period : (N - 1);

% =========================================================================
% Step 6: Find BTC strech and output
% =========================================================================
% ALIGNMENT (verified numerically): log_returns(k) is the return from bar k-1 to bar k, so
% target_returns(j) = log_returns(j+1) is the NEXT-day return of bar j. Feature row r therefore describes bar
% valid_idx(r) and target_returns(r) is the return from that bar to the following one. The last bar (N) never gets a
% feature row (valid_idx ends at N-1). Callers build the 21-day label as sum(ret_all(t : t+20)) = log(P(b+21)/P(b)).
target_returns = log_returns(2:end);
current_volatility_full = ewma_vol(1:end-1);

z_target(1:end-1) = target_returns ./ (current_volatility_full + epsilon);
Y = z_target(valid_idx);
% Filter all other arrays to perfectly match X and Y dimensions
current_volatility = current_volatility_full(valid_idx);
current_prices = prices(valid_idx);
actual_prices = prices(valid_idx + 1);
target_returns = target_returns(valid_idx);
start_price=valid_idx(1);
% Remove outliers 
scale = abs(Y);
ylimt = mean(scale) + 5 * std(scale);
ids = scale > ylimt;
Y(ids) = Y(ids) ./ scale(ids) * ylimt;
Y=Y/5; 
% feature_names{end+1} = 'log_return_strech';


% % --------------------------------------------------------
% % Regime flags as inputs, not filters
% % --------------------------------------------------------
% trend_flag = discretize(macd, [-inf -0.002 0.002 inf])/3;
% feature_names{end+1} = 'Trend_Regime_Flag';
% 
% vol_flag = discretize(vol_ratio_l,  [-inf 0.85 1.15 inf])/3;
% feature_names{end+1} = 'Volatility_Regime_Flag';
% 
% dd_flag = discretize(drawdown_233,   [-inf -0.30 -0.10 inf])/3;
% feature_names{end+1} = 'Drawdown_Regime_Flag';


% =========================================================================
% Step 5h: Bollinger Bands Distance (21-day and 89-day)
% =========================================================================
sma_21 = movmean(prices, [20 0]);
std_21 = movstd(prices, [20 0]);
bb_dist_21 = (prices - sma_21) ./ (2 * std_21 + 1e-8);
feature_names{end+1} = 'BB_Dist_21';

sma_89 = movmean(prices, [88 0]);
std_89 = movstd(prices, [88 0]);
bb_dist_89 = (prices - sma_89) ./ (2 * std_89 + 1e-8);
feature_names{end+1} = 'BB_Dist_89';

% =========================================================================
% Step 5i: Normalized Average True Range (NATR - 21-day)
% =========================================================================
natr_21 = movmean(abs(log_returns), [20 0]);
feature_names{end+1} = 'NATR_21';

% =========================================================================


% =========================================================================
% Phase 2: 24 New Scale-Invariant Features
% =========================================================================

rsi_norm_14 = calc_rsi_norm(prices, 14);
feature_names{end+1} = 'RSI_norm_14';

rsi_norm_34 = calc_rsi_norm(prices, 34);
feature_names{end+1} = 'RSI_norm_34';

rsi_norm_89 = calc_rsi_norm(prices, 89);
feature_names{end+1} = 'RSI_norm_89';

macd_hist_short = calc_macd_hist(prices, 8, 21, 5);
feature_names{end+1} = 'MACD_Hist_Short';

macd_hist_long = calc_macd_hist(prices, 34, 144, 13);
feature_names{end+1} = 'MACD_Hist_Long';

bb_dist_55 = calc_bb_dist(prices, 55);
feature_names{end+1} = 'BB_Dist_55';

bb_dist_144 = calc_bb_dist(prices, 144);
feature_names{end+1} = 'BB_Dist_144';

natr_14 = calc_natr(log_returns, 14);
feature_names{end+1} = 'NATR_14';

natr_89 = calc_natr(log_returns, 89);
feature_names{end+1} = 'NATR_89';

atr_ratio_14_89 = natr_14 ./ (natr_89 + 1e-10);
feature_names{end+1} = 'ATR_Ratio_14_89';

vol_ratio_short = vol_short ./ (vol_long + 1e-10);
feature_names{end+1} = 'Vol_Compression_short';

drawdown_34 = calc_drawdown(prices, 34);
feature_names{end+1} = 'Drawdown_34';

drawdown_89 = calc_drawdown(prices, 89);
feature_names{end+1} = 'Drawdown_89';

ema_slope_5 = calc_ema_slope(prices, 5);
feature_names{end+1} = 'EMA_Slope_5';

ema_slope_21 = calc_ema_slope(prices, 21);
feature_names{end+1} = 'EMA_Slope_21';

ema_slope_89 = calc_ema_slope(prices, 89);
feature_names{end+1} = 'EMA_Slope_89';

price_speed_5 = calc_price_speed(prices, 5, ewma_vol);
feature_names{end+1} = 'Price_Speed_5';

price_speed_21 = calc_price_speed(prices, 21, ewma_vol);
feature_names{end+1} = 'Price_Speed_21';

price_speed_89 = calc_price_speed(prices, 89, ewma_vol);
feature_names{end+1} = 'Price_Speed_89';



ema_21_calc = zeros(N, 1);
ema_21_calc(1) = prices(1);
alpha_21 = 2 / (21 + 1);
ema_89_calc = zeros(N, 1);
ema_89_calc(1) = prices(1);
alpha_89 = 2 / (89 + 1);
for t = 2:N
    ema_21_calc(t) = alpha_21 * prices(t) + (1 - alpha_21) * ema_21_calc(t-1);
    ema_89_calc(t) = alpha_89 * prices(t) + (1 - alpha_89) * ema_89_calc(t-1);
end
ema_cross_21_89 = (ema_21_calc - ema_89_calc) ./ (ema_89_calc + 1e-10);
feature_names{end+1} = 'EMA_Cross_21_89';

ema_55_calc = zeros(N, 1);
ema_55_calc(1) = prices(1);
alpha_55 = 2 / (55 + 1);
ema_233_calc = zeros(N, 1);
ema_233_calc(1) = prices(1);
alpha_233 = 2 / (233 + 1);
for t = 2:N
    ema_55_calc(t) = alpha_55 * prices(t) + (1 - alpha_55) * ema_55_calc(t-1);
    ema_233_calc(t) = alpha_233 * prices(t) + (1 - alpha_233) * ema_233_calc(t-1);
end
ema_cross_55_233 = (ema_55_calc - ema_233_calc) ./ (ema_233_calc + 1e-10);
feature_names{end+1} = 'EMA_Cross_55_233';

ret_skewness_34 = calc_return_skewness(log_returns, 34);
feature_names{end+1} = 'Return_Skewness_34';

% =========================================================================
% Phase 3: 28 New Advanced Close-Only Scale-Invariant Features
% =========================================================================

% 1. RSI_norm with spans 8, 21, 55, 377
rsi_norm_8 = calc_rsi_norm(prices, 8);
feature_names{end+1} = 'RSI_norm_8';
rsi_norm_21 = calc_rsi_norm(prices, 21);
feature_names{end+1} = 'RSI_norm_21';
rsi_norm_55 = calc_rsi_norm(prices, 55);
feature_names{end+1} = 'RSI_norm_55';
rsi_norm_377 = calc_rsi_norm(prices, 377);
feature_names{end+1} = 'RSI_norm_377';

% 2. Drawdowns with spans 13, 55, 377
drawdown_13 = calc_drawdown(prices, 13);
feature_names{end+1} = 'Drawdown_13';
drawdown_55 = calc_drawdown(prices, 55);
feature_names{end+1} = 'Drawdown_55';
drawdown_377 = calc_drawdown(prices, 377);
feature_names{end+1} = 'Drawdown_377';

% 3. EMA Slopes with spans 8, 13, 55, 144, 377
ema_slope_8 = calc_ema_slope(prices, 8);
feature_names{end+1} = 'EMA_Slope_8';
ema_slope_13 = calc_ema_slope(prices, 13);
feature_names{end+1} = 'EMA_Slope_13';
ema_slope_55 = calc_ema_slope(prices, 55);
feature_names{end+1} = 'EMA_Slope_55';
ema_slope_144 = calc_ema_slope(prices, 144);
feature_names{end+1} = 'EMA_Slope_144';
ema_slope_377 = calc_ema_slope(prices, 377);
feature_names{end+1} = 'EMA_Slope_377';

% 4. EMA Crosses: 8 vs 21, 13 vs 34, 34 vs 144, 89 vs 377
ema_8_calc = calc_ema(prices, 8);
ema_13_calc = calc_ema(prices, 13);
ema_21_calc = calc_ema(prices, 21);
ema_34_calc = calc_ema(prices, 34);
ema_144_calc = calc_ema(prices, 144);
ema_89_calc = calc_ema(prices, 89);
ema_377_calc = calc_ema(prices, 377);

ema_cross_8_21 = (ema_8_calc - ema_21_calc) ./ (ema_21_calc + 1e-10);
feature_names{end+1} = 'EMA_Cross_8_21';
ema_cross_13_34 = (ema_13_calc - ema_34_calc) ./ (ema_34_calc + 1e-10);
feature_names{end+1} = 'EMA_Cross_13_34';
ema_cross_34_144 = (ema_34_calc - ema_144_calc) ./ (ema_144_calc + 1e-10);
feature_names{end+1} = 'EMA_Cross_34_144';
ema_cross_89_377 = (ema_89_calc - ema_377_calc) ./ (ema_377_calc + 1e-10);
feature_names{end+1} = 'EMA_Cross_89_377';

% 5. BB Distances with spans 8, 13, 34, 233
bb_dist_8 = calc_bb_dist(prices, 8);
feature_names{end+1} = 'BB_Dist_8';
bb_dist_13 = calc_bb_dist(prices, 13);
feature_names{end+1} = 'BB_Dist_13';
bb_dist_34 = calc_bb_dist(prices, 34);
feature_names{end+1} = 'BB_Dist_34';
bb_dist_233 = calc_bb_dist(prices, 233);
feature_names{end+1} = 'BB_Dist_233';

% 6. NATR of Close returns with spans 8, 34, 144
natr_8 = calc_natr(log_returns, 8);
feature_names{end+1} = 'NATR_8';
natr_34 = calc_natr(log_returns, 34);
feature_names{end+1} = 'NATR_34';
natr_144 = calc_natr(log_returns, 144);
feature_names{end+1} = 'NATR_144';

% 7. Price Speeds (Sharpe momentum) with spans 8, 55
price_speed_8 = calc_price_speed(prices, 8, ewma_vol);
feature_names{end+1} = 'Price_Speed_8';
price_speed_55 = calc_price_speed(prices, 55, ewma_vol);
feature_names{end+1} = 'Price_Speed_55';

% 8. Return moments: Skewness 89, Kurtosis 34, Kurtosis 89
ret_skewness_89 = calc_return_skewness(log_returns, 89);
feature_names{end+1} = 'Return_Skewness_89';
ret_kurtosis_34 = calc_return_kurtosis(log_returns, 34);
feature_names{end+1} = 'Return_Kurtosis_34';
ret_kurtosis_89 = calc_return_kurtosis(log_returns, 89);
feature_names{end+1} = 'Return_Kurtosis_89';


% =========================================================================
% Phase 4: 30 New Advanced Scale-Invariant Close-Only Features
% =========================================================================

% 1. DEMA Slopes: spans 5, 13, 34, 89
dema_slope_5 = calc_dema_slope(prices, 5);
feature_names{end+1} = 'DEMA_Slope_5';
dema_slope_13 = calc_dema_slope(prices, 13);
feature_names{end+1} = 'DEMA_Slope_13';
dema_slope_34 = calc_dema_slope(prices, 34);
feature_names{end+1} = 'DEMA_Slope_34';
dema_slope_89 = calc_dema_slope(prices, 89);
feature_names{end+1} = 'DEMA_Slope_89';

% 2. TEMA Slopes: spans 5, 13, 34, 89
tema_slope_5 = calc_tema_slope(prices, 5);
feature_names{end+1} = 'TEMA_Slope_5';
tema_slope_13 = calc_tema_slope(prices, 13);
feature_names{end+1} = 'TEMA_Slope_13';
tema_slope_34 = calc_tema_slope(prices, 34);
feature_names{end+1} = 'TEMA_Slope_34';
tema_slope_89 = calc_tema_slope(prices, 89);
feature_names{end+1} = 'TEMA_Slope_89';

% 3. HMA Slopes: spans 8, 21, 55, 144
hma_slope_8 = calc_hma_slope(prices, 8);
feature_names{end+1} = 'HMA_Slope_8';
hma_slope_21 = calc_hma_slope(prices, 21);
feature_names{end+1} = 'HMA_Slope_21';
hma_slope_55 = calc_hma_slope(prices, 55);
feature_names{end+1} = 'HMA_Slope_55';
hma_slope_144 = calc_hma_slope(prices, 144);
feature_names{end+1} = 'HMA_Slope_144';

% 4. KAMA Slopes: spans 10, 21, 55, 89
kama_slope_10 = calc_kama_slope(prices, 10);
feature_names{end+1} = 'KAMA_Slope_10';
kama_slope_21 = calc_kama_slope(prices, 21);
feature_names{end+1} = 'KAMA_Slope_21';
kama_slope_55 = calc_kama_slope(prices, 55);
feature_names{end+1} = 'KAMA_Slope_55';
kama_slope_89 = calc_kama_slope(prices, 89);
feature_names{end+1} = 'KAMA_Slope_89';

% 5. RSI Rate of Change (lookback 5): spans 14, 34, 55, 89
rsi_roc_14 = calc_rsi_roc(prices, 14, 5);
feature_names{end+1} = 'RSI_ROC_14';
rsi_roc_34 = calc_rsi_roc(prices, 34, 5);
feature_names{end+1} = 'RSI_ROC_34';
rsi_roc_55 = calc_rsi_roc(prices, 55, 5);
feature_names{end+1} = 'RSI_ROC_55';
rsi_roc_89 = calc_rsi_roc(prices, 89, 5);
feature_names{end+1} = 'RSI_ROC_89';

% 6. RSI Volatility: spans 14, 34, 55, 89
rsi_vol_14 = calc_rsi_vol(prices, 14, 21);
feature_names{end+1} = 'RSI_Vol_14';
rsi_vol_34 = calc_rsi_vol(prices, 34, 21);
feature_names{end+1} = 'RSI_Vol_34';
rsi_vol_55 = calc_rsi_vol(prices, 55, 21);
feature_names{end+1} = 'RSI_Vol_55';
rsi_vol_89 = calc_rsi_vol(prices, 89, 21);
feature_names{end+1} = 'RSI_Vol_89';

% 7. Log Return Autocorrelation: spans 13, 34, 89
autocorr_13 = calc_autocorr(log_returns, 13);
feature_names{end+1} = 'Autocorr_13';
autocorr_34 = calc_autocorr(log_returns, 34);
feature_names{end+1} = 'Autocorr_34';
autocorr_89 = calc_autocorr(log_returns, 89);
feature_names{end+1} = 'Autocorr_89';

% 8. NATR Ratios: spans 5/21, 13/55, 21/89
natr_ratio_5_21 = calc_natr(log_returns, 5) ./ (calc_natr(log_returns, 21) + 1e-10);
feature_names{end+1} = 'NATR_Ratio_5_21';
natr_ratio_13_55 = calc_natr(log_returns, 13) ./ (calc_natr(log_returns, 55) + 1e-10);
feature_names{end+1} = 'NATR_Ratio_13_55';
natr_ratio_21_89 = calc_natr(log_returns, 21) ./ (calc_natr(log_returns, 89) + 1e-10);
feature_names{end+1} = 'NATR_Ratio_21_89';

% =========================================================================
% Phase 5: 18 New Close-Only Features (Indices 101 to 118)
% =========================================================================

% --- Hurst Exponent Proxy ---
hurst_55 = zeros(N, 1);
hurst_144 = zeros(N, 1);
for t = 55:N
    window = log_returns(t-55+1:t);
    n = 55;
    R = max(cumsum(window - mean(window))) - min(cumsum(window - mean(window)));
    S = std(window) + 1e-10;
    hurst_55(t) = log(R/S + 1e-10) / log(n);
end
feature_names{end+1} = 'Hurst_Proxy_55';

for t = 144:N
    window = log_returns(t-144+1:t);
    n = 144;
    R = max(cumsum(window - mean(window))) - min(cumsum(window - mean(window)));
    S = std(window) + 1e-10;
    hurst_144(t) = log(R/S + 1e-10) / log(n);
end
feature_names{end+1} = 'Hurst_Proxy_144';

% --- Trend Coherence ---
ema_dirs_tc = zeros(N, 5);
ema_spans_tc = [5, 13, 21, 55, 89];
for ei = 1:5
    ema_val = calc_ema(prices, ema_spans_tc(ei));
    ema_dirs_tc(:, ei) = sign([0; diff(ema_val)]);
end
trend_coherence_5EMA = sum(ema_dirs_tc, 2) / 5;
feature_names{end+1} = 'Trend_Coherence_5EMA';

ema_dirs_long = zeros(N, 4);
ema_spans_lc = [21, 55, 89, 233];
for ei = 1:4
    ema_val = calc_ema(prices, ema_spans_lc(ei));
    ema_dirs_long(:, ei) = sign([0; diff(ema_val)]);
end
trend_coherence_Long = sum(ema_dirs_long, 2) / 4;
feature_names{end+1} = 'Trend_Coherence_Long';

% --- Mean Reversion Z-score ---
mean_rev_z_21 = (log_returns - movmean(log_returns, [20 0])) ./ (movstd(log_returns, [20 0]) + 1e-10);
feature_names{end+1} = 'MeanRev_Z_21';
mean_rev_z_55 = (log_returns - movmean(log_returns, [54 0])) ./ (movstd(log_returns, [54 0]) + 1e-10);
feature_names{end+1} = 'MeanRev_Z_55';

% --- EMA Acceleration ---
ema_accel_13 = calc_ema_accel_local(prices, 13);
feature_names{end+1} = 'EMA_Accel_13';
ema_accel_34 = calc_ema_accel_local(prices, 34);
feature_names{end+1} = 'EMA_Accel_34';
ema_accel_89 = calc_ema_accel_local(prices, 89);
feature_names{end+1} = 'EMA_Accel_89';

% --- Regime Persistence ---
ema_21_dir = sign([0; diff(calc_ema(prices, 21))]);
regime_persist = zeros(N, 1);
current_streak = 0;
current_dir = 0;
for t = 2:N
    if ema_21_dir(t) == current_dir && ema_21_dir(t) ~= 0
        current_streak = current_streak + 1;
    else
        current_streak = 1;
        current_dir = ema_21_dir(t);
    end
    regime_persist(t) = current_streak * current_dir;
end
regime_persistence_21 = 2 ./ (1 + exp(-regime_persist/10)) - 1;
feature_names{end+1} = 'Regime_Persistence_21';

% --- Vol Surprise ---
ewma_vol_21 = sqrt(movmean(log_returns.^2, [20 0]));
realized_vol_5 = movstd(log_returns, [4 0]);
vol_surprise_5_21 = realized_vol_5 ./ (ewma_vol_21 + 1e-10);
feature_names{end+1} = 'Vol_Surprise_5_21';

% --- UpDays Ratio ---
updays_ratio_13 = zeros(N, 1);
for t = 13:N
    updays_ratio_13(t) = sum(log_returns(t-13+1:t) > 0) / 13;
end
feature_names{end+1} = 'UpDays_Ratio_13';

updays_ratio_34 = zeros(N, 1);
for t = 34:N
    updays_ratio_34(t) = sum(log_returns(t-34+1:t) > 0) / 34;
end
feature_names{end+1} = 'UpDays_Ratio_34';

% --- FRAMA Distance ---
frama_val = calc_frama_local(prices, 20);
frama_dist_20 = (prices - frama_val) ./ (frama_val + 1e-10);
feature_names{end+1} = 'FRAMA_Dist_20';

% --- Choppiness ---
chop_14 = zeros(N, 1);
for t = 14:N
    window = prices(t-14+1:t);
    tr_sum = sum(abs(diff(log(window))));
    high_low_range = log(max(window)) - log(min(window));
    if high_low_range > 1e-10
        chop_14(t) = log10(tr_sum / high_low_range) / log10(14);
    else
        chop_14(t) = 0.5;
    end
end
feature_names{end+1} = 'Choppiness_14';

chop_34 = zeros(N, 1);
for t = 34:N
    window = prices(t-34+1:t);
    tr_sum = sum(abs(diff(log(window))));
    high_low_range = log(max(window)) - log(min(window));
    if high_low_range > 1e-10
        chop_34(t) = log10(tr_sum / high_low_range) / log10(34);
    else
        chop_34(t) = 0.5;
    end
end
feature_names{end+1} = 'Choppiness_34';

% --- Efficiency Ratio ---
efficiency_ratio_10 = zeros(N, 1);
for t = 11:N
    change = abs(prices(t) - prices(t-10));
    volatility = sum(abs(diff(prices(t-10:t))));
    if volatility > 1e-8
        efficiency_ratio_10(t) = change / volatility;
    end
end
feature_names{end+1} = 'Efficiency_Ratio_10';

efficiency_ratio_34 = zeros(N, 1);
for t = 35:N
    change = abs(prices(t) - prices(t-34));
    volatility = sum(abs(diff(prices(t-34:t))));
    if volatility > 1e-8
        efficiency_ratio_34(t) = change / volatility;
    end
end
feature_names{end+1} = 'Efficiency_Ratio_34';


% =========================================================================
% Phase 10: 15 New Advanced Close-Only Features (Indices 119 to 133)
% =========================================================================

% --- Entropy Proxies ---
entropy_14 = zeros(N, 1);
entropy_34 = zeros(N, 1);
entropy_89 = zeros(N, 1);

for t = 14:N
    w = log_returns(t-14+1:t);
    w_norm = (w - mean(w)) / (std(w) + 1e-10);
    edges = [-inf, -1, -0.2, 0.2, 1, inf];
    counts = histcounts(w_norm, edges);
    probs = counts / sum(counts);
    probs = probs(probs > 0);
    entropy_14(t) = -sum(probs .* log2(probs));
end
feature_names{end+1} = 'Entropy_14';

for t = 34:N
    w = log_returns(t-34+1:t);
    w_norm = (w - mean(w)) / (std(w) + 1e-10);
    edges = [-inf, -1, -0.2, 0.2, 1, inf];
    counts = histcounts(w_norm, edges);
    probs = counts / sum(counts);
    probs = probs(probs > 0);
    entropy_34(t) = -sum(probs .* log2(probs));
end
feature_names{end+1} = 'Entropy_34';

for t = 89:N
    w = log_returns(t-89+1:t);
    w_norm = (w - mean(w)) / (std(w) + 1e-10);
    edges = [-inf, -1, -0.2, 0.2, 1, inf];
    counts = histcounts(w_norm, edges);
    probs = counts / sum(counts);
    probs = probs(probs > 0);
    entropy_89(t) = -sum(probs .* log2(probs));
end
feature_names{end+1} = 'Entropy_89';

% --- Volatility-Weighted Moving Averages ---
vwma_vol_13 = zeros(N, 1);
vwma_vol_55 = zeros(N, 1);

for t = 13:N
    price_w = prices(t-13+1:t);
    vol_w = ewma_vol(t-13+1:t);
    vwma_vol_13(t) = (prices(t) - sum(price_w .* vol_w) / sum(vol_w + 1e-10)) / prices(t);
end
feature_names{end+1} = 'VWMA_vol_13';

for t = 55:N
    price_w = prices(t-55+1:t);
    vol_w = ewma_vol(t-55+1:t);
    vwma_vol_55(t) = (prices(t) - sum(price_w .* vol_w) / sum(vol_w + 1e-10)) / prices(t);
end
feature_names{end+1} = 'VWMA_vol_55';

% --- Relative Volatility Flow ---
vol_flow_8_55 = movstd(log_returns, [7 0]) ./ (movstd(log_returns, [54 0]) + 1e-10);
feature_names{end+1} = 'Vol_Flow_8_55';
vol_flow_21_144 = movstd(log_returns, [20 0]) ./ (movstd(log_returns, [143 0]) + 1e-10);
feature_names{end+1} = 'Vol_Flow_21_144';

% --- Time-to-Extreme Shapes ---
t2max_55 = zeros(N, 1);
t2min_55 = zeros(N, 1);
for t = 55:N
    window = prices(t-55+1:t);
    [~, max_idx] = max(window);
    [~, min_idx] = min(window);
    t2max_55(t) = (55 - max_idx) / 55;
    t2min_55(t) = (55 - min_idx) / 55;
end
feature_names{end+1} = 'T2Max_55';
feature_names{end+1} = 'T2Min_55';

% --- Kaufman Efficiency Acceleration ---
kea_10 = [0; diff(efficiency_ratio_10)];
feature_names{end+1} = 'KEA_10';
kea_34 = [0; diff(efficiency_ratio_34)];
feature_names{end+1} = 'KEA_34';

% --- Log-Return Autocorrelation Momentum ---
ac_mom_34 = [0; diff(autocorr_34)];
feature_names{end+1} = 'AC_Mom_34';
ac_mom_89 = [0; diff(autocorr_89)];
feature_names{end+1} = 'AC_Mom_89';

% --- Double EMA Volatility Surprise ---
vol_surprise_21_89 = realized_vol_5 ./ (movstd(log_returns, [88 0]) + 1e-10);
feature_names{end+1} = 'Vol_Surprise_21_89';

% --- Efficiency Ratio Flow ---
er_flow_10_34 = efficiency_ratio_10 ./ (efficiency_ratio_34 + 1e-10);
feature_names{end+1} = 'ER_Flow_10_34';


% =========================================================================
% Phase 11: 38 New Advanced Close-Only & DSP Scale-Invariant Features
% =========================================================================

% 1. Ehlers Fisher Transform
fisher_10 = calc_ehlers_fisher_local(prices, 10);
feature_names{end+1} = 'Fisher_Transform_10';
fisher_21 = calc_ehlers_fisher_local(prices, 21);
feature_names{end+1} = 'Fisher_Transform_21';

% 2. Ehlers SuperSmoother Filter Distances
ss_14 = calc_supersmoother_local(prices, 14);
ss_14_dist = (prices - ss_14) ./ (ss_14 + 1e-10);
feature_names{end+1} = 'SuperSmoother_14_Dist';

ss_34 = calc_supersmoother_local(prices, 34);
ss_34_dist = (prices - ss_34) ./ (ss_34 + 1e-10);
feature_names{end+1} = 'SuperSmoother_34_Dist';

ss_89 = calc_supersmoother_local(prices, 89);
ss_89_dist = (prices - ss_89) ./ (ss_89 + 1e-10);
feature_names{end+1} = 'SuperSmoother_89_Dist';

% 3. Ehlers Dominant Cycle Period Proxy (Hilbert Homodyne Discriminator)
dom_cycle_period = calc_dominant_cycle_local(prices);
feature_names{end+1} = 'Dominant_Cycle_Period';

% 4. True Strength Index (TSI)
tsi_25_13 = calc_tsi_local(prices, 25, 13);
feature_names{end+1} = 'TSI_25_13';
tsi_13_7 = calc_tsi_local(prices, 13, 7);
feature_names{end+1} = 'TSI_13_7';

% 5. Rolling Stochastic Oscillators (%K on Close)
stoch_14 = calc_stoch_local(prices, 14);
feature_names{end+1} = 'Stoch_14';
stoch_21 = calc_stoch_local(prices, 21);
feature_names{end+1} = 'Stoch_21';
stoch_55 = calc_stoch_local(prices, 55);
feature_names{end+1} = 'Stoch_55';
stoch_89 = calc_stoch_local(prices, 89);
feature_names{end+1} = 'Stoch_89';

% 6. Multi-Horizon Momentum Sharpe / Z-Scores
mom_sharpe_3 = calc_mom_sharpe_local(prices, 3, ewma_vol);
feature_names{end+1} = 'Mom_Sharpe_3';
mom_sharpe_7 = calc_mom_sharpe_local(prices, 7, ewma_vol);
feature_names{end+1} = 'Mom_Sharpe_7';
mom_sharpe_14 = calc_mom_sharpe_local(prices, 14, ewma_vol);
feature_names{end+1} = 'Mom_Sharpe_14';
mom_sharpe_28 = calc_mom_sharpe_local(prices, 28, ewma_vol);
feature_names{end+1} = 'Mom_Sharpe_28';
mom_sharpe_56 = calc_mom_sharpe_local(prices, 56, ewma_vol);
feature_names{end+1} = 'Mom_Sharpe_56';

% 7. Percentage Price Oscillator (PPO)
ppo_12_26 = (calc_ema(prices, 12) - calc_ema(prices, 26)) ./ (calc_ema(prices, 26) + 1e-10);
feature_names{end+1} = 'PPO_12_26';
ppo_21_55 = (calc_ema(prices, 21) - calc_ema(prices, 55)) ./ (calc_ema(prices, 55) + 1e-10);
feature_names{end+1} = 'PPO_21_55';

% 8. Coppock Curve Proxy
coppock_curve = calc_coppock_local(prices);
feature_names{end+1} = 'Coppock_Curve';

% 9. Arnaud Legoux Moving Average (ALMA) Distances
alma_9 = calc_alma_local(prices, 9, 0.85, 6);
alma_dist_9 = (prices - alma_9) ./ (alma_9 + 1e-10);
feature_names{end+1} = 'ALMA_Dist_9';

alma_21 = calc_alma_local(prices, 21, 0.85, 6);
alma_dist_21 = (prices - alma_21) ./ (alma_21 + 1e-10);
feature_names{end+1} = 'ALMA_Dist_21';

alma_55 = calc_alma_local(prices, 55, 0.85, 6);
alma_dist_55 = (prices - alma_55) ./ (alma_55 + 1e-10);
feature_names{end+1} = 'ALMA_Dist_55';

% 10. Donchian Channel Relative Positions ([-1, +1] bounded)
donchian_pos_21 = calc_donchian_pos_local(prices, 21);
feature_names{end+1} = 'Donchian_Pos_21';
donchian_pos_55 = calc_donchian_pos_local(prices, 55);
feature_names{end+1} = 'Donchian_Pos_55';
donchian_pos_89 = calc_donchian_pos_local(prices, 89);
feature_names{end+1} = 'Donchian_Pos_89';

% 11. Downside vs Upside Realized Volatility Asymmetry
vol_asym_21 = calc_vol_asymmetry_local(log_returns, 21);
feature_names{end+1} = 'Vol_Asymmetry_21';
vol_asym_55 = calc_vol_asymmetry_local(log_returns, 55);
feature_names{end+1} = 'Vol_Asymmetry_55';

% 12. Ulcer Index (Drawdown Depth & Duration Severity)
ulcer_14 = calc_ulcer_index_local(prices, 14);
feature_names{end+1} = 'Ulcer_Index_14';
ulcer_34 = calc_ulcer_index_local(prices, 34);
feature_names{end+1} = 'Ulcer_Index_34';
ulcer_89 = calc_ulcer_index_local(prices, 89);
feature_names{end+1} = 'Ulcer_Index_89';

% 13. Interquartile Range (IQR) Volatility Ratio
iqr_vol_ratio_21 = calc_iqr_vol_ratio_local(log_returns, 21);
feature_names{end+1} = 'IQR_Vol_Ratio_21';
iqr_vol_ratio_55 = calc_iqr_vol_ratio_local(log_returns, 55);
feature_names{end+1} = 'IQR_Vol_Ratio_55';

% 14. Rolling GARCH(1,1) State Proxy
garch_proxy_vol = calc_garch_proxy_local(log_returns, ewma_vol);
feature_names{end+1} = 'GARCH_Proxy_Vol';

% 15. Detrended Fluctuation Analysis (DFA Alpha) Proxy
dfa_alpha_55 = calc_dfa_proxy_local(log_returns, 55);
feature_names{end+1} = 'DFA_Alpha_55';

% 16. Approximate Sample Regularity / SampEn Proxy
sampen_proxy_21 = calc_sampen_proxy_local(log_returns, 21);
feature_names{end+1} = 'SampEn_Proxy_21';

% 17. Volatility-Weighted Momentum & Oscillator
vol_weighted_rsi_14 = calc_vol_weighted_rsi_local(prices, ewma_vol, 14);
feature_names{end+1} = 'Vol_Weighted_RSI_14';
vol_weighted_macd_hist = calc_vol_weighted_macd_local(prices, ewma_vol, 12, 26, 9);
feature_names{end+1} = 'Vol_Weighted_MACD_Hist';

% =========================================================================
% Phase 12: 24 Multi-Source Consolidated Volume Features (Scale-Invariant & Causal)
% =========================================================================

% 1. Stationary On-Balance Volume (OBV) Z-Scores & Rate of Change
delta_p = [0; diff(prices)];
sign_p = sign(delta_p);
obv = cumsum(sign_p .* volumes);

obv_norm_14 = (obv - movmean(obv, [13 0])) ./ (movstd(obv, [13 0]) + 1e-8);
feature_names{end+1} = 'OBV_Norm_14';
obv_norm_21 = (obv - movmean(obv, [20 0])) ./ (movstd(obv, [20 0]) + 1e-8);
feature_names{end+1} = 'OBV_Norm_21';
obv_norm_55 = (obv - movmean(obv, [54 0])) ./ (movstd(obv, [54 0]) + 1e-8);
feature_names{end+1} = 'OBV_Norm_55';
obv_roc_21  = (obv - [zeros(21, 1); obv(1:end-21)]) ./ (movstd(obv, [20 0]) + 1e-8);
feature_names{end+1} = 'OBV_ROC_21';

% 2. Chaikin Money Flow (CMF)
hl_range = highs - lows;
clv = ((prices - lows) - (highs - prices)) ./ (hl_range + 1e-8);
mf_vol = clv .* volumes;

cmf_14 = movsum(mf_vol, [13 0]) ./ (movsum(volumes, [13 0]) + 1e-8);
feature_names{end+1} = 'CMF_14';
cmf_21 = movsum(mf_vol, [20 0]) ./ (movsum(volumes, [20 0]) + 1e-8);
feature_names{end+1} = 'CMF_21';
cmf_55 = movsum(mf_vol, [54 0]) ./ (movsum(volumes, [54 0]) + 1e-8);
feature_names{end+1} = 'CMF_55';

% 3. Money Flow Index (MFI)
tp = (highs + lows + prices) / 3;
diff_tp = [0; diff(tp)];
pos_mf = zeros(N, 1);
neg_mf = zeros(N, 1);
pos_mf(diff_tp > 0) = tp(diff_tp > 0) .* volumes(diff_tp > 0);
neg_mf(diff_tp < 0) = tp(diff_tp < 0) .* volumes(diff_tp < 0);

mfi_14 = calc_mfi_local(pos_mf, neg_mf, 14);
feature_names{end+1} = 'MFI_14';
mfi_28 = calc_mfi_local(pos_mf, neg_mf, 28);
feature_names{end+1} = 'MFI_28';

% 4. True Volume-Weighted Moving Average (True VWMA) Distances
pv = prices .* volumes;
vwma_14 = movsum(pv, [13 0]) ./ (movsum(volumes, [13 0]) + 1e-8);
vwma_21 = movsum(pv, [20 0]) ./ (movsum(volumes, [20 0]) + 1e-8);
vwma_55 = movsum(pv, [54 0]) ./ (movsum(volumes, [54 0]) + 1e-8);
vwma_89 = movsum(pv, [88 0]) ./ (movsum(volumes, [88 0]) + 1e-8);

true_vwma_dist_14 = (prices - vwma_14) ./ (vwma_14 + 1e-8);
feature_names{end+1} = 'True_VWMA_Dist_14';
true_vwma_dist_21 = (prices - vwma_21) ./ (vwma_21 + 1e-8);
feature_names{end+1} = 'True_VWMA_Dist_21';
true_vwma_dist_55 = (prices - vwma_55) ./ (vwma_55 + 1e-8);
feature_names{end+1} = 'True_VWMA_Dist_55';
true_vwma_dist_89 = (prices - vwma_89) ./ (vwma_89 + 1e-8);
feature_names{end+1} = 'True_VWMA_Dist_89';

% 5. Relative Volume (RVOL) & Moving Average Ratios
vol_sma_7  = movmean(volumes, [6 0]);
vol_sma_14 = movmean(volumes, [13 0]);
vol_sma_21 = movmean(volumes, [20 0]);
vol_sma_55 = movmean(volumes, [54 0]);
vol_sma_89 = movmean(volumes, [88 0]);

rvol_21 = volumes ./ (vol_sma_21 + 1e-8);
feature_names{end+1} = 'RVOL_21';
rvol_55 = volumes ./ (vol_sma_55 + 1e-8);
feature_names{end+1} = 'RVOL_55';
vol_ratio_7_30 = vol_sma_7 ./ (movmean(volumes, [29 0]) + 1e-8);
feature_names{end+1} = 'Vol_EMA_Ratio_7_30';
vol_ratio_14_89 = vol_sma_14 ./ (vol_sma_89 + 1e-8);
feature_names{end+1} = 'Vol_EMA_Ratio_14_89';

% 6. Price-Volume Trend (PVT) Normalized Z-Score
ret_simple = [0; diff(prices) ./ (prices(1:end-1) + 1e-8)];
pvt = cumsum(ret_simple .* volumes);
pvt_norm_21 = (pvt - movmean(pvt, [20 0])) ./ (movstd(pvt, [20 0]) + 1e-8);
feature_names{end+1} = 'PVT_Norm_21';
pvt_norm_55 = (pvt - movmean(pvt, [54 0])) ./ (movstd(pvt, [54 0]) + 1e-8);
feature_names{end+1} = 'PVT_Norm_55';

% 7. Normalized Elder's Force Index
raw_fi = delta_p .* volumes;
fi_norm_13 = calc_ema(raw_fi, 13) ./ (prices .* vol_sma_14 + 1e-8);
feature_names{end+1} = 'Force_Index_Norm_13';
fi_norm_34 = calc_ema(raw_fi, 34) ./ (prices .* vol_sma_55 + 1e-8);
feature_names{end+1} = 'Force_Index_Norm_34';

% 8. Volume Surge Z-Scores & Interaction
vol_z_21 = (volumes - vol_sma_21) ./ (movstd(volumes, [20 0]) + 1e-8);
feature_names{end+1} = 'Vol_Surge_Z_21';
vol_z_55 = (volumes - vol_sma_55) ./ (movstd(volumes, [54 0]) + 1e-8);
feature_names{end+1} = 'Vol_Surge_Z_55';
price_vol_inter_21 = sign_p .* vol_z_21;
feature_names{end+1} = 'Price_Vol_Interaction_21';

% 9. Normalized Chaikin Accumulation/Distribution Oscillator
ad_line = cumsum(clv .* volumes);
ad_ema3 = calc_ema(ad_line, 3);
ad_ema10 = calc_ema(ad_line, 10);
chaikin_osc_norm = (ad_ema3 - ad_ema10) ./ (vol_sma_21 + 1e-8);
feature_names{end+1} = 'Chaikin_Osc_Norm';

% =========================================================================
% Phase 13: Scale-Invariant Macro Features (Yields, Curve, DXY, TIPS, Oil)
% =========================================================================
macro_feats_all = [];
macro_file = fullfile(cd, 'data', 'macro_indicators_1d.csv');
if ~exist(macro_file, 'file')
    macro_file = fullfile('data', 'macro_indicators_1d.csv');
end

if exist(macro_file, 'file')
    try
        macro_data = readtable(macro_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
        raw_md = string(macro_data{:, 1});
        macro_dates = datetime(extractBefore(raw_md, 11), 'InputFormat', 'yyyy-MM-dd');
        macro_vars = macro_data.Properties.VariableNames(2:end);
        
        N_p = length(prices);
        aligned_macro = nan(N_p, numel(macro_vars));
        
        if exist('asset_dates', 'var') && ~isempty(asset_dates) && length(asset_dates) >= N_p
            last_known = nan(1, numel(macro_vars));
            m_idx = 1;
            for t = 1:N_p
                target_d = asset_dates(t);
                while m_idx <= height(macro_data) && macro_dates(m_idx) <= target_d
                    row_vals = table2array(macro_data(m_idx, 2:end));
                    valid_m = ~isnan(row_vals);
                    last_known(valid_m) = row_vals(valid_m);
                    m_idx = m_idx + 1;
                end
                aligned_macro(t, :) = last_known;
            end
        else
            % Robust fallback for double vector inputs without explicit date column
            n_m = height(macro_data);
            use_len = min(N_p, n_m);
            raw_m_arr = table2array(macro_data(end-use_len+1 : end, 2:end));
            aligned_macro(end-use_len+1 : end, :) = raw_m_arr;
        end
        aligned_macro = fillmissing(aligned_macro, 'previous');
        aligned_macro = fillmissing(aligned_macro, 'next');
        
        % 1. 10-Year Yield Features (^TNX)
        y10_idx = find(strcmp(macro_vars, 'TNX_10Y'), 1);
        if ~isempty(y10_idx)
            y10 = fillmissing(fillmissing(aligned_macro(:, y10_idx), 'previous'), 'next');
            ema21 = movmean(y10, [20 0]);
            ema89 = movmean(y10, [88 0]);
            dist21 = (y10 - ema21) ./ (ema21 + 1e-6);
            dist89 = (y10 - ema89) ./ (ema89 + 1e-6);
            roc21 = [zeros(21, 1); log(max(y10(22:end), 1e-4) ./ max(y10(1:end-21), 1e-4))];
            roc55 = [zeros(55, 1); log(max(y10(56:end), 1e-4) ./ max(y10(1:end-55), 1e-4))];
            z55 = (y10 - movmean(y10, [54 0])) ./ (movstd(y10, [54 0]) + 1e-6);
            
            macro_feats_all = [macro_feats_all, dist21, dist89, roc21, roc55, z55];
            feature_names = [feature_names, {'Macro_Yield_10Y_EMA21_Dist', 'Macro_Yield_10Y_EMA89_Dist', ...
                'Macro_Yield_10Y_ROC_21', 'Macro_Yield_10Y_ROC_55', 'Macro_Yield_10Y_Z_55'}];
        end
        
        % 2. Yield Curve Slope (10Y - 5Y)
        fvx_idx = find(strcmp(macro_vars, 'FVX_5Y'), 1);
        if ~isempty(y10_idx) && ~isempty(fvx_idx)
            y5 = fillmissing(fillmissing(aligned_macro(:, fvx_idx), 'previous'), 'next');
            slope = (y10 - y5) / 10.0;
            slope_steep21 = [zeros(21, 1); slope(22:end) - slope(1:end-21)];
            slope_dist21 = slope - movmean(slope, [20 0]);
            
            macro_feats_all = [macro_feats_all, slope, slope_steep21, slope_dist21];
            feature_names = [feature_names, {'Macro_Yield_Curve_Slope', 'Macro_Yield_Curve_Steep_21', 'Macro_Yield_Curve_EMA_Dist_21'}];
        end
        
        % 3. US Dollar Index (DXY)
        dxy_idx = find(strcmp(macro_vars, 'DXY'), 1);
        if ~isempty(dxy_idx)
            dxy = fillmissing(fillmissing(aligned_macro(:, dxy_idx), 'previous'), 'next');
            dxy_dist21 = (dxy - movmean(dxy, [20 0])) ./ (movmean(dxy, [20 0]) + 1e-6);
            dxy_dist55 = (dxy - movmean(dxy, [54 0])) ./ (movmean(dxy, [54 0]) + 1e-6);
            dxy_roc21 = [zeros(21, 1); log(dxy(22:end) ./ dxy(1:end-21))];
            dxy_roc55 = [zeros(55, 1); log(dxy(56:end) ./ dxy(1:end-55))];
            
            macro_feats_all = [macro_feats_all, dxy_dist21, dxy_dist55, dxy_roc21, dxy_roc55];
            feature_names = [feature_names, {'Macro_DXY_EMA21_Dist', 'Macro_DXY_EMA55_Dist', 'Macro_DXY_ROC_21', 'Macro_DXY_ROC_55'}];
        end
        
        % 4. TIPS / Inflation Expectations
        tips_idx = find(strcmp(macro_vars, 'TIPS'), 1);
        if ~isempty(tips_idx)
            tips = fillmissing(fillmissing(aligned_macro(:, tips_idx), 'previous'), 'next');
            tips_roc21 = [zeros(21, 1); log(tips(22:end) ./ tips(1:end-21))];
            tips_roc55 = [zeros(55, 1); log(tips(56:end) ./ tips(1:end-55))];
            tips_dist21 = (tips - movmean(tips, [20 0])) ./ (movmean(tips, [20 0]) + 1e-6);
            
            macro_feats_all = [macro_feats_all, tips_roc21, tips_roc55, tips_dist21];
            feature_names = [feature_names, {'Macro_TIPS_ROC_21', 'Macro_TIPS_ROC_55', 'Macro_TIPS_EMA21_Dist'}];
        end
        
        % 5. Oil / Energy Commodity Inflation (Guarded against April 2020 negative oil prices)
        oil_idx = find(strcmp(macro_vars, 'OIL_WTI'), 1);
        if ~isempty(oil_idx)
            oil = fillmissing(fillmissing(aligned_macro(:, oil_idx), 'previous'), 'next');
            oil = max(oil, 0.1); % Clamp negative oil prices
            oil_roc21 = [zeros(21, 1); log(max(oil(22:end), 0.1) ./ max(oil(1:end-21), 0.1))];
            oil_roc55 = [zeros(55, 1); log(max(oil(56:end), 0.1) ./ max(oil(1:end-55), 0.1))];
            oil_dist21 = (oil - movmean(oil, [20 0])) ./ (movmean(oil, [20 0]) + 1e-6);
            
            macro_feats_all = [macro_feats_all, oil_roc21, oil_roc55, oil_dist21];
            feature_names = [feature_names, {'Macro_Oil_ROC_21', 'Macro_Oil_ROC_55', 'Macro_Oil_EMA21_Dist'}];
        end
        macro_feats_all = real(macro_feats_all);
    catch ME
        % Graceful fallback
    end
end

% =========================================================================
% Phase 14: Scale-Invariant Cross-Asset Crypto Features (BTC Ingestion for MSTR)
% =========================================================================
btc_feats_all = [];
if strcmp(target_asset, 'MSTR')
    btc_file = fullfile(cd, 'data', 'BTCUSDT_1d.csv');
    if ~exist(btc_file, 'file'), btc_file = fullfile('data', 'BTCUSDT_1d.csv'); end
    if ~exist(btc_file, 'file'), btc_file = fullfile('data', 'BTC_1d.csv'); end
    
    if exist(btc_file, 'file')
        try
            btc_t = readtable(btc_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
            if ismember('OpenTime', btc_t.Properties.VariableNames)
                raw_bt = string(btc_t.OpenTime);
            else
                raw_bt = string(btc_t.Date);
            end
            try
                btc_dates = datetime(raw_bt, 'InputFormat', 'dd-MMM-yyyy');
            catch
                try
                    btc_dates = datetime(extractBefore(raw_bt, 11), 'InputFormat', 'yyyy-MM-dd');
                catch
                    btc_dates = datetime(raw_bt);
                end
            end
            btc_close = btc_t.Close;
            
            N_p = length(prices);
            aligned_btc = nan(N_p, 1);
            if exist('asset_dates', 'var') && ~isempty(asset_dates) && length(asset_dates) >= N_p
                b_idx = 1;
                for t = 1:N_p
                    target_d = asset_dates(t);
                    while b_idx <= height(btc_t) && btc_dates(b_idx) <= target_d
                        aligned_btc(t) = btc_close(b_idx);
                        b_idx = b_idx + 1;
                    end
                end
            else
                use_len = min(N_p, height(btc_t));
                aligned_btc(end-use_len+1 : end) = btc_close(end-use_len+1 : end);
            end
            aligned_btc = fillmissing(aligned_btc, 'previous');
            aligned_btc = fillmissing(aligned_btc, 'next');
            
            btc_roc21 = [zeros(21, 1); log(max(aligned_btc(22:end), 1.0) ./ max(aligned_btc(1:end-21), 1.0))];
            btc_roc55 = [zeros(55, 1); log(max(aligned_btc(56:end), 1.0) ./ max(aligned_btc(1:end-55), 1.0))];
            btc_dist55 = (aligned_btc - movmean(aligned_btc, [54 0])) ./ (movmean(aligned_btc, [54 0]) + 1e-6);
            
            ratio_mstr_btc = prices ./ (aligned_btc + 1e-6);
            ratio_roc21 = [zeros(21, 1); log(max(ratio_mstr_btc(22:end), 1e-6) ./ max(ratio_mstr_btc(1:end-21), 1e-6))];
            
            btc_feats_all = real([btc_roc21, btc_roc55, btc_dist55, ratio_roc21]);
            feature_names = [feature_names, {'BTC_Cross_ROC_21', 'BTC_Cross_ROC_55', 'BTC_Cross_Dist_55', 'MSTR_to_BTC_Ratio_ROC_21'}];
        catch
        end
    end
end

% =========================================================================
% Step 7: Construct Final Training Matrices
% =========================================================================

% Input State Matrix X_raw (sliced first)
X_raw = [ema_dist_all(valid_idx, :), rsi_norm(valid_idx), macro_pos(valid_idx), monthly_macro_pos(valid_idx), ...
    vol_ratio_l(valid_idx), vol_ratio_sl(valid_idx), macd_hist(valid_idx), drawdown_233(valid_idx), fft_ratio(valid_idx), ...
    bb_dist_21(valid_idx), bb_dist_89(valid_idx), natr_21(valid_idx), ...
    rsi_norm_14(valid_idx), rsi_norm_34(valid_idx), rsi_norm_89(valid_idx), macd_hist_short(valid_idx), macd_hist_long(valid_idx), ...
    bb_dist_55(valid_idx), bb_dist_144(valid_idx), natr_14(valid_idx), natr_89(valid_idx), atr_ratio_14_89(valid_idx), ...
    vol_ratio_short(valid_idx), drawdown_34(valid_idx), drawdown_89(valid_idx), ema_slope_5(valid_idx), ema_slope_21(valid_idx), ...
    ema_slope_89(valid_idx), price_speed_5(valid_idx), price_speed_21(valid_idx), price_speed_89(valid_idx), ...
    ema_cross_21_89(valid_idx), ema_cross_55_233(valid_idx), ret_skewness_34(valid_idx), ...
    rsi_norm_8(valid_idx), rsi_norm_21(valid_idx), rsi_norm_55(valid_idx), rsi_norm_377(valid_idx), ...
    drawdown_13(valid_idx), drawdown_55(valid_idx), drawdown_377(valid_idx), ...
    ema_slope_8(valid_idx), ema_slope_13(valid_idx), ema_slope_55(valid_idx), ema_slope_144(valid_idx), ema_slope_377(valid_idx), ...
    ema_cross_8_21(valid_idx), ema_cross_13_34(valid_idx), ema_cross_34_144(valid_idx), ema_cross_89_377(valid_idx), ...
    bb_dist_8(valid_idx), bb_dist_13(valid_idx), bb_dist_34(valid_idx), bb_dist_233(valid_idx), ...
    natr_8(valid_idx), natr_34(valid_idx), natr_144(valid_idx), ...
    price_speed_8(valid_idx), price_speed_55(valid_idx), ...
    ret_skewness_89(valid_idx), ret_kurtosis_34(valid_idx), ret_kurtosis_89(valid_idx), ...
    dema_slope_5(valid_idx), dema_slope_13(valid_idx), dema_slope_34(valid_idx), dema_slope_89(valid_idx), ...
    tema_slope_5(valid_idx), tema_slope_13(valid_idx), tema_slope_34(valid_idx), tema_slope_89(valid_idx), ...
    hma_slope_8(valid_idx), hma_slope_21(valid_idx), hma_slope_55(valid_idx), hma_slope_144(valid_idx), ...
    kama_slope_10(valid_idx), kama_slope_21(valid_idx), kama_slope_55(valid_idx), kama_slope_89(valid_idx), ...
    rsi_roc_14(valid_idx), rsi_roc_34(valid_idx), rsi_roc_55(valid_idx), rsi_roc_89(valid_idx), ...
    rsi_vol_14(valid_idx), rsi_vol_34(valid_idx), rsi_vol_55(valid_idx), rsi_vol_89(valid_idx), ...
    autocorr_13(valid_idx), autocorr_34(valid_idx), autocorr_89(valid_idx), ...
    natr_ratio_5_21(valid_idx), natr_ratio_13_55(valid_idx), natr_ratio_21_89(valid_idx), ...
    hurst_55(valid_idx), hurst_144(valid_idx), trend_coherence_5EMA(valid_idx), trend_coherence_Long(valid_idx), ...
    mean_rev_z_21(valid_idx), mean_rev_z_55(valid_idx), ema_accel_13(valid_idx), ema_accel_34(valid_idx), ema_accel_89(valid_idx), ...
    regime_persistence_21(valid_idx), vol_surprise_5_21(valid_idx), updays_ratio_13(valid_idx), updays_ratio_34(valid_idx), ...
    frama_dist_20(valid_idx), chop_14(valid_idx), chop_34(valid_idx), efficiency_ratio_10(valid_idx), efficiency_ratio_34(valid_idx), ...
    entropy_14(valid_idx), entropy_34(valid_idx), entropy_89(valid_idx), ...
    vwma_vol_13(valid_idx), vwma_vol_55(valid_idx), vol_flow_8_55(valid_idx), vol_flow_21_144(valid_idx), ...
    t2max_55(valid_idx), t2min_55(valid_idx), kea_10(valid_idx), kea_34(valid_idx), ...
    ac_mom_34(valid_idx), ac_mom_89(valid_idx), vol_surprise_21_89(valid_idx), er_flow_10_34(valid_idx), ...
    fisher_10(valid_idx), fisher_21(valid_idx), ss_14_dist(valid_idx), ss_34_dist(valid_idx), ss_89_dist(valid_idx), ...
    dom_cycle_period(valid_idx), tsi_25_13(valid_idx), tsi_13_7(valid_idx), ...
    stoch_14(valid_idx), stoch_21(valid_idx), stoch_55(valid_idx), stoch_89(valid_idx), ...
    mom_sharpe_3(valid_idx), mom_sharpe_7(valid_idx), mom_sharpe_14(valid_idx), mom_sharpe_28(valid_idx), mom_sharpe_56(valid_idx), ...
    ppo_12_26(valid_idx), ppo_21_55(valid_idx), coppock_curve(valid_idx), ...
    alma_dist_9(valid_idx), alma_dist_21(valid_idx), alma_dist_55(valid_idx), ...
    donchian_pos_21(valid_idx), donchian_pos_55(valid_idx), donchian_pos_89(valid_idx), ...
    vol_asym_21(valid_idx), vol_asym_55(valid_idx), ulcer_14(valid_idx), ulcer_34(valid_idx), ulcer_89(valid_idx), ...
    iqr_vol_ratio_21(valid_idx), iqr_vol_ratio_55(valid_idx), garch_proxy_vol(valid_idx), ...
    dfa_alpha_55(valid_idx), sampen_proxy_21(valid_idx), vol_weighted_rsi_14(valid_idx), vol_weighted_macd_hist(valid_idx), ...
    obv_norm_14(valid_idx), obv_norm_21(valid_idx), obv_norm_55(valid_idx), obv_roc_21(valid_idx), ...
    cmf_14(valid_idx), cmf_21(valid_idx), cmf_55(valid_idx), ...
    mfi_14(valid_idx), mfi_28(valid_idx), ...
    true_vwma_dist_14(valid_idx), true_vwma_dist_21(valid_idx), true_vwma_dist_55(valid_idx), true_vwma_dist_89(valid_idx), ...
    rvol_21(valid_idx), rvol_55(valid_idx), vol_ratio_7_30(valid_idx), vol_ratio_14_89(valid_idx), ...
    pvt_norm_21(valid_idx), pvt_norm_55(valid_idx), ...
    fi_norm_13(valid_idx), fi_norm_34(valid_idx), ...
    vol_z_21(valid_idx), vol_z_55(valid_idx), price_vol_inter_21(valid_idx), chaikin_osc_norm(valid_idx)];

if ~isempty(macro_feats_all)
    X_raw = [X_raw, macro_feats_all(valid_idx, :)];
end
if ~isempty(btc_feats_all)
    X_raw = [X_raw, btc_feats_all(valid_idx, :)];
end

% Causal expanding z-score starting from index 30 of sliced matrix
X = X_raw;
for t = 30:size(X_raw, 1)
    mu = mean(X_raw(1:t, :), 1);
    sig = std(X_raw(1:t, :), 0, 1) + 1e-8;
    X(t, :) = (X_raw(t, :) - mu) ./ sig;
end

end

% =========================================================================
% Local Helper Functions (Phase 2 & 3)
% =========================================================================

function rsi_out = calc_rsi_norm(prices, span)
    N = length(prices);
    alpha = 1 / span;
    delta = [0; diff(prices)];
    up_moves = max(delta, 0);
    down_moves = abs(min(delta, 0));
    rs_up = zeros(N, 1);
    rs_down = zeros(N, 1);
    rs_up(1) = mean(up_moves(1:min(span, N)));
    rs_down(1) = mean(down_moves(1:min(span, N)));
    for t = 2:N
        rs_up(t) = alpha * up_moves(t) + (1 - alpha) * rs_up(t-1);
        rs_down(t) = alpha * down_moves(t) + (1 - alpha) * rs_down(t-1);
    end
    rs = rs_up ./ (rs_down + 1e-10);
    rsi_out = (100 - (100 ./ (1 + rs))) / 100;
end

function bb_dist = calc_bb_dist(prices, span)
    sma = movmean(prices, [span-1 0]);
    sdev = movstd(prices, [span-1 0]);
    bb_dist = (prices - sma) ./ (2 * sdev + 1e-8);
end

function natr = calc_natr(log_returns, span)
    natr = movmean(abs(log_returns), [span-1 0]);
end

function macd_hist = calc_macd_hist(prices, fast_span, slow_span, sig_span)
    N = length(prices);
    alpha_fast = 2 / (fast_span + 1);
    alpha_slow = 2 / (slow_span + 1);
    alpha_sig = 2 / (sig_span + 1);
    
    ema_fast = zeros(N, 1);
    ema_slow = zeros(N, 1);
    macd_sig = zeros(N, 1);
    ema_fast(1) = prices(1);
    ema_slow(1) = prices(1);
    
    for t = 2:N
        ema_fast(t) = alpha_fast * prices(t) + (1 - alpha_fast) * ema_fast(t-1);
        ema_slow(t) = alpha_slow * prices(t) + (1 - alpha_slow) * ema_slow(t-1);
    end
    macd = ema_fast - ema_slow;
    macd_sig(1) = macd(1);
    for t = 2:N
        macd_sig(t) = alpha_sig * macd(t) + (1 - alpha_sig) * macd_sig(t-1);
    end
    macd_hist = (macd - macd_sig) ./ (prices + 1e-10);
end

function dd = calc_drawdown(prices, span)
    rolling_max = movmax(prices, [span-1 0]);
    dd = (prices - rolling_max) ./ (rolling_max + 1e-10);
end

function slope = calc_ema_slope(prices, span)
    N = length(prices);
    alpha = 2 / (span + 1);
    ema = zeros(N, 1);
    ema(1) = prices(1);
    for t = 2:N
        ema(t) = alpha * prices(t) + (1 - alpha) * ema(t-1);
    end
    slope = [0; diff(ema)] ./ (ema + 1e-10);
end

function speed = calc_price_speed(prices, span, ewma_vol)
    ret = [zeros(span, 1); log(prices(span+1:end) ./ prices(1:end-span))];
    speed = ret ./ (ewma_vol + 1e-8);
end



function skew = calc_return_skewness(log_returns, span)
    N = length(log_returns);
    skew = zeros(N, 1);
    for t = span:N
        window = log_returns(t-span+1 : t);
        mu = mean(window);
        sigma = std(window, 1) + 1e-8;
        skew(t) = mean((window - mu).^3) / (sigma^3 + 1e-8);
    end
end

function ema = calc_ema(prices, span)
    N = length(prices);
    alpha = 2 / (span + 1);
    ema = zeros(N, 1);
    ema(1) = prices(1);
    for t = 2:N
        ema(t) = alpha * prices(t) + (1 - alpha) * ema(t-1);
    end
end

function kurt = calc_return_kurtosis(log_returns, span)
    N = length(log_returns);
    kurt = zeros(N, 1);
    for t = span:N
        window = log_returns(t-span+1 : t);
        mu = mean(window);
        sigma = std(window, 1) + 1e-8;
        kurt(t) = mean((window - mu).^4) / (sigma^4 + 1e-8);
    end
end

function dema_slope = calc_dema_slope(prices, span)
    ema1 = calc_ema(prices, span);
    ema2 = calc_ema(ema1, span);
    dema = 2 * ema1 - ema2;
    dema_slope = [0; diff(dema)] ./ (dema + 1e-10);
end

function tema_slope = calc_tema_slope(prices, span)
    ema1 = calc_ema(prices, span);
    ema2 = calc_ema(ema1, span);
    ema3 = calc_ema(ema2, span);
    tema = 3 * ema1 - 3 * ema2 + ema3;
    tema_slope = [0; diff(tema)] ./ (tema + 1e-10);
end

function hma_slope = calc_hma_slope(prices, span)
    wma_half = calc_wma(prices, floor(span/2));
    wma_full = calc_wma(prices, span);
    hma_raw = 2 * wma_half - wma_full;
    hma = calc_wma(hma_raw, floor(sqrt(span)));
    hma_slope = [0; diff(hma)] ./ (hma + 1e-10);
end

function wma = calc_wma(prices, span)
    N = length(prices);
    wma = zeros(N, 1);
    weights = (1:span)';
    w_sum = sum(weights);
    for t = span:N
        wma(t) = sum(prices(t-span+1 : t) .* weights) / w_sum;
    end
    wma(1:span-1) = prices(1:span-1);
end

function kama_slope = calc_kama_slope(prices, span)
    N = length(prices);
    kama = zeros(N, 1);
    kama(1:span) = prices(1:span);
    fast_sc = 2 / (2 + 1);
    slow_sc = 2 / (30 + 1);
    for t = span+1:N
        change = abs(prices(t) - prices(t-span));
        volatility = sum(abs(diff(prices(t-span:t))));
        if volatility > 1e-8
            er = change / volatility;
        else
            er = 0;
        end
        sc = (er * (fast_sc - slow_sc) + slow_sc)^2;
        kama(t) = kama(t-1) + sc * (prices(t) - kama(t-1));
    end
    kama_slope = [0; diff(kama)] ./ (kama + 1e-10);
end

function rsi_roc = calc_rsi_roc(prices, rsi_span, roc_span)
    rsi_val = calc_rsi_norm(prices, rsi_span);
    rsi_roc = [zeros(roc_span, 1); diff(rsi_val, roc_span)];
end

function rsi_vol = calc_rsi_vol(prices, rsi_span, vol_span)
    rsi_val = calc_rsi_norm(prices, rsi_span);
    rsi_vol = movstd(rsi_val, [vol_span-1 0]);
end

function ac = calc_autocorr(log_returns, span)
    N = length(log_returns);
    ac = zeros(N, 1);
    for t = span+1:N
        w1 = log_returns(t-span : t-1);
        w2 = log_returns(t-span+1 : t);
        m1 = mean(w1); m2 = mean(w2);
        std1 = std(w1) + 1e-8; std2 = std(w2) + 1e-8;
        ac(t) = mean((w1 - m1) .* (w2 - m2)) / (std1 * std2 + 1e-8);
    end
end

function accel = calc_ema_accel_local(prices, span)
    N = length(prices);
    alpha = 2 / (span + 1);
    ema = zeros(N, 1);
    ema(1) = prices(1);
    for t = 2:N
        ema(t) = alpha * prices(t) + (1 - alpha) * ema(t-1);
    end
    ema_speed = [0; diff(ema)] ./ (ema + 1e-10);
    ema_accel = [0; diff(ema_speed)];
    accel = ema_accel ./ (movstd(ema_speed, [20 0]) + 1e-10);
end

function frama = calc_frama_local(prices, span)
    N = length(prices);
    frama = zeros(N, 1);
    frama(1:span) = prices(1:span);
    for t = span:N
        window = prices(t-span+1:t);
        half = floor(span/2);
        N1 = (max(window(1:half)) - min(window(1:half))) / half;
        N2 = (max(window(half+1:end)) - min(window(half+1:end))) / half;
        N3 = (max(window) - min(window)) / span;
        if N1 + N2 > 0 && N3 > 0
            D = (log(N1 + N2) - log(N3)) / log(2);
        else
            D = 1;
        end
        alpha = exp(-4.6 * (D - 1));
        alpha = max(0.01, min(1.0, alpha));
        frama(t) = alpha * prices(t) + (1 - alpha) * frama(max(1, t-1));
    end
end

function fisher = calc_ehlers_fisher_local(prices, span)
    N = length(prices);
    fisher = zeros(N, 1);
    val = zeros(N, 1);
    for t = span:N
        window = prices(t-span+1 : t);
        min_p = min(window);
        max_p = max(window);
        if max_p > min_p
            x = (prices(t) - min_p) / (max_p - min_p);
        else
            x = 0.5;
        end
        raw = 2 * (x - 0.5);
        val(t) = 0.33 * raw + 0.67 * val(max(1, t-1));
        val(t) = min(max(val(t), -0.999), 0.999);
        fisher(t) = 0.5 * log((1 + val(t)) / (1 - val(t) + 1e-10)) + 0.5 * fisher(max(1, t-1));
    end
end

function ss = calc_supersmoother_local(prices, period)
    N = length(prices);
    ss = zeros(N, 1);
    ss(1:min(2, N)) = prices(1:min(2, N));
    a1 = exp(-1.414 * pi / period);
    b1 = 2 * a1 * cos(1.414 * pi / period);
    c2 = b1;
    c3 = -a1 * a1;
    c1 = 1 - c2 - c3;
    for t = 3:N
        ss(t) = c1 * 0.5 * (prices(t) + prices(t-1)) + c2 * ss(t-1) + c3 * ss(t-2);
    end
end

function cycle_norm = calc_dominant_cycle_local(prices)
    N = length(prices);
    cycle_norm = zeros(N, 1);
    smooth = zeros(N, 1);
    detrender = zeros(N, 1);
    period = zeros(N, 1);
    I1 = zeros(N, 1);
    Q1 = zeros(N, 1);
    jI = zeros(N, 1);
    jQ = zeros(N, 1);
    I2 = zeros(N, 1);
    Q2 = zeros(N, 1);
    Re = zeros(N, 1);
    Im = zeros(N, 1);
    
    period(1:min(12, N)) = 15.0;
    
    for t = 13:N
        smooth(t) = (4*prices(t) + 3*prices(t-1) + 2*prices(t-2) + prices(t-3)) / 10;
        prev_p = period(t-1);
        adj = 0.075 * prev_p + 0.54;
        
        detrender(t) = (0.0962*smooth(t) + 0.5769*smooth(t-2) - 0.5769*smooth(t-4) - 0.0962*smooth(t-6)) * adj;
        
        Q1(t) = (0.0962*detrender(t) + 0.5769*detrender(t-2) - 0.5769*detrender(t-4) - 0.0962*detrender(t-6)) * adj;
        I1(t) = detrender(t-3);
        
        jI(t) = (0.0962*I1(t) + 0.5769*I1(t-2) - 0.5769*I1(t-4) - 0.0962*I1(t-6)) * adj;
        jQ(t) = (0.0962*Q1(t) + 0.5769*Q1(t-2) - 0.5769*Q1(t-4) - 0.0962*Q1(t-6)) * adj;
        
        % Phasor addition for smoothing
        I2_raw = I1(t) - jQ(t);
        Q2_raw = Q1(t) + jI(t);
        
        I2(t) = 0.2 * I2_raw + 0.8 * I2(t-1);
        Q2(t) = 0.2 * Q2_raw + 0.8 * Q2(t-1);
        
        % Homodyne Discriminator: complex multiply with conjugate of previous bar
        Re_raw = I2(t) * I2(t-1) + Q2(t) * Q2(t-1);
        Im_raw = I2(t) * Q2(t-1) - Q2(t) * I2(t-1);
        
        Re(t) = 0.2 * Re_raw + 0.8 * Re(t-1);
        Im(t) = 0.2 * Im_raw + 0.8 * Im(t-1);
        
        if abs(Im(t)) > 1e-6 && abs(Re(t)) > 1e-6
            dp = atan(abs(Im(t) / Re(t)));
            if dp > 0.001
                inst_p = (2 * pi) / dp;
            else
                inst_p = prev_p;
            end
        else
            inst_p = prev_p;
        end
        
        inst_p = max(6.0, min(60.0, inst_p));
        period(t) = 0.2 * inst_p + 0.8 * prev_p;
        cycle_norm(t) = (period(t) - 6.0) / (60.0 - 6.0);
    end
end

function tsi = calc_tsi_local(prices, r, s)
    N = length(prices);
    diff_p = [0; diff(prices)];
    abs_diff = abs(diff_p);
    alpha_r = 2 / (r + 1);
    alpha_s = 2 / (s + 1);
    
    ema_diff1 = zeros(N, 1);
    ema_abs1  = zeros(N, 1);
    for t = 2:N
        ema_diff1(t) = alpha_r * diff_p(t) + (1 - alpha_r) * ema_diff1(t-1);
        ema_abs1(t)  = alpha_r * abs_diff(t) + (1 - alpha_r) * ema_abs1(t-1);
    end
    
    ema_diff2 = zeros(N, 1);
    ema_abs2  = zeros(N, 1);
    for t = 2:N
        ema_diff2(t) = alpha_s * ema_diff1(t) + (1 - alpha_s) * ema_diff2(t-1);
        ema_abs2(t)  = alpha_s * ema_abs1(t)  + (1 - alpha_s) * ema_abs2(t-1);
    end
    tsi = ema_diff2 ./ (ema_abs2 + 1e-10);
end

function stoch = calc_stoch_local(prices, span)
    min_p = movmin(prices, [span-1 0]);
    max_p = movmax(prices, [span-1 0]);
    stoch = (prices - min_p) ./ (max_p - min_p + 1e-8);
end

function mom_sharpe = calc_mom_sharpe_local(prices, span, ewma_vol)
    N = length(prices);
    ret = zeros(N, 1);
    ret(span+1:end) = log(prices(span+1:end) ./ prices(1:end-span));
    mom_sharpe = ret ./ (ewma_vol * sqrt(span) + 1e-8);
end

function coppock = calc_coppock_local(prices)
    N = length(prices);
    roc14 = zeros(N, 1);
    roc11 = zeros(N, 1);
    roc14(15:end) = (prices(15:end) - prices(1:end-14)) ./ (prices(1:end-14) + 1e-10);
    roc11(12:end) = (prices(12:end) - prices(1:end-11)) ./ (prices(1:end-11) + 1e-10);
    combined = roc14 + roc11;
    coppock = calc_wma(combined, 10);
end

function alma = calc_alma_local(prices, span, offset, sigma)
    N = length(prices);
    alma = zeros(N, 1);
    m = floor(offset * (span - 1));
    s = span / sigma;
    w = exp(-((0:span-1)' - m).^2 / (2 * s * s));
    w = w / sum(w);
    for t = span:N
        alma(t) = sum(prices(t-span+1 : t) .* w);
    end
    alma(1:span-1) = prices(1:span-1);
end

function pos = calc_donchian_pos_local(prices, span)
    min_p = movmin(prices, [span-1 0]);
    max_p = movmax(prices, [span-1 0]);
    mid_p = 0.5 * (max_p + min_p);
    half_range = 0.5 * (max_p - min_p) + 1e-8;
    pos = (prices - mid_p) ./ half_range;
end

function asym = calc_vol_asymmetry_local(log_returns, span)
    down_sq = min(log_returns, 0).^2;
    up_sq   = max(log_returns, 0).^2;
    down_std = sqrt(movmean(down_sq, [span-1 0]));
    up_std   = sqrt(movmean(up_sq, [span-1 0]));
    asym = (down_std - up_std) ./ (down_std + up_std + 1e-10);
end

function ulcer = calc_ulcer_index_local(prices, span)
    rolling_max = movmax(prices, [span-1 0]);
    dd_pct = 100 * (prices - rolling_max) ./ (rolling_max + 1e-10);
    ulcer = sqrt(movmean(dd_pct.^2, [span-1 0])) / 100;
end

function ratio = calc_iqr_vol_ratio_local(log_returns, span)
    N = length(log_returns);
    ratio = zeros(N, 1);
    for t = span:N
        w = log_returns(t-span+1 : t);
        iqr_val = iqr(w);
        sdev = std(w) + 1e-10;
        ratio(t) = iqr_val / (1.349 * sdev);
    end
end

function garch_proxy = calc_garch_proxy_local(log_returns, ewma_vol)
    N = length(log_returns);
    cond_var = zeros(N, 1);
    cond_var(1) = ewma_vol(1)^2;
    % Long-run variance is an EXPANDING mean over returns up to t-1 (a full-sample mean would leak future returns).
    mean_sq = cumsum(log_returns.^2) ./ (1:N)';
    alpha = 0.10;
    beta = 0.85;
    for t = 2:N
        omega_t = 0.05 * mean_sq(t-1);
        cond_var(t) = omega_t + alpha * (log_returns(t-1)^2) + beta * cond_var(t-1);
    end
    garch_vol = sqrt(cond_var);
    garch_proxy = (garch_vol - ewma_vol) ./ (ewma_vol + 1e-8);
end

function alpha_dfa = calc_dfa_proxy_local(log_returns, span)
    N = length(log_returns);
    alpha_dfa = zeros(N, 1);
    x = (1:span)';
    x_mat = [ones(span, 1), x];
    for t = span:N
        y = cumsum(log_returns(t-span+1 : t) - mean(log_returns(t-span+1 : t)));
        b = (x_mat' * x_mat) \ (x_mat' * y);
        trend = x_mat * b;
        residual = y - trend;
        F = sqrt(mean(residual.^2)) + 1e-10;
        S = std(y) + 1e-10;
        alpha_dfa(t) = log(F / S + 1e-10) / log(span);
    end
end

function sampen = calc_sampen_proxy_local(log_returns, span)
    N = length(log_returns);
    sampen = zeros(N, 1);
    m_dim = 2;
    for t = span:N
        w = log_returns(t-span+1 : t);
        r_tol = 0.2 * std(w) + 1e-8;
        count2 = 0;
        count3 = 0;
        for i = 1:span-m_dim
            for j = i+1:span-m_dim+1
                d2 = max(abs(w(i:i+1) - w(j:j+1)));
                if d2 <= r_tol
                    count2 = count2 + 1;
                    if i <= span-m_dim && j <= span-m_dim && abs(w(i+2) - w(j+2)) <= r_tol
                        count3 = count3 + 1;
                    end
                end
            end
        end
        if count2 > 0 && count3 > 0
            sampen(t) = -log(count3 / count2);
        else
            sampen(t) = 0.5;
        end
    end
end

function v_rsi = calc_vol_weighted_rsi_local(prices, ewma_vol, span)
    N = length(prices);
    alpha = 1 / span;
    delta = [0; diff(prices)];
    vol_weights = ewma_vol ./ (mean(ewma_vol) + 1e-8);
    up_moves = max(delta, 0) .* vol_weights;
    down_moves = abs(min(delta, 0)) .* vol_weights;
    rs_up = zeros(N, 1);
    rs_down = zeros(N, 1);
    rs_up(1) = mean(up_moves(1:min(span, N)));
    rs_down(1) = mean(down_moves(1:min(span, N)));
    for t = 2:N
        rs_up(t) = alpha * up_moves(t) + (1 - alpha) * rs_up(t-1);
        rs_down(t) = alpha * down_moves(t) + (1 - alpha) * rs_down(t-1);
    end
    rs = rs_up ./ (rs_down + 1e-10);
    v_rsi = (100 - (100 ./ (1 + rs))) / 100;
end

function v_macd_hist = calc_vol_weighted_macd_local(prices, ewma_vol, fast_span, slow_span, sig_span)
    N = length(prices);
    vol_w = ewma_vol ./ (mean(ewma_vol) + 1e-8);
    weighted_p = prices .* vol_w;
    alpha_fast = 2 / (fast_span + 1);
    alpha_slow = 2 / (slow_span + 1);
    alpha_sig  = 2 / (sig_span + 1);
    ema_fast = zeros(N, 1);
    ema_slow = zeros(N, 1);
    ema_w_fast = zeros(N, 1);
    ema_w_slow = zeros(N, 1);
    ema_fast(1) = weighted_p(1);
    ema_slow(1) = weighted_p(1);
    ema_w_fast(1) = vol_w(1);
    ema_w_slow(1) = vol_w(1);
    for t = 2:N
        ema_fast(t) = alpha_fast * weighted_p(t) + (1 - alpha_fast) * ema_fast(t-1);
        ema_slow(t) = alpha_slow * weighted_p(t) + (1 - alpha_slow) * ema_slow(t-1);
        ema_w_fast(t) = alpha_fast * vol_w(t) + (1 - alpha_fast) * ema_w_fast(t-1);
        ema_w_slow(t) = alpha_slow * vol_w(t) + (1 - alpha_slow) * ema_w_slow(t-1);
    end
    vw_fast = ema_fast ./ (ema_w_fast + 1e-10);
    vw_slow = ema_slow ./ (ema_w_slow + 1e-10);
    macd_val = vw_fast - vw_slow;
    macd_sig = zeros(N, 1);
    macd_sig(1) = macd_val(1);
    for t = 2:N
        macd_sig(t) = alpha_sig * macd_val(t) + (1 - alpha_sig) * macd_sig(t-1);
    end
    v_macd_hist = (macd_val - macd_sig) ./ (prices + 1e-10);
end

function mfi_out = calc_mfi_local(pos_mf, neg_mf, span)
    pos_sum = movsum(pos_mf, [span-1 0]);
    neg_sum = movsum(neg_mf, [span-1 0]);
    mr = pos_sum ./ (neg_sum + 1e-10);
    mfi = 100 - (100 ./ (1 + mr));
    mfi_out = mfi / 100;
end
