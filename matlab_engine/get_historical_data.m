% =========================================================================
% get_historical_data.m
% Multi-Exchange Historical Data Downloader & Volume Aggregator (MATLAB)
% 
% Features:
% - Fetch historical OHLCV data from Binance REST API (Primary Price Anchor)
% - Fetch historical BTC volume from Coinbase, Bitfinex, and Kraken
% - Align daily timestamps to UTC 00:00:00
% - Consolidate/sum global spot BTC volume across all active sources
% - Incremental updates (only fetch new candles since last date)
% - Robust offline/fail-safe fallback (network errors log warnings, never crash)
% - Data integrity validation checks
% - High-resolution diagnostic multi-source volume plotting
% =========================================================================

all_figs = findobj('Type', 'figure');
if ~isempty(all_figs)
    for f_idx = 1:length(all_figs)
        if ~strcmp(all_figs(f_idx).Name, 'BTC Forecasting Dashboard')
            close(all_figs(f_idx));
        end
    end
end

% =========================================================================
% Configuration
% =========================================================================
data_dir = 'data';
if ~isfolder(data_dir)
    mkdir(data_dir);
end

symbol_primary = 'BTCUSDT';
interval_to_get = '1d';
start_date_str = '17 Aug, 2017';
start_date = datetime(start_date_str, 'InputFormat', 'dd MMM, yyyy', 'TimeZone', 'UTC');
start_timestamp_ms = int64(posixtime(start_date) * 1000);

if ~exist('asset_name', 'var')
    try
        asset_name = evalin('base', 'asset_name');
    catch
        asset_name = 'BTC';
    end
end
if isempty(asset_name), asset_name = 'BTC'; end
asset_name = upper(char(asset_name));

% The Python data engine owns every daily file, BTC included (core/data_sources.py builds BTC exactly as the downloader
% below did: Binance prices + four-exchange volume). The MATLAB downloader only runs when asked for explicitly
% (matlab_btc_download = true in the base workspace); otherwise BTC is loaded like any other asset.
try
    matlab_btc_download = evalin('base', 'matlab_btc_download');
catch
    matlab_btc_download = false;
end
if strcmp(asset_name, 'BTCUSDT'), asset_name = 'BTC'; end
btc_csv = fullfile(data_dir, 'BTCUSDT_1d.csv');
if strcmp(asset_name, 'BTC') && ~matlab_btc_download && exist(btc_csv, 'file')
    asset_tbl = readtable(btc_csv, detectImportOptions(btc_csv));
    fprintf('Loaded synced BTC data (Binance + four-exchange volume): %d rows.\n', height(asset_tbl));
    return;
end
if ~strcmp(asset_name, 'BTC')
    fprintf('==========================================================\n');
    fprintf('Historical Data Handler for Asset: %s\n', asset_name);
    fprintf('==========================================================\n');
    target_csv = fullfile(data_dir, sprintf('%s_1d.csv', asset_name));
    if ~exist(target_csv, 'file')
        cache_csv = fullfile('..', 'data_cache', sprintf('%s_1d.csv', asset_name));
        if exist(cache_csv, 'file')
            copyfile(cache_csv, target_csv);
            fprintf('Copied dataset from cache to %s\n', target_csv);
        end
    end
    if exist(target_csv, 'file')
        opts = detectImportOptions(target_csv);
        asset_tbl = readtable(target_csv, opts);
        fprintf('Successfully loaded %s historical data: %d rows.\n', asset_name, height(asset_tbl));
        return;
    else
        fprintf('Warning: %s dataset not found. Proceeding with default BTC data.\n', asset_name);
    end
end

fprintf('==========================================================\n');
fprintf('Multi-Source BTC Data Downloader & Volume Aggregator\n');
fprintf('==========================================================\n');
fprintf('Primary Price Anchor: %s (Binance)\n', symbol_primary);
fprintf('Volume Sources: Binance, Coinbase, Bitfinex, Kraken\n');
fprintf('Interval: %s | Start Date: %s\n', interval_to_get, datestr(start_date));
fprintf('==========================================================\n\n');

opt = weboptions('Timeout', 15, 'ContentType', 'json', 'HeaderFields', {'User-Agent', 'Mozilla/5.0'});

% =========================================================================
% 1. Fetch / Update Primary Binance Data
% =========================================================================
fprintf('[1/4] Updating Binance (%s)...\n', symbol_primary);
binance_file = fullfile(data_dir, sprintf('%s_%s.csv', symbol_primary, interval_to_get));
bin_data = fetch_and_update_binance(symbol_primary, interval_to_get, start_timestamp_ms, binance_file, opt);

% =========================================================================
% 2. Fetch / Update Bitfinex Data
% =========================================================================
fprintf('\n[2/4] Updating Bitfinex (tBTCUSD)...\n');
bitfinex_file = fullfile(data_dir, 'BTC_Bitfinex_1d.csv');
bfx_data = fetch_and_update_bitfinex(start_timestamp_ms, bitfinex_file, opt);

% =========================================================================
% 3. Fetch / Update Coinbase Data
% =========================================================================
fprintf('\n[3/4] Updating Coinbase (BTC-USD)...\n');
coinbase_file = fullfile(data_dir, 'BTC_Coinbase_1d.csv');
cb_data = fetch_and_update_coinbase(start_date, coinbase_file, opt);

% =========================================================================
% 4. Fetch / Update Kraken Data
% =========================================================================
fprintf('\n[4/4] Updating Kraken (XXBTZUSD)...\n');
kraken_file = fullfile(data_dir, 'BTC_Kraken_1d.csv');
krk_data = fetch_and_update_kraken(kraken_file, opt);

% =========================================================================
% 5. Align Timestamps and Consolidate Multi-Source Volume
% =========================================================================
fprintf('\n==========================================================\n');
fprintf('CONSOLIDATING MULTI-SOURCE VOLUME\n');
fprintf('==========================================================\n');

if isempty(bin_data) || height(bin_data) == 0
    error('Binance primary dataset could not be loaded or updated.');
end

N = height(bin_data);
bin_dates_str = cellstr(datestr(datetime(bin_data.OpenTime), 'yyyy-mm-dd'));

vol_bin = bin_data.Volume;
vol_bfx = zeros(N, 1);
vol_cb  = zeros(N, 1);
vol_krk = zeros(N, 1);

if ~isempty(bfx_data) && height(bfx_data) > 0
    bfx_dates_str = cellstr(datestr(datetime(bfx_data.OpenTime), 'yyyy-mm-dd'));
    [has_bfx, idx_bfx] = ismember(bin_dates_str, bfx_dates_str);
    vol_bfx(has_bfx) = bfx_data.Volume(idx_bfx(has_bfx));
end

if ~isempty(cb_data) && height(cb_data) > 0
    cb_dates_str = cellstr(datestr(datetime(cb_data.OpenTime), 'yyyy-mm-dd'));
    [has_cb, idx_cb] = ismember(bin_dates_str, cb_dates_str);
    vol_cb(has_cb) = cb_data.Volume(idx_cb(has_cb));
end

if ~isempty(krk_data) && height(krk_data) > 0
    krk_dates_str = cellstr(datestr(datetime(krk_data.OpenTime), 'yyyy-mm-dd'));
    [has_krk, idx_krk] = ismember(bin_dates_str, krk_dates_str);
    vol_krk(has_krk) = krk_data.Volume(idx_krk(has_krk));
end

% Sum up volumes across all active exchanges for each day
vol_consolidated = vol_bin + vol_bfx + vol_cb + vol_krk;

% Assemble combined table
% Backward-compatible: 'Volume' is set to vol_consolidated so all downstream modules instantly use it
combined_table = table(bin_data.OpenTime, bin_data.Open, bin_data.High, bin_data.Low, bin_data.Close, ...
    vol_consolidated, vol_bin, vol_bfx, vol_cb, vol_krk, ...
    'VariableNames', {'OpenTime', 'Open', 'High', 'Low', 'Close', 'Volume', ...
                      'Volume_Binance', 'Volume_Bitfinex', 'Volume_Coinbase', 'Volume_Kraken'});

% Validate consolidated table
validate_data(combined_table, 'Consolidated BTC');

% Save primary file
writetable(combined_table, binance_file);
fprintf('  Successfully saved consolidated data to: %s (%d rows)\n', binance_file, height(combined_table));
fprintf('  Volume breakdown summary:\n');
fprintf('    - Binance Volume:      %.2e BTC\n', sum(vol_bin));
fprintf('    - Bitfinex Volume:     %.2e BTC\n', sum(vol_bfx));
fprintf('    - Coinbase Volume:     %.2e BTC\n', sum(vol_cb));
fprintf('    - Kraken Volume:       %.2e BTC\n', sum(vol_krk));
fprintf('    - Total Consolidated:  %.2e BTC (+%.1f%% volume increase vs single exchange)\n', ...
    sum(vol_consolidated), (sum(vol_consolidated)/max(1, sum(vol_bin)) - 1) * 100);
fprintf('    - Latest Daily Volume (BTC): Bin=%.1f | Bfx=%.1f | Cb=%.1f | Krk=%.1f | Total=%.1f\n', ...
    vol_bin(end), vol_bfx(end), vol_cb(end), vol_krk(end), vol_consolidated(end));

% =========================================================================
% 6. Multi-Source Volume Diagnostics Plotting
% =========================================================================
fprintf('\nGenerating multi-source volume diagnostics plot...\n');
plot_multisource_diagnostics(combined_table);

fprintf('\n==========================================================\n');
fprintf('DATA DOWNLOAD & CONSOLIDATION COMPLETE\n');
fprintf('==========================================================\n\n');


% =========================================================================
% HELPER FUNCTIONS
% =========================================================================

% -------------------------------------------------------------------------
% 1. Binance Updater
% -------------------------------------------------------------------------
function combined = fetch_and_update_binance(symbol, interval, start_ms, output_file, opt)
    existing_data = [];
    actual_start_ms = start_ms;
    interval_ms = 24 * 60 * 60 * 1000;
    overlap_candles = 2;
    
    if isfile(output_file)
        try
            opts = detectImportOptions(output_file);
            existing_data = readtable(output_file, opts);
            % The Python hub may have rewritten the file with the time column named 'Date'.
            if ~ismember('OpenTime', existing_data.Properties.VariableNames) && ismember('Date', existing_data.Properties.VariableNames)
                existing_data = renamevars(existing_data, 'Date', 'OpenTime');
            end
            if height(existing_data) > 0
                last_time = datetime(existing_data.OpenTime(end));
                last_time_ms = int64(posixtime(last_time) * 1000);
                actual_start_ms = max(start_ms, last_time_ms - overlap_candles * interval_ms);
            end
        catch ME
            fprintf('  Could not parse existing Binance file: %s. Re-fetching...\n', ME.message);
            existing_data = [];
        end
    end
    
    try
        new_data = fetch_binance_klines(symbol, interval, actual_start_ms, opt);
    catch ME
        fprintf('  Binance API warning: %s\n', ME.message);
        new_data = [];
    end
    
    if isempty(new_data)
        if ~isempty(existing_data)
            fprintf('  No new Binance candles. Existing data is up to date (%d rows).\n', height(existing_data));
            combined = existing_data;
            return;
        else
            combined = [];
            return;
        end
    end
    
    if ~isempty(existing_data)
        % Strip any extra columns from previous runs to keep standard 6 columns before merge
        req_cols = {'OpenTime', 'Open', 'High', 'Low', 'Close', 'Volume'};
        if all(ismember(req_cols, existing_data.Properties.VariableNames))
            existing_clean = existing_data(:, req_cols);
        else
            existing_clean = existing_data;
        end
        combined = [existing_clean; new_data];
        [~, unique_idx] = unique(cellstr(datestr(datetime(combined.OpenTime), 'yyyy-mm-dd')), 'last');
        combined = combined(sort(unique_idx), :);
        fprintf('  Binance combined: %d rows (last date: %s)\n', height(combined), datestr(combined.OpenTime(end)));
    else
        combined = new_data;
    end
end

function klines_table = fetch_binance_klines(symbol, interval, start_ms, opt)
    base_url = 'https://api.binance.com/api/v3/klines';
    limit_per_request = 1000;
    interval_ms = 24 * 60 * 60 * 1000;
    
    all_klines = table();
    current_start_ms = start_ms;
    
    while true
        query = sprintf('?symbol=%s&interval=%s&startTime=%d&limit=%d', ...
                       symbol, interval, current_start_ms, limit_per_request);
        url = [base_url query];
        
        try
            response = webread(url, opt);
            if isempty(response) || length(response) == 0, break; end
            
            batch = parse_binance_batch(response);
            if isempty(batch) || height(batch) == 0, break; end
            
            if isempty(all_klines)
                all_klines = batch;
            else
                all_klines = [all_klines; batch];
            end
            
            num_c = height(batch);
            if num_c < limit_per_request, break; end
            
            last_t = all_klines.OpenTime(end);
            current_start_ms = int64(posixtime(last_t) * 1000) + interval_ms;
            pause(0.1);
        catch ME
            fprintf('    Binance request error: %s\n', ME.message);
            break;
        end
    end
    klines_table = all_klines;
end

function batch_tbl = parse_binance_batch(response)
    num_candles = length(response);
    open_times = NaT(num_candles, 1);
    opens = zeros(num_candles, 1);
    highs = zeros(num_candles, 1);
    lows = zeros(num_candles, 1);
    closes = zeros(num_candles, 1);
    volumes = zeros(num_candles, 1);
    valid_count = 0;
    
    for i = 1:num_candles
        try
            kline = response{i};
            t_ms = safe_to_double(kline{1});
            o    = safe_to_double(kline{2});
            h    = safe_to_double(kline{3});
            l    = safe_to_double(kline{4});
            c    = safe_to_double(kline{5});
            v    = safe_to_double(kline{6});
            
            if t_ms > 0 && o > 0 && h > 0 && l > 0 && c > 0
                valid_count = valid_count + 1;
                open_times(valid_count) = datetime(t_ms/1000, 'ConvertFrom', 'posixtime');
                opens(valid_count) = o;
                highs(valid_count) = h;
                lows(valid_count) = l;
                closes(valid_count) = c;
                volumes(valid_count) = v;
            end
        catch
            continue;
        end
    end
    
    if valid_count == 0
        batch_tbl = table();
        return;
    end
    
    batch_tbl = table(dateshift(open_times(1:valid_count), 'start', 'day'), ...
                      opens(1:valid_count), highs(1:valid_count), lows(1:valid_count), ...
                      closes(1:valid_count), volumes(1:valid_count), ...
                      'VariableNames', {'OpenTime', 'Open', 'High', 'Low', 'Close', 'Volume'});
end

% -------------------------------------------------------------------------
% 2. Bitfinex Updater
% -------------------------------------------------------------------------
function bfx_all = fetch_and_update_bitfinex(start_timestamp_ms, output_file, opt)
    bfx_all = [];
    curr_start_ms = start_timestamp_ms;
    
    if isfile(output_file)
        try
            opts = detectImportOptions(output_file);
            bfx_existing = readtable(output_file, opts);
            if height(bfx_existing) > 0
                bfx_all = bfx_existing;
                last_t = datetime(bfx_existing.OpenTime(end));
                curr_start_ms = int64(posixtime(last_t) * 1000) - int64(2 * 86400 * 1000); % 2-day overlap
                fprintf('  Existing Bitfinex file: %d rows (updating from %s)\n', height(bfx_existing), datestr(last_t));
            end
        catch
            bfx_all = [];
        end
    end
    
    while true
        url = sprintf('https://api-pub.bitfinex.com/v2/candles/trade:1D:tBTCUSD/hist?limit=1000&start=%d&sort=1', curr_start_ms);
        try
            batch = webread(url, opt);
            if isempty(batch) || size(batch, 1) == 0, break; end
            
            % Bitfinex row format: [MTS, OPEN, CLOSE, HIGH, LOW, VOLUME]
            b_times = datetime(batch(:,1)/1000, 'ConvertFrom', 'posixtime');
            batch_tbl = table(dateshift(b_times, 'start', 'day'), batch(:,2), batch(:,4), batch(:,5), batch(:,3), batch(:,6), ...
                'VariableNames', {'OpenTime', 'Open', 'High', 'Low', 'Close', 'Volume'});
            
            if isempty(bfx_all)
                bfx_all = batch_tbl;
            else
                bfx_all = [bfx_all; batch_tbl];
            end
            
            if height(batch_tbl) < 1000, break; end
            curr_start_ms = int64(posixtime(batch_tbl.OpenTime(end)) * 1000) + int64(86400 * 1000);
            pause(0.2);
        catch ME
            fprintf('  Bitfinex fetch warning: %s\n', ME.message);
            break;
        end
    end
    
    if ~isempty(bfx_all) && height(bfx_all) > 0
        [~, u_idx] = unique(cellstr(datestr(datetime(bfx_all.OpenTime), 'yyyy-mm-dd')), 'last');
        bfx_all = bfx_all(sort(u_idx), :);
        writetable(bfx_all, output_file);
        fprintf('  Bitfinex completed: %d rows (last date: %s)\n', height(bfx_all), datestr(bfx_all.OpenTime(end)));
    end
end

% -------------------------------------------------------------------------
% 3. Coinbase Updater
% -------------------------------------------------------------------------
function cb_all = fetch_and_update_coinbase(start_date, output_file, opt)
    cb_all = [];
    cb_curr_start = start_date;
    
    if isfile(output_file)
        try
            opts = detectImportOptions(output_file);
            cb_existing = readtable(output_file, opts);
            if height(cb_existing) > 0
                cb_all = cb_existing;
                last_t = datetime(cb_existing.OpenTime(end), 'TimeZone', 'UTC');
                cb_curr_start = last_t - days(2);
                fprintf('  Existing Coinbase file: %d rows (updating from %s)\n', height(cb_existing), datestr(last_t));
            end
        catch
            cb_all = [];
        end
    end
    
    now_dt = datetime('now', 'TimeZone', 'UTC');
    chunk_days = 250;
    
    while cb_curr_start < now_dt
        cb_chunk_end = min(cb_curr_start + days(chunk_days), now_dt);
        start_str = char(datetime(cb_curr_start, 'Format', 'yyyy-MM-dd''T''HH:mm:ss''Z'''));
        end_str   = char(datetime(cb_chunk_end, 'Format', 'yyyy-MM-dd''T''HH:mm:ss''Z'''));
        url = sprintf('https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=86400&start=%s&end=%s', start_str, end_str);
        
        try
            batch = webread(url, opt);
            if ~isempty(batch) && size(batch, 1) > 0
                % Coinbase format: [time, low, high, open, close, volume]
                b_times = datetime(batch(:,1), 'ConvertFrom', 'posixtime');
                batch_tbl = table(dateshift(b_times, 'start', 'day'), batch(:,4), batch(:,3), batch(:,2), batch(:,5), batch(:,6), ...
                    'VariableNames', {'OpenTime', 'Open', 'High', 'Low', 'Close', 'Volume'});
                
                if isempty(cb_all)
                    cb_all = batch_tbl;
                else
                    cb_all = [cb_all; batch_tbl];
                end
            end
        catch ME
            fprintf('  Coinbase chunk warning (%s to %s): %s\n', datestr(cb_curr_start), datestr(cb_chunk_end), ME.message);
        end
        
        cb_curr_start = cb_chunk_end;
        pause(0.2);
    end
    
    if ~isempty(cb_all) && height(cb_all) > 0
        [~, u_idx] = unique(cellstr(datestr(datetime(cb_all.OpenTime), 'yyyy-mm-dd')), 'last');
        cb_all = cb_all(sort(u_idx), :);
        writetable(cb_all, output_file);
        fprintf('  Coinbase completed: %d rows (last date: %s)\n', height(cb_all), datestr(cb_all.OpenTime(end)));
    end
end

% -------------------------------------------------------------------------
% 4. Kraken Updater
% -------------------------------------------------------------------------
function krk_tbl = fetch_and_update_kraken(output_file, opt)
    krk_tbl = [];
    krk_existing = [];
    if isfile(output_file)
        try
            opts = detectImportOptions(output_file);
            krk_existing = readtable(output_file, opts);
        catch
            krk_existing = [];
        end
    end
    
    try
        krk_res = webread('https://api.kraken.com/0/public/OHLC?pair=XXBTZUSD&interval=1440', opt);
        krk_raw = krk_res.result.XXBTZUSD;
        if iscell(krk_raw)
            k_times = cellfun(@(x) str2double(string(x{1})), krk_raw);
            k_open  = cellfun(@(x) str2double(string(x{2})), krk_raw);
            k_high  = cellfun(@(x) str2double(string(x{3})), krk_raw);
            k_low   = cellfun(@(x) str2double(string(x{4})), krk_raw);
            k_close = cellfun(@(x) str2double(string(x{5})), krk_raw);
            k_vol   = cellfun(@(x) str2double(string(x{7})), krk_raw);
        else
            k_times = krk_raw(:,1); k_open = krk_raw(:,2); k_high = krk_raw(:,3);
            k_low = krk_raw(:,4); k_close = krk_raw(:,5); k_vol = krk_raw(:,7);
        end
        k_times_dt = datetime(k_times, 'ConvertFrom', 'posixtime');
        batch = table(dateshift(k_times_dt, 'start', 'day'), k_open, k_high, k_low, k_close, k_vol, ...
            'VariableNames', {'OpenTime', 'Open', 'High', 'Low', 'Close', 'Volume'});
        
        if ~isempty(krk_existing) && height(krk_existing) > 0
            krk_tbl = [krk_existing; batch];
        else
            krk_tbl = batch;
        end
        
        [~, u_idx] = unique(cellstr(datestr(datetime(krk_tbl.OpenTime), 'yyyy-mm-dd')), 'last');
        krk_tbl = krk_tbl(sort(u_idx), :);
        writetable(krk_tbl, output_file);
        fprintf('  Kraken completed: %d rows (last date: %s)\n', height(krk_tbl), datestr(krk_tbl.OpenTime(end)));
    catch ME
        fprintf('  Kraken API warning: %s\n', ME.message);
        krk_tbl = krk_existing;
    end
end

% -------------------------------------------------------------------------
% 5. Data Validator
% -------------------------------------------------------------------------
function validate_data(data_table, symbol)
    fprintf('  Validating data for %s...\n', symbol);
    if height(data_table) == 0
        error('Validation error: Table is empty.');
    end
    
    missing_c = sum(ismissing(data_table.Open)) + sum(ismissing(data_table.High)) + ...
                sum(ismissing(data_table.Low)) + sum(ismissing(data_table.Close)) + ...
                sum(ismissing(data_table.Volume));
    if missing_c > 0
        fprintf('    ⚠ Warning: %d missing values detected.\n', missing_c);
    end
    
    high_low_err = sum(data_table.High < data_table.Low);
    if high_low_err > 0
        fprintf('    ⚠ Warning: High < Low in %d rows.\n', high_low_err);
    end
    
    fprintf('    Date range: %s to %s | Total rows: %d\n', ...
        datestr(data_table.OpenTime(1)), datestr(data_table.OpenTime(end)), height(data_table));
    fprintf('    Price range: $%.2f - $%.2f | Latest Close: $%.2f\n', ...
        min(data_table.Low), max(data_table.High), data_table.Close(end));
    fprintf('    ✓ Validation passed\n');
end

% -------------------------------------------------------------------------
% 6. Diagnostics Plotting
% -------------------------------------------------------------------------
function plot_multisource_diagnostics(data)
    fig = figure('Position', [100, 100, 1400, 850], 'Visible', 'off', 'Renderer', 'painters');
    
    % Subplot 1: Price History
    ax1 = subplot(3, 1, 1);
    hold(ax1, 'on');
    plot(ax1, data.OpenTime, data.Close, 'b-', 'LineWidth', 1.8, 'DisplayName', 'BTC Close Price');
    title(ax1, 'Bitcoin Multi-Source Market Overview (Daily)', 'FontSize', 13, 'FontWeight', 'bold');
    ylabel(ax1, 'Price (USD/USDT)', 'FontSize', 11);
    grid(ax1, 'on');
    legend(ax1, 'Location', 'northwest');
    
    % Subplot 2: Multi-Source Volume Breakdown (Log Scale)
    ax2 = subplot(3, 1, 2);
    hold(ax2, 'on');
    plot(ax2, data.OpenTime, max(1, data.Volume_Binance),  'Color', [0.95 0.7 0.0], 'LineWidth', 1.0, 'DisplayName', 'Binance');
    plot(ax2, data.OpenTime, max(1, data.Volume_Coinbase), 'Color', [0.0 0.45 0.85], 'LineWidth', 1.0, 'DisplayName', 'Coinbase');
    plot(ax2, data.OpenTime, max(1, data.Volume_Bitfinex), 'Color', [0.15 0.7 0.3], 'LineWidth', 1.0, 'DisplayName', 'Bitfinex');
    plot(ax2, data.OpenTime, max(1, data.Volume_Kraken),   'Color', [0.6 0.2 0.8], 'LineWidth', 1.0, 'DisplayName', 'Kraken');
    set(ax2, 'YScale', 'log');
    title(ax2, 'Individual Exchange Spot Volume (BTC Base Units, Log Scale)', 'FontSize', 11, 'FontWeight', 'bold');
    ylabel(ax2, 'Volume (BTC)', 'FontSize', 10);
    grid(ax2, 'on');
    legend(ax2, 'Location', 'southwest');
    
    % Subplot 3: Consolidated Global Spot Volume
    ax3 = subplot(3, 1, 3);
    hold(ax3, 'on');
    % Smooth 21-day volume trend
    vol_sma21 = movmean(data.Volume, [20 0]);
    bar(ax3, data.OpenTime, data.Volume, 'FaceColor', [0.65 0.65 0.75], 'EdgeColor', 'none', 'DisplayName', 'Consolidated Daily Volume');
    plot(ax3, data.OpenTime, vol_sma21, 'r-', 'LineWidth', 2.0, 'DisplayName', '21-Day Volume Moving Average');
    title(ax3, 'Consolidated Total Spot BTC Volume (Sum Across All Exchanges)', 'FontSize', 11, 'FontWeight', 'bold');
    ylabel(ax3, 'Total Volume (BTC)', 'FontSize', 10);
    xlabel(ax3, 'Date', 'FontSize', 11);
    grid(ax3, 'on');
    legend(ax3, 'Location', 'northeast');
    
    plot_file = fullfile('data', 'btc_volume_plot.png');
    saveas(fig, plot_file);
    close(fig);
    fprintf('  Saved multi-source diagnostics plot to: %s\n', plot_file);
end

% Safe numeric converter
function val = safe_to_double(x)
    try
        if ischar(x) || isstring(x)
            val = str2double(x);
        elseif iscell(x)
            val = safe_to_double(x{1});
        elseif isnumeric(x)
            val = double(x);
        else
            val = 0;
        end
    catch
        val = 0;
    end
end
