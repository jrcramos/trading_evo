function out = export_studio_indicators(asset_name, data_in)
    % EXPORT_STUDIO_INDICATORS
    % Runs make_inputs(data) natively in MATLAB and exports the exact
    % scale-invariant indicators and price series to data/{asset_name}_studio_indicators.json
    % for pixel-perfect visualization in TradingView Studio.
    
    if nargin < 1 || isempty(asset_name)
        asset_name = 'BTC';
    end
    asset_name = upper(char(asset_name));
    
    if nargin >= 2 && ~isempty(data_in) && istable(data_in)
        data = data_in;
    else
        % Find CSV file
        csv_file = fullfile('data', [asset_name '_1d.csv']);
        if ~exist(csv_file, 'file') && (strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT'))
            csv_file = fullfile('data', 'BTCUSDT_1d.csv');
        end
        if ~exist(csv_file, 'file')
            csv_file = fullfile(pwd, 'data', [asset_name '_1d.csv']);
        end
        if ~exist(csv_file, 'file')
            error('Data CSV not found for asset: %s', asset_name);
        end
        
        % Read CSV with comma delimiter
        try
            opts = detectImportOptions(csv_file, 'Delimiter', ',');
            data = readtable(csv_file, opts);
        catch
            data = readtable(csv_file);
        end
        if ~any(strcmpi(data.Properties.VariableNames, 'Close'))
            data = readtable(csv_file, 'Delimiter', ',');
        end
    end
    
    % Run native make_inputs
    [X, Y, current_volatility, current_prices, actual_prices, target_returns, feature_names, start_price] = make_inputs(data);
    
    N_samples = size(X, 1);
    
    % Extract dates matching valid_idx
    dates = strings(N_samples, 1);
    raw_dates = [];
    vn = data.Properties.VariableNames;
    d_col = find(strcmpi(vn, 'Date') | strcmpi(vn, 'OpenTime') | strcmpi(vn, 'Time'), 1);
    if ~isempty(d_col)
        raw_dates = string(data{:, d_col});
    end
    
    if ~isempty(raw_dates)
        end_idx = start_price + N_samples - 1;
        if end_idx <= length(raw_dates)
            sub_d = raw_dates(start_price : end_idx);
        else
            sub_d = raw_dates(max(1, end-N_samples+1) : end);
        end
        for di = 1:min(length(sub_d), N_samples)
            s = char(sub_d(di));
            if length(s) >= 10
                dates(di) = string(s(1:10));
            else
                dates(di) = string(s);
            end
        end
    end
    
    prices = double(current_prices);
    max_p = max(prices);
    if max_p <= 0, max_p = 1.0; end
    prices_norm = prices ./ max_p;
    
    % Find column indices for key make_inputs features
    function col = get_feat_col(name)
        idx = find(strcmpi(feature_names, name), 1);
        if ~isempty(idx)
            col = double(X(:, idx));
        else
            col = zeros(N_samples, 1);
        end
    end

    rsi_14 = get_feat_col('RSI_norm_14');
    rsi_34 = get_feat_col('RSI_norm_34');
    macro_yr = get_feat_col('Macro_Yearly');
    macro_mo = get_feat_col('Macro_Monthly');
    macd_h = get_feat_col('Momentum_Acceleration');
    bb_d21 = get_feat_col('BB_Dist_21');
    dd_233 = get_feat_col('Drawdown_233');
    natr_21 = get_feat_col('NATR_21');
    
    ed_21 = get_feat_col('EMA_Dist_21');
    ed_55 = get_feat_col('EMA_Dist_55');
    ed_89 = get_feat_col('EMA_Dist_89');
    ed_233 = get_feat_col('EMA_Dist_233');
    
    % Reconstruct price-scale EMAs from scale-invariant EMA_Dist: EMA = P / (1 + Dist)
    ema_21 = prices ./ (1.0 + ed_21);
    ema_55 = prices ./ (1.0 + ed_55);
    ema_89 = prices ./ (1.0 + ed_89);
    ema_233 = prices ./ (1.0 + ed_233);
    
    % Bollinger Bands in dollars: from BB_Dist = (P - SMA) / (2*std)
    % Calculate moving average and bands directly matching make_inputs parameters
    sma_21 = movmean(prices, [20 0]);
    std_21 = movstd(prices, [20 0]);
    bb_up_21 = sma_21 + 2.0 * std_21;
    bb_low_21 = sma_21 - 2.0 * std_21;
    sma_89 = movmean(prices, [88 0]);
    
    % Prepare structured output
    out = struct();
    out.asset = asset_name;
    out.source = 'make_inputs.m';
    out.bars_count = N_samples;
    out.max_price = max_p;
    out.dates = cellstr(dates);
    out.close = prices;
    out.close_norm = prices_norm;
    
    % Indicators structure
    ind = struct();
    
    % Export ALL 200+ scale-invariant features calculated natively by make_inputs.m
    for k = 1:length(feature_names)
        fn = char(feature_names{k});
        col_data = double(X(:, k));
        ind.(fn) = col_data;
        ind.(lower(fn)) = col_data;
    end
    
    % Explicit aliases for classic naming
    ind.macd_hist = macd_h;
    
    % Price-scale overlays
    ind.ema21 = ema_21;
    ind.ema55 = ema_55;
    ind.ema89 = ema_89;
    ind.ema233 = ema_233;
    ind.sma21 = sma_21;
    ind.sma89 = sma_89;
    ind.bb_upper_21 = bb_up_21;
    ind.bb_middle_21 = sma_21;
    ind.bb_lower_21 = bb_low_21;
    
    % Normalized-scale overlays (divided by max_price to share [0, 1] with price_norm)
    ind.ema21_norm = ema_21 ./ max_p;
    ind.ema55_norm = ema_55 ./ max_p;
    ind.ema89_norm = ema_89 ./ max_p;
    ind.ema233_norm = ema_233 ./ max_p;
    ind.bb_upper_21_norm = bb_up_21 ./ max_p;
    ind.bb_lower_21_norm = bb_low_21 ./ max_p;
    
    out.indicators = ind;
    
    % Save JSON
    json_file = fullfile('data', [asset_name '_studio_indicators.json']);
    jstr = jsonencode(out);
    fid = fopen(json_file, 'w');
    if fid ~= -1
        fwrite(fid, jstr, 'char');
        fclose(fid);
        fprintf('[make_inputs] Exported %d bars of indicators to %s\n', N_samples, json_file);
    end
end
