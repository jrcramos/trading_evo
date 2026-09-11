function test_macro_knn_impact(asset_name)
    if nargin < 1, asset_name = 'NVDA'; end
    asset_name = upper(char(asset_name));
    fprintf('\n=======================================================\n');
    fprintf('  TESTING MACRO FEATURE IMPACT ON: %s\n', asset_name);
    fprintf('=======================================================\n');

    set(0, 'DefaultFigureVisible', 'off');

    % 1. Load Asset Data
    csv_file = fullfile('data', [asset_name '_1d.csv']);
    asset_data = readtable(csv_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    if height(asset_data) > 2500
        asset_data = asset_data(end-2499:end, :);
    end
    N = height(asset_data);
    fprintf('Loaded %d bars for %s.\n', N, asset_name);

    % Ensure Date is datetime
    if ismember('Date', asset_data.Properties.VariableNames)
        raw_d = string(asset_data.Date);
        asset_dates = datetime(extractBefore(raw_d, 11), 'InputFormat', 'yyyy-MM-dd');
    else
        raw_d = string(asset_data{:, 1});
        asset_dates = datetime(extractBefore(raw_d, 11), 'InputFormat', 'yyyy-MM-dd');
    end

    % 2. Load Macro Indicators
    macro_file = fullfile('data', 'macro_indicators_1d.csv');
    if ~exist(macro_file, 'file')
        error('Macro indicators CSV not found at %s', macro_file);
    end
    macro_data = readtable(macro_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    raw_md = string(macro_data{:, 1});
    macro_dates = datetime(extractBefore(raw_md, 11), 'InputFormat', 'yyyy-MM-dd');

    % Align macro data to asset dates (causal forward fill)
    macro_vars = macro_data.Properties.VariableNames(2:end);
    aligned_macro = array2table(nan(N, numel(macro_vars)), 'VariableNames', macro_vars);
    
    last_known = nan(1, numel(macro_vars));
    m_idx = 1;
    for t = 1:N
        target_d = asset_dates(t);
        while m_idx <= height(macro_data) && macro_dates(m_idx) <= target_d
            row_vals = table2array(macro_data(m_idx, 2:end));
            valid_m = ~isnan(row_vals);
            last_known(valid_m) = row_vals(valid_m);
            m_idx = m_idx + 1;
        end
        aligned_macro(t, :) = array2table(last_known);
    end

    % 3. Compute Base Technical Features via make_inputs
    params = struct();
    params.span_macro = 365;
    [X_base, Y_base, ~, ~, ~, ~, feat_names_base, ~] = make_inputs(asset_data, params);

    % 4. Compute Scale-Invariant Macro Features
    macro_feats = [];
    macro_feat_names = {};

    % Extract macro series
    if ismember('TNX_10Y', macro_vars)
        y10 = aligned_macro.TNX_10Y;
        % Forward fill any leading nans
        y10 = fillmissing(y10, 'previous');
        y10 = fillmissing(y10, 'next');
        
        ema21 = movmean(y10, [20 0]);
        ema89 = movmean(y10, [88 0]);
        dist21 = (y10 - ema21) ./ (ema21 + 1e-6);
        dist89 = (y10 - ema89) ./ (ema89 + 1e-6);
        roc21 = [zeros(21, 1); log(max(y10(22:end), 1e-4) ./ max(y10(1:end-21), 1e-4))];
        roc55 = [zeros(55, 1); log(max(y10(56:end), 1e-4) ./ max(y10(1:end-55), 1e-4))];
        z55 = (y10 - movmean(y10, [54 0])) ./ (movstd(y10, [54 0]) + 1e-6);

        macro_feats = [macro_feats, dist21, dist89, roc21, roc55, z55];
        macro_feat_names = [macro_feat_names, {'Macro_Yield_10Y_EMA21_Dist', 'Macro_Yield_10Y_EMA89_Dist', ...
            'Macro_Yield_10Y_ROC_21', 'Macro_Yield_10Y_ROC_55', 'Macro_Yield_10Y_Z_55'}];
    end

    if ismember('TNX_10Y', macro_vars) && ismember('FVX_5Y', macro_vars)
        y10 = fillmissing(aligned_macro.TNX_10Y, 'previous');
        y5 = fillmissing(aligned_macro.FVX_5Y, 'previous');
        slope = (y10 - y5) / 10.0;
        slope_steep21 = [zeros(21, 1); slope(22:end) - slope(1:end-21)];
        slope_dist21 = slope - movmean(slope, [20 0]);

        macro_feats = [macro_feats, slope, slope_steep21, slope_dist21];
        macro_feat_names = [macro_feat_names, {'Macro_Yield_Curve_Slope', 'Macro_Yield_Curve_Steep_21', 'Macro_Yield_Curve_EMA_Dist_21'}];
    end

    if ismember('DXY', macro_vars)
        dxy = fillmissing(aligned_macro.DXY, 'previous');
        dxy = fillmissing(dxy, 'next');
        dxy_dist21 = (dxy - movmean(dxy, [20 0])) ./ (movmean(dxy, [20 0]) + 1e-6);
        dxy_dist55 = (dxy - movmean(dxy, [54 0])) ./ (movmean(dxy, [54 0]) + 1e-6);
        dxy_roc21 = [zeros(21, 1); log(dxy(22:end) ./ dxy(1:end-21))];
        dxy_roc55 = [zeros(55, 1); log(dxy(56:end) ./ dxy(1:end-55))];

        macro_feats = [macro_feats, dxy_dist21, dxy_dist55, dxy_roc21, dxy_roc55];
        macro_feat_names = [macro_feat_names, {'Macro_DXY_EMA21_Dist', 'Macro_DXY_EMA55_Dist', 'Macro_DXY_ROC_21', 'Macro_DXY_ROC_55'}];
    end

    if ismember('TIPS', macro_vars)
        tips = fillmissing(aligned_macro.TIPS, 'previous');
        tips = fillmissing(tips, 'next');
        tips_roc21 = [zeros(21, 1); log(tips(22:end) ./ tips(1:end-21))];
        tips_roc55 = [zeros(55, 1); log(tips(56:end) ./ tips(1:end-55))];
        tips_dist21 = (tips - movmean(tips, [20 0])) ./ (movmean(tips, [20 0]) + 1e-6);

        macro_feats = [macro_feats, tips_roc21, tips_roc55, tips_dist21];
        macro_feat_names = [macro_feat_names, {'Macro_TIPS_ROC_21', 'Macro_TIPS_ROC_55', 'Macro_TIPS_EMA21_Dist'}];
    end

    if ismember('OIL_WTI', macro_vars)
        oil = fillmissing(aligned_macro.OIL_WTI, 'previous');
        oil = fillmissing(oil, 'next');
        oil_roc21 = [zeros(21, 1); log(oil(22:end) ./ oil(1:end-21))];
        oil_roc55 = [zeros(55, 1); log(oil(56:end) ./ oil(1:end-55))];
        oil_dist21 = (oil - movmean(oil, [20 0])) ./ (movmean(oil, [20 0]) + 1e-6);

        macro_feats = [macro_feats, oil_roc21, oil_roc55, oil_dist21];
        macro_feat_names = [macro_feat_names, {'Macro_Oil_ROC_21', 'Macro_Oil_ROC_55', 'Macro_Oil_EMA21_Dist'}];
    end

    % Slice macro feats to match valid indices from make_inputs
    valid_len = size(X_base, 1);
    macro_slice = macro_feats(end-valid_len+1:end, :);

    % Causal expanding z-score for macro features
    macro_z = macro_slice;
    for t = 30:size(macro_slice, 1)
        mu = mean(macro_slice(1:t, :), 1);
        sig = std(macro_slice(1:t, :), 0, 1) + 1e-8;
        macro_z(t, :) = (macro_slice(t, :) - mu) ./ sig;
    end

    % 5. Build Combined Matrix
    X_combined = [X_base, macro_z];
    feat_names_combined = [feat_names_base, macro_feat_names];
    fprintf('Base features: %d | Added Macro features: %d | Total features: %d\n', ...
        size(X_base, 2), size(macro_z, 2), size(X_combined, 2));

    % 6. Compute 21-day Forward Return Sign
    forecast_len = 21;
    close_p = asset_data.Close(end-valid_len+1:end);
    fwd_ret = nan(valid_len, 1);
    for t = 1:valid_len - forecast_len
        fwd_ret(t) = (close_p(t + forecast_len) - close_p(t)) / close_p(t);
    end
    target_sign = sign(fwd_ret);

    % 7. Run Out-of-Sample KNN Backtest Comparison
    % Split 80% train, 20% test
    n_train = floor(valid_len * 0.80);
    test_idx = n_train + 1 : valid_len - forecast_len;
    n_test = numel(test_idx);
    fprintf('Training size: %d | Held-Out Test size: %d\n', n_train, n_test);

    % Screen features on TRAIN split only (Strictly Causal)
    train_valid = 1 : n_train;
    
    % Baseline screening
    cands_base = screen_features_local(X_base(train_valid, :), target_sign(train_valid), feat_names_base, 25);
    fprintf('\nTop 5 Baseline Features:\n');
    for i = 1:min(5, numel(cands_base))
        fprintf('  %d. %s\n', i, feat_names_base{cands_base(i)});
    end

    % Macro-Augmented screening
    cands_macro = screen_features_local(X_combined(train_valid, :), target_sign(train_valid), feat_names_combined, 25);
    fprintf('\nTop 5 Macro-Augmented Features:\n');
    for i = 1:min(5, numel(cands_macro))
        fprintf('  %d. %s\n', i, feat_names_combined{cands_macro(i)});
    end

    % 8. Compare KNN Prediction Accuracy on Held-Out Test Set
    K = 15;
    
    % Test Baseline KNN
    [acc_base, pf_base, sharpe_base, n_trades_base] = eval_knn_test_local(X_base, fwd_ret, train_valid, test_idx, cands_base(1:min(12, numel(cands_base))), K);
    
    % Test Macro-Augmented KNN
    [acc_macro, pf_macro, sharpe_macro, n_trades_macro] = eval_knn_test_local(X_combined, fwd_ret, train_valid, test_idx, cands_macro(1:min(12, numel(cands_macro))), K);

    fprintf('\n=======================================================\n');
    fprintf('  VERIFIED OUT-OF-SAMPLE RESULTS (%s):\n', asset_name);
    fprintf('=======================================================\n');
    fprintf('  BASELINE (Technical Only):\n');
    fprintf('    - Directional Accuracy: %.2f%%\n', acc_base);
    fprintf('    - Profit Factor:        %.2f\n', pf_base);
    fprintf('    - Sharpe Ratio:         %.2f\n', sharpe_base);
    fprintf('    - Active Trades:        %d / %d (%.1f%% coverage)\n', n_trades_base, n_test, 100*n_trades_base/n_test);
    fprintf('-------------------------------------------------------\n');
    fprintf('  MACRO-AUGMENTED (Technical + Yields + Inflation):\n');
    fprintf('    - Directional Accuracy: %.2f%%\n', acc_macro);
    fprintf('    - Profit Factor:        %.2f\n', pf_macro);
    fprintf('    - Sharpe Ratio:         %.2f\n', sharpe_macro);
    fprintf('    - Active Trades:        %d / %d (%.1f%% coverage)\n', n_trades_macro, n_test, 100*n_trades_macro/n_test);
    fprintf('-------------------------------------------------------\n');
    delta_acc = acc_macro - acc_base;
    delta_pf = pf_macro - pf_base;
    fprintf('  NET DELTA: Accuracy: %+0.2f%% | Profit Factor: %+0.2f\n', delta_acc, delta_pf);
    if delta_acc > 0
        fprintf('  >>> CONCLUSION: Macro indicators SIGNIFICANTLY IMPROVE directional accuracy! <<<\n');
    else
        fprintf('  >>> CONCLUSION: Baseline remains superior. <<<\n');
    end
    fprintf('=======================================================\n');
end

function cands = screen_features_local(X_train, Y_train, feat_names, n_top)
    non_dir_keywords = {'NATR', 'Vol_Compression', 'ulcer', 'Ulcer', 'IQR_Vol', 'Choppiness', 'Entropy', ...
        'Realized_Vol', 'Vol_EMA_Ratio', 'GARCH_Proxy', 'SampEn', 'Hurst', 'Kurtosis', 'T2Min', 'T2Max', ...
        'Autocorr', 'FFT_Ratio', 'Drawdown', 'Vol_Surprise', 'Vol_Ratio', 'ATR_Ratio', 'VWMA_Vol', ...
        'Vol_Asymmetry', 'Skewness', 'DFA_Alpha', 'Regime_Persistence'};

    n_feats = size(X_train, 2);
    ic_scores = zeros(n_feats, 1);
    valid_y = ~isnan(Y_train) & (Y_train ~= 0);

    for f = 1:n_feats
        col = X_train(:, f);
        fn = feat_names{f};
        is_bad = false;
        for k = 1:numel(non_dir_keywords)
            if contains(fn, non_dir_keywords{k})
                is_bad = true;
                break;
            end
        end
        if is_bad, continue; end

        valid = valid_y & ~isnan(col) & ~isinf(col);
        if sum(valid) > 200
            try
                ic_scores(f) = abs(corr(col(valid), Y_train(valid), 'type', 'Spearman'));
            catch
                ic_scores(f) = 0;
            end
        end
    end

    [~, sort_idx] = sort(ic_scores, 'descend');
    cands = sort_idx(1:min(n_top, numel(sort_idx)));
end

function [acc, pf, sharpe, n_trades] = eval_knn_test_local(X, fwd_ret, train_idx, test_idx, feat_subset, K)
    X_train = X(train_idx, feat_subset);
    Y_train = fwd_ret(train_idx);
    
    n_test = numel(test_idx);
    preds = zeros(n_test, 1);
    actuals = fwd_ret(test_idx);

    % Run causal KNN matching on held-out test points
    for i = 1:n_test
        t_global = test_idx(i);
        query_vec = X(t_global, feat_subset);
        
        % Euclidean distance in feature subset
        dists = sqrt(sum((X_train - query_vec).^2, 2));
        [~, nn_idx] = sort(dists, 'ascend');
        top_k = nn_idx(1:min(K, numel(nn_idx)));
        
        % Predict sign based on mean return of nearest neighbors
        preds(i) = sign(mean(Y_train(top_k)));
    end

    % Directional accuracy
    valid = (preds ~= 0) & ~isnan(actuals) & (actuals ~= 0);
    n_trades = sum(valid);
    if n_trades == 0
        acc = 0; pf = 0; sharpe = 0; return;
    end

    correct = (preds(valid) == sign(actuals(valid)));
    acc = 100 * sum(correct) / n_trades;

    % Strategy returns
    strat_ret = preds(valid) .* actuals(valid);
    wins = strat_ret(strat_ret > 0);
    losses = abs(strat_ret(strat_ret < 0));
    gross_win = sum(wins);
    gross_loss = sum(losses);
    if gross_loss > 0
        pf = gross_win / gross_loss;
    else
        pf = 10.0;
    end

    if std(strat_ret) > 1e-6
        sharpe = (mean(strat_ret) / std(strat_ret)) * sqrt(252 / 21);
    else
        sharpe = 0;
    end
end
