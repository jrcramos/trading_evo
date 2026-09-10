% fast_threshold_analysis.m
% Analyzes how directional accuracy scales with selective thresholds on NVDA, ETH, SP500, etc.

assets = {'ETH', 'NVDA', 'SP500', 'GOLD', 'MSTR', 'JPY_USD', 'BTC'};

for a_idx = 1:length(assets)
    asset_name = assets{a_idx};
    model_file = fullfile('data', [asset_name '_knn_model.mat']);
    if ~isfile(model_file) && strcmp(asset_name, 'BTC')
        model_file = 'knn_model.mat';
    end
    if ~isfile(model_file), continue; end
    
    data_file = fullfile('data', [asset_name '_1d.csv']);
    if ~isfile(data_file) && strcmp(asset_name, 'BTC')
        data_file = fullfile('data', 'BTCUSDT_1d.csv');
    end
    if ~isfile(data_file), continue; end
    
    data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    if height(data) > 2500, data = data(end-2500+1:end, :); end
    [X_raw, ~, current_volatility, ~, ~, ret_all, ~] = make_inputs(data);
    
    load(model_file, 'ensemble_models', 'forecast_len');
    num_models = length(ensemble_models);
    N = size(X_raw, 1);
    
    seq_len_max = 28;
    for mi = 1:num_models
        if ensemble_models(mi).seq_len > seq_len_max
            seq_len_max = ensemble_models(mi).seq_len;
        end
    end
    
    num_samples = N - seq_len_max - forecast_len + 1;
    test_frac = 0.20;
    test_start = round(num_samples * (1 - test_frac));
    test_idx = test_start : num_samples;
    num_test = length(test_idx);
    
    % Fast evaluate predictions
    % Extract history rank norm
    history_X_rank_norm = cell(num_models, 1);
    for mi = 1:num_models
        s_len = ensemble_models(mi).seq_len;
        feats = ensemble_models(mi).opt_feat_indices;
        w = ensemble_models(mi).feature_weights;
        nf = numel(feats);
        X_flat = zeros(N, nf * s_len);
        for fi = 1:nf
            col_v = X_raw(:, feats(fi));
            col_idx = (fi-1)*s_len + (1:s_len);
            for shift = 0:s_len-1
                X_flat(s_len:end, col_idx(shift+1)) = col_v(shift+1 : end-s_len+shift+1) * w(fi);
            end
        end
        X_rank = tiedrank(X_flat')';
        X_zero = X_rank - mean(X_rank, 2);
        history_X_rank_norm{mi} = X_zero ./ (sqrt(sum(X_zero.^2, 2)) + 1e-8);
    end
    
    % True forward returns
    actual_returns = zeros(num_test, 1);
    for ti = 1:num_test
        t = test_idx(ti) + seq_len_max - 1;
        actual_returns(ti) = sum(ret_all(t : t+forecast_len-1));
    end
    actual_dirs = sign(actual_returns);
    
    % Predict test samples
    pred_dirs = zeros(num_test, 1);
    confidences = zeros(num_test, 1);
    
    for ti = 1:num_test
        t = test_idx(ti) + seq_len_max - 1;
        valid_history_end = t - forecast_len;
        
        votes = zeros(num_models, 1);
        weights = [ensemble_models.vote_weight]';
        
        for mi = 1:num_models
            s_len = ensemble_models(mi).seq_len;
            K = ensemble_models(mi).K;
            norm_m = history_X_rank_norm{mi};
            query_n = norm_m(t, :);
            past_n = norm_m(s_len : valid_history_end, :);
            
            dists = 1 - (past_n * query_n');
            [~, idx_rel] = mink(dists, K);
            knn_idx = idx_rel + s_len - 1;
            
            neigh_returns = zeros(K, 1);
            for j = 1:K
                n_t = knn_idx(j);
                neigh_returns(j) = sum(ret_all(n_t : n_t+forecast_len-1));
            end
            votes(mi) = sign(sum(neigh_returns));
        end
        
        v_sum = sum(weights .* votes);
        confidences(ti) = abs(v_sum);
        pred_dirs(ti) = sign(v_sum);
    end
    
    fprintf('\n========================================================================\n');
    fprintf('  THRESHOLD ACCURACY CURVE: %s (Test Samples = %d)\n', asset_name, num_test);
    fprintf('========================================================================\n');
    fprintf('%-10s | %-12s | %-10s | %-8s\n', 'Threshold', 'Active Acc', 'Coverage', 'Trades');
    fprintf('---------------------------------------------------\n');
    
    valid_mask = actual_dirs ~= 0 & pred_dirs ~= 0;
    
    for t_val = 0.00 : 0.10 : 0.70
        act = confidences >= t_val & valid_mask;
        n_act = sum(act);
        cov = n_act / num_test * 100;
        if n_act >= 10
            acc = sum(actual_dirs(act) == pred_dirs(act)) / n_act * 100;
            fprintf('%-10.2f | %-11.2f%% | %-9.1f%% | %-8d\n', t_val, acc, cov, n_act);
        else
            fprintf('%-10.2f | Insufficient trades (%d)\n', t_val, n_act);
        end
    end
end
