% test_nvda_with_btc_features.m
% Tests NVDA performance using BTC's champion oscillator & momentum feature set

target_assets = {'NVDA', 'MSTR', 'SP500', 'GOLD', 'JPY_USD'};
f_btc = [22, 24, 39, 52, 56, 67, 70, 74, 78, 87, 138, 140, 149, 151];
forecast_len = 21;
seq_len = 28;
K = 6;

fprintf('========================================================================\n');
fprintf('  EVALUATING BTC CHAMPION FEATURE FOUNDATION ON ALL ASSETS\n');
fprintf('========================================================================\n');
fprintf('%-10s | %-12s | %-12s | %-10s | %-8s\n', 'Asset', 'Raw Acc', 'Active Acc', 'Coverage', 'Trades');
fprintf('------------------------------------------------------------------------\n');

for a_i = 1:length(target_assets)
    asset_name = target_assets{a_i};
    data_file = fullfile('data', [asset_name '_1d.csv']);
    data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    if height(data) > 2500, data = data(end-2500+1:end, :); end
    [X_raw, ~, current_volatility, ~, ~, ret_all, ~] = make_inputs(data);
    
    N = size(X_raw, 1);
    valid_f = f_btc(f_btc <= size(X_raw, 2));
    nf = numel(valid_f);
    
    X_flat = zeros(N, nf * seq_len);
    for fi = 1:nf
        col_v = X_raw(:, valid_f(fi));
        col_idx = (fi-1)*seq_len + (1:seq_len);
        for shift = 0:seq_len-1
            X_flat(seq_len:end, col_idx(shift+1)) = col_v(shift+1 : end-seq_len+shift+1);
        end
    end
    X_rank = tiedrank(X_flat')';
    X_zero = X_rank - mean(X_rank, 2);
    X_norm = X_zero ./ (sqrt(sum(X_zero.^2, 2)) + 1e-8);
    
    num_samples = N - seq_len - forecast_len + 1;
    test_frac = 0.20;
    test_start = round(num_samples * (1 - test_frac));
    test_idx = test_start : num_samples;
    num_test = length(test_idx);
    
    actual_returns = zeros(num_test, 1);
    pred_returns = zeros(num_test, 1);
    agreement = zeros(num_test, 1);
    
    for ti = 1:num_test
        t = test_idx(ti) + seq_len - 1;
        valid_history_end = t - forecast_len;
        
        query_n = X_norm(t, :);
        past_n = X_norm(seq_len : valid_history_end, :);
        
        dists = 1 - (past_n * query_n');
        [~, idx_rel] = mink(dists, K);
        knn_idx = idx_rel + seq_len - 1;
        
        neigh_returns = zeros(K, 1);
        for j = 1:K
            n_t = knn_idx(j);
            neigh_returns(j) = sum(ret_all(n_t : n_t+forecast_len-1));
        end
        
        n_up = sum(neigh_returns > 0);
        n_down = sum(neigh_returns < 0);
        agreement(ti) = abs(n_up - n_down) / K;
        
        pred_returns(ti) = mean(neigh_returns);
        actual_returns(ti) = sum(ret_all(t : t+forecast_len-1));
    end
    
    valid = actual_returns ~= 0;
    raw_acc = sum(sign(pred_returns(valid)) == sign(actual_returns(valid))) / sum(valid) * 100;
    
    % Active with neighbor consensus >= 0.65
    act = agreement >= 0.65 & valid;
    act_acc = sum(sign(pred_returns(act)) == sign(actual_returns(act))) / sum(act) * 100;
    cov = sum(act) / num_test * 100;
    
    fprintf('%-10s | %-11.2f%% | %-11.2f%% | %-9.1f%% | %-8d\n', ...
        asset_name, raw_acc, act_acc, cov, sum(act));
end
