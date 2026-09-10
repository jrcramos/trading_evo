% test_neighbor_agreement_ensemble.m
% Tests whether neighbor agreement gating across models elevates ensemble accuracy to 70%+ on NVDA and MSTR

target_assets = {'NVDA', 'MSTR'};

for a_i = 1:length(target_assets)
    asset_name = target_assets{a_i};
    data_file = fullfile('data', [asset_name '_1d.csv']);
    data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    if height(data) > 2500, data = data(end-2500+1:end, :); end
    [X_raw, ~, current_volatility, ~, ~, ret_all, ~] = make_inputs(data);
    
    forecast_len = 21;
    seq_len = 28;
    K = 6;
    N = size(X_raw, 1);
    
    % Test 1: Balanced 10-Factor Core Foundation
    f_set = [22, 24, 39, 52, 56, 67, 70, 74, 78, 87];
    nf = numel(f_set);
    
    X_flat = zeros(N, nf * seq_len);
    for fi = 1:nf
        col_v = X_raw(:, f_set(fi));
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
    neighbor_agreement = zeros(num_test, 1);
    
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
        neighbor_agreement(ti) = abs(n_up - n_down) / K;
        
        pred_returns(ti) = mean(neigh_returns);
        actual_returns(ti) = sum(ret_all(t : t+forecast_len-1));
    end
    
    fprintf('========================================================================\n');
    fprintf('  NEIGHBOR AGREEMENT SELECTIVE PERFORMANCE FOR %s\n', asset_name);
    fprintf('========================================================================\n');
    fprintf('%-12s | %-12s | %-10s | %-8s | %-12s\n', 'Agreement', 'Active Acc', 'Coverage', 'Trades', 'Profit Factor');
    fprintf('------------------------------------------------------------------------\n');
    
    for ag_thresh = [0.0, 0.33, 0.50, 0.67, 0.83, 1.00]
        act = neighbor_agreement >= ag_thresh & actual_returns ~= 0;
        n_act = sum(act);
        cov = n_act / num_test * 100;
        if n_act >= 15
            acc = sum(sign(pred_returns(act)) == sign(actual_returns(act))) / n_act * 100;
            
            % Simple profit factor
            trade_rets = sign(pred_returns(act)) .* actual_returns(act);
            gains = sum(trade_rets(trade_rets > 0));
            losses = abs(sum(trade_rets(trade_rets < 0)));
            if losses > 0, pf = gains / losses; else, pf = inf; end
            
            fprintf('%-12.2f | %-11.2f%% | %-9.1f%% | %-8d | %-12.2f\n', ag_thresh, acc, cov, n_act, pf);
        else
            fprintf('%-12.2f | Insufficient trades (%d)\n', ag_thresh, n_act);
        end
    end
    fprintf('\n');
end
