% scratch_test_horizons.m
% Tests 14-day vs 21-day forecast horizons and neighbor agreement across all assets

assets = {'BTC', 'ETH', 'GOLD', 'SP500', 'NVDA', 'MSTR', 'JPY_USD'};
horizons = [14, 21];

fprintf('\n========================================================================================\n');
fprintf('  COMPREHENSIVE HORIZON (14d vs 21d) & NEIGHBOR COHERENCE BENCHMARK\n');
fprintf('========================================================================================\n');
fprintf('%-10s | %-8s | %-12s | %-12s | %-12s | %-10s | %-8s\n', ...
    'Asset', 'Horizon', 'Raw Acc', 'Agreem >=60%', 'Agreem >=75%', 'Coverage', 'N_test');
fprintf('----------------------------------------------------------------------------------------\n');

for ai = 1:numel(assets)
    asset_name = assets{ai};
    
    if strcmp(asset_name, 'BTC')
        cand = fullfile('data', 'BTCUSDT_1d.csv');
        if ~exist(cand, 'file'), cand = fullfile('data', 'BTC_1d.csv'); end
    else
        cand = fullfile('data', [asset_name '_1d.csv']);
    end
    
    if ~exist(cand, 'file')
        continue;
    end
    
    data = readtable(cand, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    if height(data) > 2500 && ~strcmp(asset_name, 'BTC')
        data = data(end-2500+1:end, :);
    end
    
    % Generate features
    assignin('base', 'asset_name', asset_name);
    [X_raw, ~, current_volatility, ~, ~, ret_all, ~] = make_inputs(data);
    N = size(X_raw, 1);
    
    for hi = 1:numel(horizons)
        f_len = horizons(hi);
        seq_len = 28;
        K = 7;
        
        num_samples = N - seq_len - f_len + 1;
        test_frac = 0.20;
        test_start = round(num_samples * (1 - test_frac));
        test_idx = test_start : num_samples;
        num_test = length(test_idx);
        
        % Directional returns
        Y_traj = zeros(N, f_len);
        for t = 1 : N - f_len + 1
            Y_traj(t, :) = ret_all(t : t+f_len-1)';
        end
        
        % Core features (standard momentum/oscillator foundation)
        f_set = [22, 24, 39, 52, 56, 67, 70, 74, 78, 87];
        valid_f = f_set(f_set <= size(X_raw, 2));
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
        
        actual_returns = zeros(num_test, 1);
        pred_returns = zeros(num_test, 1);
        neighbor_agreements = zeros(num_test, 1);
        
        for ti = 1:num_test
            t = test_idx(ti) + seq_len - 1;
            valid_history_end = t - f_len;
            
            query_n = X_norm(t, :);
            past_n = X_norm(seq_len : valid_history_end, :);
            
            dists = 1 - (past_n * query_n');
            [~, idx_rel] = mink(dists, K);
            knn_idx = idx_rel + seq_len - 1;
            
            neigh_returns = zeros(K, 1);
            for j = 1:K
                n_t = knn_idx(j);
                neigh_returns(j) = sum(Y_traj(n_t, :));
            end
            
            n_up = sum(neigh_returns > 0);
            n_down = sum(neigh_returns < 0);
            neighbor_agreements(ti) = abs(n_up - n_down) / K;
            
            pred_returns(ti) = mean(neigh_returns);
            actual_returns(ti) = sum(Y_traj(t, :));
        end
        
        valid = actual_returns ~= 0;
        raw_acc = sum(sign(pred_returns(valid)) == sign(actual_returns(valid))) / sum(valid) * 100;
        
        % Agreement >= 60% (e.g. 5 of 7 agree)
        m60 = neighbor_agreements >= 0.57 & valid;
        if sum(m60) > 10
            acc_60 = sum(sign(pred_returns(m60)) == sign(actual_returns(m60))) / sum(m60) * 100;
            cov_60 = sum(m60) / num_test * 100;
        else
            acc_60 = nan; cov_60 = 0;
        end
        
        % Agreement >= 75% (e.g. 6 of 7 agree)
        m75 = neighbor_agreements >= 0.75 & valid;
        if sum(m75) > 10
            acc_75 = sum(sign(pred_returns(m75)) == sign(actual_returns(m75))) / sum(m75) * 100;
        else
            acc_75 = nan;
        end
        
        fprintf('%-10s | %-8d | %11.2f%% | %11.2f%% | %11.2f%% | %9.1f%% | %-8d\n', ...
            asset_name, f_len, raw_acc, acc_60, acc_75, cov_60, num_test);
    end
    fprintf('----------------------------------------------------------------------------------------\n');
end
