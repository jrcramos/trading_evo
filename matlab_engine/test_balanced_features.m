% test_balanced_features.m
asset_name = 'NVDA';
data_file = fullfile('data', [asset_name '_1d.csv']);
data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
if height(data) > 2500, data = data(end-2500+1:end, :); end
[X_raw, ~, ~, ~, ~, ret_all, feature_names_all] = make_inputs(data);

forecast_len = 21;
seq_len = 28;
K = 6;
N = size(X_raw, 1);

% Test Feature Sets:
% Set A: The unbalanced volatility set that was chosen
% Set B: The balanced 10-factor quantitative foundation
% Set C: Balanced foundation + top asset orderflow/volume feature

set_A = [188, 178, 64, 164]; % Vol ratio, CMF, NATR, Ulcer
set_B = [22, 24, 39, 52, 56, 67, 70, 74, 78, 87]; % Balanced 10-factor
% Find top directional feature for NVDA
set_C = [22, 24, 39, 52, 56, 67, 70, 74, 78, 87, 180, 177]; % + MFI, CMF

num_samples = N - seq_len - forecast_len + 1;
test_frac = 0.20;
test_start = round(num_samples * (1 - test_frac));
test_idx = test_start : num_samples;
num_test = length(test_idx);

sets = {set_A, set_B, set_C};
set_names = {'Unbalanced Volatility (Old)', 'Balanced 10-Factor (New)', 'Balanced + Orderflow (Enhanced)'};

for s_i = 1:length(sets)
    f_set = sets{s_i};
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
    
    actual_returns = zeros(num_test, 1);
    pred_returns = zeros(num_test, 1);
    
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
        
        pred_returns(ti) = mean(neigh_returns);
        actual_returns(ti) = sum(ret_all(t : t+forecast_len-1));
    end
    
    valid = actual_returns ~= 0;
    acc = sum(sign(pred_returns(valid)) == sign(actual_returns(valid))) / sum(valid) * 100;
    fprintf('%-35s: Raw Accuracy = %6.2f%% (Trades = %d)\n', set_names{s_i}, acc, sum(valid));
end
