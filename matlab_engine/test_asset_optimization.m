% test_asset_optimization.m
% Test KNN performance on ETH with asset-optimized features

asset_name = 'ETH';
data_file = fullfile('data', [asset_name '_1d.csv']);
data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');

[X_raw, ~, current_volatility, curr_p, ~, ret_all, feature_names_all] = make_inputs(data);
N = size(X_raw, 1);
num_features = size(X_raw, 2);
forecast_len = 21;
test_frac = 0.20;

% Forward 21-day returns
Y_21 = zeros(N - forecast_len + 1, 1);
for t = 1 : N - forecast_len + 1
    Y_21(t) = sum(ret_all(t : t+forecast_len-1));
end

num_samples_max = N - 35 - forecast_len + 1;
train_end = round(num_samples_max * (1 - test_frac));
train_idx = 1:train_end;
test_idx = (train_end + 1) : num_samples_max;
num_test = length(test_idx);

% Compute IC strictly on train set
ic_scores = zeros(num_features, 1);
for f = 1:num_features
    col = X_raw(train_idx, f);
    valid = ~isnan(col) & ~isnan(Y_21(train_idx)) & ~isinf(col);
    if sum(valid) > 100 && std(col(valid)) > 1e-6
        ic_scores(f) = abs(corr(col(valid), Y_21(train_idx(valid)), 'type', 'Spearman'));
    else
        ic_scores(f) = 0;
    end
end
[sorted_ic, ic_rank] = sort(ic_scores, 'descend');

% Filter collinear features to get diverse top features
selected_features = [];
for i = 1:num_features
    cand = ic_rank(i);
    if isempty(selected_features)
        selected_features = [cand];
    else
        % Check max correlation with already selected features
        max_c = 0;
        for s = selected_features
            c = abs(corr(X_raw(train_idx, cand), X_raw(train_idx, s), 'rows', 'complete'));
            if c > max_c, max_c = c; end
        end
        if max_c < 0.85 % Enforce diversity!
            selected_features = [selected_features, cand];
        end
    end
    if length(selected_features) >= 12
        break;
    end
end

fprintf('Selected %d Diverse High-IC Features for %s:\n', length(selected_features), asset_name);
for i = 1:length(selected_features)
    f = selected_features(i);
    fprintf('  #%2d: Feature %3d - %-25s (IC: %.4f)\n', i, f, feature_names_all{f}, ic_scores(f));
end

% Build a mini-ensemble across sequence lengths and K values using these features
seq_lens = [14, 21, 28, 32, 35];
k_vals   = [4, 6, 8, 10];

models = {};
for s = seq_lens
    for k = k_vals
        m = struct();
        m.seq_len = s;
        m.K = k;
        % Feature subsets: draw 6-8 features
        m.features = selected_features(1:min(8, length(selected_features)));
        models{end+1} = m;
    end
end
num_models = length(models);
fprintf('Evaluating %d models across lookback windows and K on held-out test set...\n', num_models);

% Evaluate test predictions for each model
P_test = zeros(num_test, num_models);
actual_Y = Y_21(test_idx);
actual_dirs = sign(actual_Y);

for mi = 1:num_models
    m = models{mi};
    sl = m.seq_len;
    k = m.K;
    f_set = m.features;
    nf = numel(f_set);
    
    % Fast BLAS evaluation
    X_flat = zeros(N, nf * sl);
    for fi = 1:nf
        col = X_raw(:, f_set(fi));
        for shift = 0:sl-1
            col_idx = (fi-1)*sl + shift + 1;
            X_flat(sl:end, col_idx) = col(shift+1 : end-sl+shift+1);
        end
    end
    
    X_rank = tiedrank(X_flat')';
    X_zero = X_rank - mean(X_rank, 2);
    X_norm = X_zero ./ (sqrt(sum(X_zero.^2, 2)) + 1e-8);
    
    for ti = 1:num_test
        t_sample = test_idx(ti);
        q_norm = X_norm(t_sample, :);
        
        valid_end = t_sample - forecast_len;
        past_norm = X_norm(sl:valid_end, :);
        
        dists = 1 - (past_norm * q_norm');
        [dv, ik] = mink(dists, k);
        knn_idx = ik + sl - 1;
        
        w = 1 ./ (dv + 1e-8);
        w = w / sum(w);
        
        P_test(ti, mi) = sum(w .* Y_21(knn_idx));
    end
end

% Ensemble Consensus
model_dirs = sign(P_test);
consensus = mean(model_dirs, 2); % [-1, 1]
pred_dir = sign(consensus);
confidence = abs(consensus);

valid_eval = actual_dirs ~= 0;
raw_acc = sum(pred_dir(valid_eval) == actual_dirs(valid_eval)) / sum(valid_eval) * 100;
fprintf('\n--- RAW ENSEMBLE TEST ACCURACY (No Abstention): %.2f%% ---\n', raw_acc);

% Test Thresholds for Selective Trading
fprintf('\nSelective Abstention Threshold Sweep:\n');
fprintf('%-10s | %-12s | %-12s | %-12s\n', 'Threshold', 'Active Acc', 'Coverage', 'Active Trades');
fprintf('-----------|--------------|--------------|--------------\n');

thresholds = 0.0:0.05:0.90;
for th = thresholds
    active = confidence >= th & valid_eval;
    n_active = sum(active);
    cov = n_active / length(test_idx) * 100;
    if n_active >= 20
        acc = sum(pred_dir(active) == actual_dirs(active)) / n_active * 100;
        fprintf('  T >= %.2f  | %11.2f%% | %11.1f%% | %8d\n', th, acc, cov, n_active);
    end
end

exit;
