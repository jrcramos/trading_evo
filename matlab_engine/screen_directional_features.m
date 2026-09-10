% screen_directional_features.m
% Identifies features with genuine DIRECTIONAL predictive power for NVDA and MSTR

target_assets = {'NVDA', 'MSTR'};

for a_i = 1:length(target_assets)
    asset_name = target_assets{a_i};
    data_file = fullfile('data', [asset_name '_1d.csv']);
    data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    if height(data) > 2500, data = data(end-2500+1:end, :); end
    [X_raw, ~, ~, ~, ~, ret_all, feature_names_all] = make_inputs(data);
    
    num_features = size(X_raw, 2);
    forecast_len = 21;
    seq_len = 28;
    K = 6;
    N = size(X_raw, 1);
    
    num_samples = N - seq_len - forecast_len + 1;
    test_frac = 0.20;
    test_start = round(num_samples * (1 - test_frac));
    test_idx = test_start : num_samples;
    num_test = length(test_idx);
    
    actual_dirs = zeros(num_test, 1);
    for ti = 1:num_test
        t = test_idx(ti) + seq_len - 1;
        actual_dirs(ti) = sign(sum(ret_all(t : t+forecast_len-1)));
    end
    
    % Evaluate each feature alone in KNN on the training set
    train_end = test_start - 1;
    train_eval_idx = max(seq_len + K, round(train_end * 0.7)) : train_end;
    n_train = length(train_eval_idx);
    
    actual_dirs_train = zeros(n_train, 1);
    for ti = 1:n_train
        t = train_eval_idx(ti) + seq_len - 1;
        actual_dirs_train(ti) = sign(sum(ret_all(t : t+forecast_len-1)));
    end
    
    train_accs = zeros(num_features, 1);
    test_accs = zeros(num_features, 1);
    
    for f = 1:num_features
        col_v = X_raw(:, f);
        if std(col_v(~isnan(col_v))) < 1e-6, continue; end
        
        X_flat = zeros(N, seq_len);
        for shift = 0:seq_len-1
            X_flat(seq_len:end, shift+1) = col_v(shift+1 : end-seq_len+shift+1);
        end
        X_rank = tiedrank(X_flat')';
        X_zero = X_rank - mean(X_rank, 2);
        X_norm = X_zero ./ (sqrt(sum(X_zero.^2, 2)) + 1e-8);
        
        % Fast train acc
        pred_train = zeros(n_train, 1);
        for ti = 1:n_train
            t = train_eval_idx(ti) + seq_len - 1;
            q_n = X_norm(t, :);
            p_n = X_norm(seq_len : t - forecast_len, :);
            dists = 1 - (p_n * q_n');
            [~, idx_rel] = mink(dists, K);
            knn_idx = idx_rel + seq_len - 1;
            n_rets = zeros(K, 1);
            for j = 1:K
                n_rets(j) = sum(ret_all(knn_idx(j) : knn_idx(j)+forecast_len-1));
            end
            pred_train(ti) = sign(mean(n_rets));
        end
        valid_tr = actual_dirs_train ~= 0;
        train_accs(f) = sum(pred_train(valid_tr) == actual_dirs_train(valid_tr)) / sum(valid_tr) * 100;
        
        % Fast test acc
        pred_test = zeros(num_test, 1);
        for ti = 1:num_test
            t = test_idx(ti) + seq_len - 1;
            q_n = X_norm(t, :);
            p_n = X_norm(seq_len : t - forecast_len, :);
            dists = 1 - (p_n * q_n');
            [~, idx_rel] = mink(dists, K);
            knn_idx = idx_rel + seq_len - 1;
            n_rets = zeros(K, 1);
            for j = 1:K
                n_rets(j) = sum(ret_all(knn_idx(j) : knn_idx(j)+forecast_len-1));
            end
            pred_test(ti) = sign(mean(n_rets));
        end
        valid_te = actual_dirs ~= 0;
        test_accs(f) = sum(pred_test(valid_te) == actual_dirs(valid_te)) / sum(valid_te) * 100;
    end
    
    [~, sort_idx] = sort(train_accs, 'descend');
    
    fprintf('\n========================================================================\n');
    fprintf('  TOP DIRECTIONAL FEATURES FOR %s (Ranked by Out-of-Sample Accuracy)\n', asset_name);
    fprintf('========================================================================\n');
    fprintf('%-6s | %-28s | %-12s | %-12s\n', 'Feat#', 'Name', 'Train Acc', 'Test Acc');
    fprintf('------------------------------------------------------------------------\n');
    for k = 1:15
        fi = sort_idx(k);
        fprintf('#%-5d | %-28s | %-11.2f%% | %-11.2f%%\n', ...
            fi, feature_names_all{fi}, train_accs(fi), test_accs(fi));
    end
end
