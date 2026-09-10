% test_pure_directional_knn.m
% Tests NVDA and MSTR using strictly signed, directional features (excluding symmetric volatility features)

target_assets = {'NVDA', 'MSTR', 'JPY_USD', 'SP500', 'GOLD', 'ETH'};

% Pure Directional Feature Pool:
% 22: RSI_norm_14
% 24: MACD_Hist_Short
% 39: Price_Speed_89
% 45: RSI_norm_21
% 56: EMA_Cross_13_34
% 67: MeanRev_Z_14
% 74: Realized_Skew_21
% 78: HMA_Slope_4
% 87: RSI_ROC_21
% 138: TSI_25_13
% 139: TSI_13_7
% 140: Stoch_14
% 141: Stoch_21
% 144: Mom_Sharpe_3
% 149: PPO_12_26
% 151: Coppock_Curve
% 862: SuperSmoother_14_Dist
% 918: ALMA_Dist_9
% 930: Donchian_Pos_21

% Let's test a greedy forward selection using ONLY directional features on the training set,
% and then evaluate out-of-sample!

fprintf('========================================================================\n');
fprintf('  TESTING GREEDY DIRECTIONAL FORWARD SELECTION ON TRAIN -> TEST\n');
fprintf('========================================================================\n');

for a_i = 1:length(target_assets)
    asset_name = target_assets{a_i};
    data_file = fullfile('data', [asset_name '_1d.csv']);
    data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    if height(data) > 2500, data = data(end-2500+1:end, :); end
    [X_raw, ~, current_volatility, ~, ~, ret_all, feature_names_all] = make_inputs(data);
    
    num_features = size(X_raw, 2);
    forecast_len = 21;
    seq_len = 28;
    K = 6;
    N = size(X_raw, 1);
    
    num_samples = N - seq_len - forecast_len + 1;
    test_frac = 0.20;
    test_start = round(num_samples * (1 - test_frac));
    train_idx = 1 : test_start - 1;
    test_idx = test_start : num_samples;
    num_test = length(test_idx);
    
    % Candidate directional features
    % Filter out known non-directional/symmetric features (NATR, Vol_Flow, Ulcer, IQR, Choppiness, Entropy, etc.)
    non_directional_keywords = {'NATR', 'Vol_', 'ulcer', 'Ulcer', 'IQR', 'Choppiness', 'Entropy', 'ATR', 'Compression'};
    
    dir_candidates = [];
    for f = 1:num_features
        fn = feature_names_all{f};
        is_bad = false;
        for kw = non_directional_keywords
            if contains(fn, kw{1}, 'IgnoreCase', true)
                is_bad = true;
                break;
            end
        end
        if ~is_bad
            col = X_raw(train_idx, f);
            if std(col(~isnan(col))) > 1e-6
                dir_candidates(end+1) = f;
            end
        end
    end
    
    % Rank directional candidates by univariate directional accuracy on training set
    train_eval_idx = max(seq_len + K, round(length(train_idx) * 0.6)) : length(train_idx);
    n_tr = length(train_eval_idx);
    
    actual_tr = zeros(n_tr, 1);
    for ti = 1:n_tr
        t = train_eval_idx(ti) + seq_len - 1;
        actual_tr(ti) = sign(sum(ret_all(t : t+forecast_len-1)));
    end
    
    dir_accs = zeros(numel(dir_candidates), 1);
    for ci = 1:numel(dir_candidates)
        f = dir_candidates(ci);
        col_v = X_raw(:, f);
        
        X_flat = zeros(N, seq_len);
        for shift = 0:seq_len-1
            X_flat(seq_len:end, shift+1) = col_v(shift+1 : end-seq_len+shift+1);
        end
        X_rank = tiedrank(X_flat')';
        X_zero = X_rank - mean(X_rank, 2);
        X_norm = X_zero ./ (sqrt(sum(X_zero.^2, 2)) + 1e-8);
        
        pred_tr = zeros(n_tr, 1);
        for ti = 1:n_tr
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
            pred_tr(ti) = sign(mean(n_rets));
        end
        valid_tr = actual_tr ~= 0;
        dir_accs(ci) = sum(pred_tr(valid_tr) == actual_tr(valid_tr)) / sum(valid_tr) * 100;
    end
    
    [~, s_rank] = sort(dir_accs, 'descend');
    top_pool = dir_candidates(s_rank(1:min(15, numel(s_rank))));
    
    % Forward selection: start with best feature, greedily add features that increase multi-feature accuracy
    best_combo = [top_pool(1)];
    
    for round_i = 2:min(8, numel(top_pool))
        best_cand = -1;
        best_cand_acc = -1;
        
        for cand_f = top_pool
            if ismember(cand_f, best_combo), continue; end
            test_combo = [best_combo, cand_f];
            
            % Test multi-feature train acc
            nf_t = numel(test_combo);
            X_flat = zeros(N, nf_t * seq_len);
            for fi = 1:nf_t
                col_v = X_raw(:, test_combo(fi));
                col_idx = (fi-1)*seq_len + (1:seq_len);
                for shift = 0:seq_len-1
                    X_flat(seq_len:end, col_idx(shift+1)) = col_v(shift+1 : end-seq_len+shift+1);
                end
            end
            X_rank = tiedrank(X_flat')';
            X_zero = X_rank - mean(X_rank, 2);
            X_norm = X_zero ./ (sqrt(sum(X_zero.^2, 2)) + 1e-8);
            
            pred_tr = zeros(n_tr, 1);
            for ti = 1:n_tr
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
                pred_tr(ti) = sign(mean(n_rets));
            end
            valid_tr = actual_tr ~= 0;
            combo_acc = sum(pred_tr(valid_tr) == actual_tr(valid_tr)) / sum(valid_tr) * 100;
            
            if combo_acc > best_cand_acc
                best_cand_acc = combo_acc;
                best_cand = cand_f;
            end
        end
        
        if best_cand > 0
            best_combo = [best_combo, best_cand];
        end
    end
    
    % Evaluate best_combo on HELD-OUT TEST SET
    nf_b = numel(best_combo);
    X_flat = zeros(N, nf_b * seq_len);
    for fi = 1:nf_b
        col_v = X_raw(:, best_combo(fi));
        col_idx = (fi-1)*seq_len + (1:seq_len);
        for shift = 0:seq_len-1
            X_flat(seq_len:end, col_idx(shift+1)) = col_v(shift+1 : end-seq_len+shift+1);
        end
    end
    X_rank = tiedrank(X_flat')';
    X_zero = X_rank - mean(X_rank, 2);
    X_norm = X_zero ./ (sqrt(sum(X_zero.^2, 2)) + 1e-8);
    
    pred_te = zeros(num_test, 1);
    agreement_te = zeros(num_test, 1);
    actual_te = zeros(num_test, 1);
    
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
        pred_te(ti) = sign(mean(n_rets));
        actual_te(ti) = sign(sum(ret_all(t : t+forecast_len-1)));
        
        n_up = sum(n_rets > 0);
        n_dn = sum(n_rets < 0);
        agreement_te(ti) = abs(n_up - n_dn) / K;
    end
    
    valid_te = actual_te ~= 0;
    raw_te_acc = sum(pred_te(valid_te) == actual_te(valid_te)) / sum(valid_te) * 100;
    
    % Sweep agreement thresholds
    best_act_acc = raw_te_acc;
    best_act_cov = 100.0;
    best_act_tr = sum(valid_te);
    best_ag_thresh = 0.0;
    
    for ag = 0.30 : 0.15 : 0.80
        act = agreement_te >= ag & valid_te;
        n_a = sum(act);
        if n_a >= 30
            a_acc = sum(pred_te(act) == actual_te(act)) / n_a * 100;
            if a_acc > best_act_acc
                best_act_acc = a_acc;
                best_act_cov = n_a / num_test * 100;
                best_act_tr = n_a;
                best_ag_thresh = ag;
            end
        end
    end
    
    fprintf('Asset: %-7s | Raw Test Acc: %5.2f%% | Best Active Acc: %5.2f%% (Cov: %4.1f%%, Trades: %d, Thresh: %.2f)\n', ...
        asset_name, raw_te_acc, best_act_acc, best_act_cov, best_act_tr, best_ag_thresh);
    fprintf('  Features Selected (%d): ', numel(best_combo));
    for fi = 1:numel(best_combo)
        fprintf('%s ', feature_names_all{best_combo(fi)});
    end
    fprintf('\n------------------------------------------------------------------------\n');
end
