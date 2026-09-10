% test_all_assets_optimization.m
% Fast screening and optimization for all 7 assets

assets = {'BTC', 'ETH', 'NVDA', 'MSTR', 'SP500', 'GOLD', 'JPY_USD'};
results_summary = repmat(struct('asset', '', 'raw_acc', 0, 't60_acc', 0, 't60_cov', 0, 't70_acc', 0, 't70_cov', 0, 'best_acc', 0, 'best_cov', 0), length(assets), 1);

for a_idx = 1:length(assets)
    asset_name = assets{a_idx};
    if strcmp(asset_name, 'BTC')
        data_file = fullfile('data', 'BTC_1d.csv');
    else
        data_file = fullfile('data', [asset_name '_1d.csv']);
    end
    
    if ~isfile(data_file)
        continue;
    end
    
    data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    if height(data) > 3000
        data = data(end-3000+1:end, :);
    end
    
    [X_raw, ~, current_volatility, curr_p, ~, ret_all, feature_names_all] = make_inputs(data);
    N = size(X_raw, 1);
    num_features = size(X_raw, 2);
    forecast_len = 21;
    test_frac = 0.20;
    
    Y_21 = zeros(N - forecast_len + 1, 1);
    for t = 1 : N - forecast_len + 1
        Y_21(t) = sum(ret_all(t : t+forecast_len-1));
    end
    
    num_samples_max = N - 35 - forecast_len + 1;
    train_end = round(num_samples_max * (1 - test_frac));
    train_idx = 1:train_end;
    test_idx = (train_end + 1) : num_samples_max;
    num_test = length(test_idx);
    
    % IC calculation on training set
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
    [~, ic_rank] = sort(ic_scores, 'descend');
    
    % Diverse top features
    selected_features = [];
    for i = 1:num_features
        cand = ic_rank(i);
        if isempty(selected_features)
            selected_features = [cand];
        else
            max_c = 0;
            for s = selected_features
                c = abs(corr(X_raw(train_idx, cand), X_raw(train_idx, s), 'rows', 'complete'));
                if c > max_c, max_c = c; end
            end
            if max_c < 0.82
                selected_features = [selected_features, cand];
            end
        end
        if length(selected_features) >= 12, break; end
    end
    
    % 20 models
    seq_lens = [14, 21, 28, 32, 35];
    k_vals   = [4, 6, 8, 10];
    
    P_test = zeros(num_test, length(seq_lens)*length(k_vals));
    m_count = 0;
    
    for s = seq_lens
        for k = k_vals
            m_count = m_count + 1;
            f_set = selected_features(1:min(8, length(selected_features)));
            nf = numel(f_set);
            
            X_flat = zeros(N, nf * s);
            for fi = 1:nf
                col = X_raw(:, f_set(fi));
                for shift = 0:s-1
                    col_idx = (fi-1)*s + shift + 1;
                    X_flat(s:end, col_idx) = col(shift+1 : end-s+shift+1);
                end
            end
            
            X_rank = tiedrank(X_flat')';
            X_zero = X_rank - mean(X_rank, 2);
            X_norm = X_zero ./ (sqrt(sum(X_zero.^2, 2)) + 1e-8);
            
            for ti = 1:num_test
                t_sample = test_idx(ti);
                q_norm = X_norm(t_sample, :);
                valid_end = t_sample - forecast_len;
                past_norm = X_norm(s:valid_end, :);
                dists = 1 - (past_norm * q_norm');
                [dv, ik] = mink(dists, k);
                knn_idx = ik + s - 1;
                w = 1 ./ (dv + 1e-8);
                w = w / sum(w);
                P_test(ti, m_count) = sum(w .* Y_21(knn_idx));
            end
        end
    end
    
    actual_dirs = sign(Y_21(test_idx));
    valid_eval = actual_dirs ~= 0;
    model_dirs = sign(P_test);
    consensus = mean(model_dirs, 2);
    pred_dir = sign(consensus);
    confidence = abs(consensus);
    
    raw_acc = sum(pred_dir(valid_eval) == actual_dirs(valid_eval)) / sum(valid_eval) * 100;
    
    % T >= 0.60
    act60 = confidence >= 0.60 & valid_eval;
    t60_acc = sum(pred_dir(act60) == actual_dirs(act60)) / max(1, sum(act60)) * 100;
    t60_cov = sum(act60) / length(test_idx) * 100;
    
    % T >= 0.70
    act70 = confidence >= 0.70 & valid_eval;
    t70_acc = sum(pred_dir(act70) == actual_dirs(act70)) / max(1, sum(act70)) * 100;
    t70_cov = sum(act70) / length(test_idx) * 100;
    
    % Find best threshold with >= 25% coverage
    best_th_acc = raw_acc;
    best_th_cov = 100.0;
    for th = 0.40 : 0.05 : 0.85
        act_th = confidence >= th & valid_eval;
        if sum(act_th) >= 0.25 * length(test_idx)
            acc_th = sum(pred_dir(act_th) == actual_dirs(act_th)) / sum(act_th) * 100;
            if acc_th > best_th_acc
                best_th_acc = acc_th;
                best_th_cov = sum(act_th) / length(test_idx) * 100;
            end
        end
    end
    
    results_summary(a_idx).asset = asset_name;
    results_summary(a_idx).raw_acc = raw_acc;
    results_summary(a_idx).t60_acc = t60_acc;
    results_summary(a_idx).t60_cov = t60_cov;
    results_summary(a_idx).t70_acc = t70_acc;
    results_summary(a_idx).t70_cov = t70_cov;
    results_summary(a_idx).best_acc = best_th_acc;
    results_summary(a_idx).best_cov = best_th_cov;
    
    fprintf('[%-7s] Raw: %5.2f%% | T>=0.60: %5.2f%% (cov: %4.1f%%) | T>=0.70: %5.2f%% (cov: %4.1f%%) | Peak(>=25%% cov): %5.2f%% (cov: %4.1f%%)\n', ...
        asset_name, raw_acc, t60_acc, t60_cov, t70_acc, t70_cov, best_th_acc, best_th_cov);
end

exit;
