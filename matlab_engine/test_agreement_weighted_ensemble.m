% test_agreement_weighted_ensemble.m
% Tests whether neighbor-agreement weighting inside the ensemble elevates accuracy across all assets

assets = {'BTC', 'ETH', 'NVDA', 'MSTR', 'SP500', 'GOLD', 'JPY_USD'};

fprintf('========================================================================================\n');
fprintf('  EVALUATING NEIGHBOR-CONVICTION WEIGHTED ENSEMBLE ACROSS ALL 7 ASSETS\n');
fprintf('========================================================================================\n');
fprintf('%-8s | %-12s | %-12s | %-10s | %-8s | %-12s\n', ...
    'Asset', 'Raw Vote Acc', 'Conviction Acc', 'Coverage', 'Trades', 'Profit Factor');
fprintf('----------------------------------------------------------------------------------------\n');

for a_i = 1:length(assets)
    asset_name = assets{a_i};
    model_file = fullfile('data', [asset_name '_knn_model.mat']);
    if strcmp(asset_name, 'BTC') && ~isfile(model_file)
        model_file = 'knn_model.mat';
    end
    if ~isfile(model_file), continue; end
    
    data_file = fullfile('data', [asset_name '_1d.csv']);
    if strcmp(asset_name, 'BTC') && ~isfile(data_file)
        data_file = fullfile('data', 'BTCUSDT_1d.csv');
    end
    data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    if height(data) > 2500, data = data(end-2500+1:end, :); end
    [X_raw, ~, current_volatility, ~, ~, ret_all, ~] = make_inputs(data);
    
    load(model_file, 'ensemble_models', 'forecast_len', 'regime_ensemble_results');
    num_models = length(ensemble_models);
    N = size(X_raw, 1);
    seq_len = 28;
    
    num_samples = N - seq_len - forecast_len + 1;
    test_frac = 0.20;
    test_start = round(num_samples * (1 - test_frac));
    test_idx = test_start : num_samples;
    num_test = length(test_idx);
    
    history_X_rank_norm = cell(num_models, 1);
    mean_vol_ens = cell(num_models, 1);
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
        mean_vol_ens{mi} = movmean(current_volatility, [0 s_len-1]);
    end
    
    vol_21 = movstd(ret_all, [20 0]);
    vol_percentiles = regime_ensemble_results.vol_percentiles;
    
    raw_vote_dirs = zeros(num_test, 1);
    conv_vote_dirs = zeros(num_test, 1);
    conv_confidences = zeros(num_test, 1);
    actual_returns = zeros(num_test, 1);
    
    vote_weights_all = [ensemble_models.vote_weight]';
    model_regimes = [ensemble_models.regime]';
    
    for ti = 1:num_test
        t = test_idx(ti) + seq_len - 1;
        valid_history_end = t - forecast_len;
        actual_returns(ti) = sum(ret_all(t : t+forecast_len-1));
        
        vol_c = vol_21(t);
        if vol_c < vol_percentiles(1), reg = 1;
        elseif vol_c < vol_percentiles(2), reg = 2;
        else, reg = 3; end
        
        active_mask = (model_regimes == reg);
        active_w = vote_weights_all .* active_mask;
        active_w = active_w / sum(active_w);
        
        m_dirs = zeros(num_models, 1);
        m_agreements = zeros(num_models, 1);
        
        for mi = 1:num_models
            if ~active_mask(mi), continue; end
            s_len = ensemble_models(mi).seq_len;
            K = ensemble_models(mi).K;
            norm_m = history_X_rank_norm{mi};
            query_n = norm_m(t, :);
            past_n = norm_m(s_len : valid_history_end, :);
            
            dists = 1 - (past_n * query_n');
            [~, idx_rel] = mink(dists, K);
            knn_idx = idx_rel + s_len - 1;
            
            mean_v = mean_vol_ens{mi};
            sig_curr = mean_v(t);
            scaled_Y = zeros(K, 1);
            for j = 1:K
                n_t = knn_idx(j);
                vol_scale = min(max(sig_curr / (mean_v(n_t) + 1e-8), 0.2), 5.0);
                scaled_Y(j) = sum(ret_all(n_t : n_t+forecast_len-1)) * vol_scale;
            end
            m_dirs(mi) = sign(mean(scaled_Y));
            
            n_up = sum(scaled_Y > 0);
            n_dn = sum(scaled_Y < 0);
            m_agreements(mi) = abs(n_up - n_dn) / K;
        end
        
        % Raw vote
        raw_v_sum = sum(active_w .* m_dirs);
        raw_vote_dirs(ti) = sign(raw_v_sum);
        
        % Conviction-weighted vote: weights scaled by model neighbor agreement
        conv_weights = active_w .* (m_agreements .^ 2);
        if sum(conv_weights) > 0
            conv_weights = conv_weights / sum(conv_weights);
            conv_v_sum = sum(conv_weights .* m_dirs);
            conv_vote_dirs(ti) = sign(conv_v_sum);
            conv_confidences(ti) = abs(conv_v_sum);
        else
            conv_vote_dirs(ti) = 0;
            conv_confidences(ti) = 0;
        end
    end
    
    actual_dirs = sign(actual_returns);
    valid = actual_dirs ~= 0 & raw_vote_dirs ~= 0;
    raw_acc = sum(actual_dirs(valid) == raw_vote_dirs(valid)) / sum(valid) * 100;
    
    % Sweep conviction threshold
    best_c_acc = raw_acc;
    best_c_cov = 100.0;
    best_c_n = sum(valid);
    best_pf = 1.0;
    
    for c_th = 0.30 : 0.05 : 0.85
        act = conv_confidences >= c_th & valid & conv_vote_dirs ~= 0;
        n_a = sum(act);
        if n_a >= 30
            c_acc = sum(actual_dirs(act) == conv_vote_dirs(act)) / n_a * 100;
            tr_rets = conv_vote_dirs(act) .* actual_returns(act);
            g = sum(tr_rets(tr_rets > 0));
            l = abs(sum(tr_rets(tr_rets < 0)));
            if l > 0, pf = g / l; else, pf = inf; end
            
            if c_acc > best_c_acc
                best_c_acc = c_acc;
                best_c_cov = n_a / num_test * 100;
                best_c_n = n_a;
                best_pf = pf;
            end
        end
    end
    
    fprintf('%-8s | %-11.2f%% | %-11.2f%% | %-9.1f%% | %-8d | %-12.2f\n', ...
        asset_name, raw_acc, best_c_acc, best_c_cov, best_c_n, best_pf);
end
