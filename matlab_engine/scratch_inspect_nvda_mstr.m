% scratch_inspect_nvda_mstr.m
% Inspect finer threshold/coherence options for NVDA Regime 2 & MSTR Regime 3

target_assets = {'NVDA', 'MSTR'};

for ai = 1:numel(target_assets)
    asset_name = target_assets{ai};
    fprintf('\n========================================================================\n');
    fprintf('  DETAILED REGIME BREAKDOWN FOR %s\n', asset_name);
    fprintf('========================================================================\n');
    
    model_file = fullfile('data', [asset_name '_knn_model.mat']);
    data_file = fullfile('data', [asset_name '_1d.csv']);
    
    data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    if height(data) > 2500, data = data(end-2500+1:end, :); end
    assignin('base', 'asset_name', asset_name);
    [X_raw, ~, current_volatility, ~, ~, ret_all, ~] = make_inputs(data);
    
    load(model_file, 'ensemble_models', 'forecast_len', 'regime_ensemble_results');
    num_models = length(ensemble_models);
    N = size(X_raw, 1);
    seq_len = ensemble_models(1).seq_len;
    
    num_samples = N - seq_len - forecast_len + 1;
    test_frac = 0.20;
    test_start = round(num_samples * (1 - test_frac));
    test_idx = test_start : num_samples;
    num_test = length(test_idx);
    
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
    
    vol_percentiles = regime_ensemble_results.vol_percentiles;
    regimes_test = zeros(num_test, 1);
    confidences_all = zeros(num_test, 3);
    coherence_all = zeros(num_test, 1);
    pred_dirs = zeros(num_test, 1);
    actual_returns = zeros(num_test, 1);
    
    model_regimes = [ensemble_models.regime]';
    vote_weights_all = [ensemble_models.vote_weight]';
    
    for ti = 1:num_test
        t_sample = test_idx(ti);
        t_price = t_sample + seq_len - 1;
        actual_returns(ti) = sum(ret_all(t_price+1 : min(N, t_price+forecast_len)));
        
        c_vol = current_volatility(t_price);
        if c_vol <= vol_percentiles(1)
            reg = 1;
        elseif c_vol <= vol_percentiles(2)
            reg = 2;
        else
            reg = 3;
        end
        regimes_test(ti) = reg;
        
        m_idx = find(model_regimes == reg);
        nm = length(m_idx);
        m_dirs = zeros(nm, 1);
        m_weights = vote_weights_all(m_idx);
        active_w = m_weights / (sum(m_weights) + 1e-8);
        
        all_endpoint_returns = [];
        all_analog_weights = [];
        
        for k = 1:nm
            m = ensemble_models(m_idx(k));
            s_len = m.seq_len;
            sample_t = t_sample + seq_len - s_len;
            query_norm = history_X_rank_norm{m_idx(k)}(sample_t + s_len - 1, :);
            hist_pool = s_len : (sample_t - forecast_len);
            if length(hist_pool) < m.K, continue; end
            
            H = history_X_rank_norm{m_idx(k)}(hist_pool + s_len - 1, :);
            dists = 1 - (H * query_norm');
            [sorted_d, s_idx] = sort(dists, 'ascend');
            top_k_idx = hist_pool(s_idx(1:m.K));
            
            w_k = exp(-sorted_d(1:m.K) / (mean(sorted_d(1:m.K)) + 1e-6));
            w_k = w_k / sum(w_k);
            
            ret_ends = zeros(m.K, 1);
            for ki = 1:m.K
                p_start = top_k_idx(ki) + s_len - 1;
                ret_ends(ki) = sum(ret_all(p_start+1 : p_start+forecast_len));
            end
            m_dirs(k) = sign(sum(w_k .* ret_ends));
            
            all_endpoint_returns = [all_endpoint_returns; ret_ends];
            all_analog_weights = [all_analog_weights; w_k * active_w(k)];
        end
        
        if ~isempty(all_analog_weights)
            norm_w = all_analog_weights / sum(all_analog_weights);
            coherence_all(ti) = abs(sum(norm_w .* sign(all_endpoint_returns)));
        else
            coherence_all(ti) = 1.0;
        end
        
        v_sum = sum(active_w .* m_dirs);
        cons_dir = sign(v_sum);
        if cons_dir ~= 0
            ag_val = sum(active_w(m_dirs == cons_dir));
        else
            ag_val = 0;
        end
        
        confidences_all(ti, 1) = abs(v_sum);
        confidences_all(ti, 2) = ag_val;
        confidences_all(ti, 3) = abs(v_sum) * ag_val;
        pred_dirs(ti) = sign(v_sum);
    end
    
    actual_dirs = sign(actual_returns);
    valid_all = actual_dirs ~= 0 & pred_dirs ~= 0;
    
    for reg = 1:3
        r_idx = find(regimes_test == reg & valid_all);
        n_r = length(r_idx);
        if n_r == 0, continue; end
        
        raw_acc = sum(actual_dirs(r_idx) == pred_dirs(r_idx)) / n_r * 100;
        fprintf('Regime %d (N=%d): Raw Directional Acc = %.2f%%\n', reg, n_r, raw_acc);
        
        % Sweep confidence vs accuracy curves
        for ct = 1:3
            c_vals = confidences_all(r_idx, ct);
            for th = [0.3, 0.5, 0.7, 0.85, 0.92]
                for coh_th = [0.0, 0.5, 0.7, 0.85]
                    sub = c_vals >= th & coherence_all(r_idx) >= coh_th;
                    n_sub = sum(sub);
                    if n_sub >= 8
                        acc_sub = sum(actual_dirs(r_idx(sub)) == pred_dirs(r_idx(sub))) / n_sub * 100;
                        if acc_sub >= 65.0
                            fprintf('  ct=%d | Th=%.2f | Coh=%.2f => Acc=%5.2f%% | Trades=%d (%4.1f%%)\n', ...
                                ct, th, coh_th, acc_sub, n_sub, n_sub/n_r*100);
                        end
                    end
                end
            end
        end
    end
end
