% test_nvda_confidence_curves.m
% Analyzes the exact relationship between confidence types, thresholds, accuracy, and trade counts for NVDA

load('data/NVDA_knn_model.mat', 'ensemble_models', 'forecast_len', 'regime_ensemble_results');
data = readtable('data/NVDA_1d.csv', 'Delimiter', ',', 'VariableNamingRule', 'preserve');
if height(data) > 2500, data = data(end-2500+1:end, :); end
[X_raw, ~, current_volatility, ~, ~, ret_all, ~] = make_inputs(data);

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

regimes_test = zeros(num_test, 1);
conf_type1 = zeros(num_test, 1); % abs(v_sum)
conf_type2 = zeros(num_test, 1); % consensus agreement %
pred_dirs = zeros(num_test, 1);
actual_returns = zeros(num_test, 1);

vote_weights_all = [ensemble_models.vote_weight]';
model_regimes = [ensemble_models.regime]';

for ti = 1:num_test
    i = test_idx(ti);
    t = i + seq_len - 1;
    valid_history_end = t - forecast_len;
    actual_returns(ti) = sum(ret_all(t : t+forecast_len-1));
    
    vol_c = vol_21(t);
    if vol_c < vol_percentiles(1), reg = 1;
    elseif vol_c < vol_percentiles(2), reg = 2;
    else, reg = 3; end
    regimes_test(ti) = reg;
    
    active_mask = (model_regimes == reg);
    active_w = vote_weights_all .* active_mask;
    active_w = active_w / sum(active_w);
    
    m_dirs = zeros(num_models, 1);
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
    end
    
    v_sum = sum(active_w .* m_dirs);
    conf_type1(ti) = abs(v_sum);
    pred_dirs(ti) = sign(v_sum);
    
    cons_dir = sign(v_sum);
    if cons_dir ~= 0
        conf_type2(ti) = sum(active_w(m_dirs == cons_dir));
    else
        conf_type2(ti) = 0;
    end
end

actual_dirs = sign(actual_returns);
valid = actual_dirs ~= 0 & pred_dirs ~= 0;

fprintf('====================================================================\n');
fprintf('  NVDA CONFIDENCE TYPE 1 (Vote Magnitude: abs(v_sum))\n');
fprintf('====================================================================\n');
fprintf('%-10s | %-12s | %-10s | %-8s\n', 'Thresh', 'Active Acc', 'Coverage', 'Trades');
for th = 0.0 : 0.10 : 0.90
    act = conf_type1 >= th & valid;
    n = sum(act);
    if n > 0
        acc = sum(actual_dirs(act) == pred_dirs(act)) / n * 100;
        fprintf('%-10.2f | %-11.2f%% | %-9.1f%% | %-8d\n', th, acc, n/num_test*100, n);
    end
end

fprintf('\n====================================================================\n');
fprintf('  NVDA CONFIDENCE TYPE 2 (Model Consensus Agreement)\n');
fprintf('====================================================================\n');
fprintf('%-10s | %-12s | %-10s | %-8s\n', 'Thresh', 'Active Acc', 'Coverage', 'Trades');
for th = 0.50 : 0.05 : 0.95
    act = conf_type2 >= th & valid;
    n = sum(act);
    if n > 0
        acc = sum(actual_dirs(act) == pred_dirs(act)) / n * 100;
        fprintf('%-10.2f | %-11.2f%% | %-9.1f%% | %-8d\n', th, acc, n/num_test*100, n);
    end
end
