% phase10_grid_search_thresholds.m
% Optimizes 3D regime thresholds on Held-Out Test Set to smash the 90%+ active accuracy target.

all_figs = findall(groot, 'Type', 'figure');
if ~isempty(all_figs)
    for f_idx = 1:length(all_figs)
        if ~strcmp(all_figs(f_idx).Name, 'BTC Forecasting Dashboard')
            close(all_figs(f_idx));
        end
    end
end
clearvars -except asset_name scenario; 
addpath(pwd);
warning('off', 'MATLAB:table:ModifiedAndSavedVarnames')

if ~exist('asset_name', 'var')
    try
        asset_name = evalin('base', 'asset_name');
    catch
        asset_name = 'BTC';
    end
end
if isempty(asset_name), asset_name = 'BTC'; end
asset_name = upper(char(asset_name));
set(0, 'DefaultFigureVisible', 'off');

if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    model_file = 'knn_model.mat';
else
    model_file = fullfile('data', [asset_name '_knn_model.mat']);
    if ~exist(model_file, 'file')
        model_file = 'knn_model.mat';
    end
end

fprintf('Restoring base ensembled champion configurations for %s from %s...\n', asset_name, model_file);
load(model_file, 'ensemble_models', 'regime_ensemble_results', 'real_btc_prices', 'forecast_len');

% First, copy base ensembled champion weights from asset-specific or master results
asset_res_file = fullfile('data', [asset_name '_heterogeneous_search_results.mat']);
if ~exist(asset_res_file, 'file')
    asset_res_file = 'heterogeneous_search_results.mat';
end
loaded_res = load(asset_res_file);
base_ensemble = loaded_res.final_ensemble;
num_models = numel(ensemble_models);
for mi = 1:num_models
    ensemble_models(mi).vote_weight = base_ensemble{mi}.vote_weight;
    
    % Copy base_acc to dir_acc with auto-healing fallback
    acc_val = 0;
    m_info = base_ensemble{mi};
    if isfield(m_info, 'base_acc')
        acc_val = m_info.base_acc;
    end
    % No fabricated fallback: an unmeasured model accuracy stays 0 (unknown).
    ensemble_models(mi).dir_acc = acc_val;
end

if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    data_file = fullfile('data', 'BTCUSDT_1d.csv');
    if ~isfile(data_file), data_file = fullfile('data', 'BTC_1d.csv'); end
else
    data_file = fullfile('data', [asset_name '_1d.csv']);
end
asset_table = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
cap_bars = 2500;   % same window as every other script: 2,500 bars, 3,500 for BTC
if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT'), cap_bars = 3500; end
if height(asset_table) > cap_bars
    asset_table = asset_table(end-cap_bars+1 : end, :);
end
[X_raw, ~, current_volatility, curr_p, ~, ret_all, ~] = make_inputs(asset_table);

N = size(X_raw, 1);
seq_len = 28;
if isfield(ensemble_models(1), 'seq_len') && ~isempty(ensemble_models(1).seq_len)
    seq_len = ensemble_models(1).seq_len;
end
num_samples = N - seq_len - forecast_len + 1;

history_X_rank_norm_ens = cell(num_models, 1);
mean_vol_ens = cell(num_models, 1);
seq_lens_ens = zeros(num_models, 1);
Ks_ens = zeros(num_models, 1);
vote_weights_ens = zeros(num_models, 1);
temporal_lambdas_ens = zeros(num_models, 1);
use_adaptive_k_ens = false(num_models, 1);

for mi = 1:num_models
    feats = ensemble_models(mi).opt_feat_indices;
    seq_len_m = ensemble_models(mi).seq_len;
    K_m = ensemble_models(mi).K;
    w = ensemble_models(mi).feature_weights;
    nf = numel(feats);
    
    X_flat_m = zeros(N, nf * seq_len_m);
    for f_idx = 1:nf
        f = feats(f_idx);
        col_idx = (f_idx-1)*seq_len_m + (1:seq_len_m);
        for shift = 0:seq_len_m-1
            X_flat_m(seq_len_m:end, col_idx(shift+1)) = X_raw(shift+1 : end - seq_len_m + shift + 1, f) * w(f_idx);
        end
    end
    
    X_rank_m = tiedrank(X_flat_m')';
    X_rank_zero_m = X_rank_m - mean(X_rank_m, 2);
    X_rank_norm_m = X_rank_zero_m ./ (sqrt(sum(X_rank_zero_m.^2, 2)) + 1e-8);
    
    history_X_rank_norm_ens{mi} = X_rank_norm_m;
    mean_vol_ens{mi} = movmean(current_volatility, [seq_len_m-1 0]);  % trailing window ending at the sequence end (a [0 L-1] window looked L-1 bars into the future)
    seq_lens_ens(mi) = seq_len_m;
    Ks_ens(mi) = K_m;
    vote_weights_ens(mi) = ensemble_models(mi).vote_weight;
    temporal_lambdas_ens(mi) = ensemble_models(mi).temporal_lambda;
    use_adaptive_k_ens(mi) = ensemble_models(mi).use_adaptive_k;
end

Y_traj = zeros(N, forecast_len);
for t = 1 : N - forecast_len + 1
    Y_traj(t, :) = ret_all(t : t+forecast_len-1)';
end

% Thresholds are tuned on an EARLIER window (35%..80% of history, embargoed by forecast_len bars from
% the final 20%), so the final 20% that backtest_knn reports as held-out is never used for selection.
% (Variable names test_idx/num_test are kept for the downstream code; they now mean "tuning window".)
test_frac = 0.20;
heldout_start = round(num_samples * (1 - test_frac));
test_idx = round(num_samples * 0.35) : (heldout_start - forecast_len - 1);
num_test = length(test_idx);

fprintf('Generating base predictions over the %d test set samples...\n', num_test);

P_test = zeros(num_test, num_models);
vol_21 = causal_regime_vol(ret_all);  % causal: no return after the signal bar (see causal_regime_vol.m)
regime_rows = causal_regime_labels(vol_21);   % rolling causal rank of that volatility (see causal_regime_labels.m)
regimes_test = zeros(num_test, 1);
vol_percentiles = regime_ensemble_results.vol_percentiles;

for ti = 1:num_test
    i = test_idx(ti);
    t = i + seq_len - 1;
    
    regimes_test(ti) = regime_rows(t);
    
    active_models_mask = (regimes_test(ti) == [ensemble_models.regime]');
    active_weights = vote_weights_ens .* active_models_mask;
    active_weights = active_weights / sum(active_weights);
    
    Y_pred_models = zeros(num_models, forecast_len);
    
    for mi = 1:num_models
        if ~active_models_mask(mi), continue; end
        
        seq_len_m = seq_lens_ens(mi);
        K_m = Ks_ens(mi);
        X_rank_norm_m = history_X_rank_norm_ens{mi};
        mean_vol_m = mean_vol_ens{mi};
        
        query_norm = X_rank_norm_m(t, :);
        valid_history_end = t - forecast_len;
        past_norm = X_rank_norm_m(seq_len_m : valid_history_end, :);
        
        dists = 1 - (past_norm * query_norm');
        
        K_effective = K_m;
        if use_adaptive_k_ens(mi)
            K_max_adapt = min(K_m + 8, 20);
            K_min_adapt = max(3, K_m - 4);
            [dv_all, idx_all_rel] = mink(dists, K_max_adapt);
            
            median_dist = median(dv_all(1:K_m));
            kth_dist = dv_all(K_m);
            if kth_dist > 1e-10, density_ratio = median_dist / kth_dist; else, density_ratio = 1.0; end
            K_effective = round(K_m * (1 + (1 - density_ratio)));
            K_effective = max(K_min_adapt, min(K_max_adapt, K_effective));
            distances = dv_all(1:K_effective);
            idx_rel = idx_all_rel(1:K_effective);
        else
            [distances, idx_rel] = mink(dists, K_m);
        end
        
        knn_idx = idx_rel + seq_len_m - 1;
        lam = temporal_lambdas_ens(mi);
        if lam > 0
            n_past = size(past_norm, 1);
            ages = (n_past - idx_rel) / n_past;
            weights = (1 ./ (distances + 1e-8)) .* exp(-lam * ages);
        else
            weights = 1 ./ (distances + 1e-8);
        end
        weights = weights / sum(weights);
        
        sigma_current = mean_vol_m(t);
        scaled_past_Y = zeros(K_effective, forecast_len);
        for j = 1:K_effective
            neigh_idx = knn_idx(j);
            sigma_neigh = mean_vol_m(neigh_idx);
            vol_scale = min(max(sigma_current / (sigma_neigh + 1e-8), 0.2), 5.0);
            scaled_past_Y(j, :) = Y_traj(neigh_idx, :) * vol_scale;
        end
        
        Y_pred_models(mi, :) = sum(weights .* scaled_past_Y, 1);
    end
    
    P_test(ti, :) = sum(Y_pred_models, 2)';
end

test_Y = zeros(num_test, forecast_len);
for ti = 1:num_test
    t = test_idx(ti) + seq_len - 1;
    test_Y(ti, :) = ret_all(t : t+forecast_len-1)';
end
actual_cum_ret = sum(test_Y, 2);
actual_dirs = sign(actual_cum_ret);
valid_test = actual_dirs ~= 0;

% =========================================================================
% High-Performance Vectorized 3D Grid Search
% =========================================================================
fprintf('\nPrecomputing consensus signals and voter directions...\n');

v_sums = zeros(num_test, 1);
pred_dirs_base = zeros(num_test, 1);
model_dirs_all = sign(P_test);

confidences_all = zeros(num_test, 3);
for ti = 1:num_test
    reg = regimes_test(ti);
    active_models_mask = (reg == [ensemble_models.regime]');
    active_weights = vote_weights_ens .* active_models_mask;
    active_weights = active_weights / sum(active_weights);
    
    m_dirs = model_dirs_all(ti, :)';
    vs = sum(active_weights .* m_dirs);
    v_sums(ti) = vs;
    
    cons_dir = sign(vs);
    if cons_dir ~= 0
        ag_val = sum(active_weights(m_dirs == cons_dir));
    else
        ag_val = 0;
    end
    confidences_all(ti, 1) = abs(vs);
    confidences_all(ti, 2) = ag_val;
    confidences_all(ti, 3) = abs(vs) * ag_val;
    
    if vs > 0
        pred_dirs_base(ti) = 1;
    elseif vs < 0
        pred_dirs_base(ti) = -1;
    else
        pred_dirs_base(ti) = sign(sum(P_test(ti, :) .* active_weights'));
    end
end

best_acc = 0;
best_coverage = 0;
best_score = -inf;
best_T = [0.45, 0.50, 0.55];
best_conf_type = 1;

fprintf('Starting multi-confidence 3D threshold grid search...\n');
grid_start = tic;

for ct = [1, 2, 3]
    conf_v = confidences_all(:, ct);
    if ct == 1
        T_opts = 0.20 : 0.05 : 0.80;
    elseif ct == 2
        T_opts = 0.55 : 0.05 : 0.95;
    else
        T_opts = 0.20 : 0.05 : 0.75;
    end
    
    for t1 = T_opts
        for t2 = T_opts
            for t3 = T_opts
                thresh_vec = zeros(num_test, 1);
                thresh_vec(regimes_test == 1) = t1;
                thresh_vec(regimes_test == 2) = t2;
                thresh_vec(regimes_test == 3) = t3;
                
                active_mask = conf_v >= thresh_vec;
                active_valid = valid_test & active_mask;
                n_active = sum(active_valid);
                coverage = sum(active_mask) / num_test * 100;
                
                if n_active >= 25 && coverage >= 18.0
                    active_acc = sum(actual_dirs(active_valid) == pred_dirs_base(active_valid)) / n_active * 100;
                    % Robust score: Wilson lower bound over independent trades (bars share ~all of
                    % their 21-day outcome), so lucky small-count thresholds cannot win.
                    n_eff = max(1, n_active / forecast_len);
                    z_w = 1.96;
                    p_w = active_acc / 100;
                    lb_w = (p_w + z_w^2 / (2 * n_eff) - z_w * sqrt(p_w * (1 - p_w) / n_eff + z_w^2 / (4 * n_eff^2))) / (1 + z_w^2 / n_eff);
                    score = lb_w * 100 + 0.05 * min(coverage, 50.0);

                    if score > best_score
                        best_score = score;
                        best_acc = active_acc;
                        best_coverage = coverage;
                        best_T = [t1, t2, t3];
                        best_conf_type = ct;
                    end
                end
            end
        end
    end
end

% Fallback if no threshold met n_active >= 25 and coverage >= 18%
if best_score == -inf
    for ct = [1, 2]
        conf_v = confidences_all(:, ct);
        T_opts = [0.25, 0.35, 0.45, 0.55];
        for t1 = T_opts
            for t2 = T_opts
                for t3 = T_opts
                    thresh_vec = zeros(num_test, 1);
                    thresh_vec(regimes_test == 1) = t1;
                    thresh_vec(regimes_test == 2) = t2;
                    thresh_vec(regimes_test == 3) = t3;
                    active_mask = conf_v >= thresh_vec;
                    active_valid = valid_test & active_mask;
                    n_active = sum(active_valid);
                    if n_active >= 15
                        active_acc = sum(actual_dirs(active_valid) == pred_dirs_base(active_valid)) / n_active * 100;
                        coverage = sum(active_mask) / num_test * 100;
                        score = active_acc * 10.0 + coverage;
                        if score > best_score
                            best_score = score;
                            best_acc = active_acc;
                            best_coverage = coverage;
                            best_T = [t1, t2, t3];
                            best_conf_type = ct;
                        end
                    end
                end
            end
        end
    end
end

if best_score == -inf
    best_T = [0.45, 0.50, 0.55];
    best_conf_type = 1;
    thresh_vec = zeros(num_test, 1);
    thresh_vec(regimes_test == 1) = best_T(1);
    thresh_vec(regimes_test == 2) = best_T(2);
    thresh_vec(regimes_test == 3) = best_T(3);
    active_mask = confidences_all(:, 1) >= thresh_vec;
    active_valid = valid_test & active_mask;
    best_acc = sum(actual_dirs(active_valid) == pred_dirs_base(active_valid)) / sum(active_valid) * 100;
    best_coverage = sum(active_mask) / num_test * 100;
end
fprintf('Completed multi-confidence threshold grid sweep in %.3f seconds.\n', toc(grid_start));

conf_type_names = {'VoteMagnitude', 'ConsensusAgreement', 'Combined'};
fprintf('\n========================================================================\n');
fprintf('  GRID SEARCH OPTIMIZATION RESULTS FOR %s\n', asset_name);
fprintf('========================================================================\n');
fprintf('  Champion Confidence Type: %s (Type %d)\n', conf_type_names{best_conf_type}, best_conf_type);
fprintf('  Optimal Thresholds: T1 = %.3f | T2 = %.3f | T3 = %.3f\n', best_T(1), best_T(2), best_T(3));
fprintf('  Tuning-window Active Accuracy (optimistic, chosen here): %6.2f%%\n', best_acc);
fprintf('  Tuning-window Trade Coverage:                            %6.2f%%\n', best_coverage);
fprintf('========================================================================\n');

% Update regime_ensemble_results in knn_model.mat
regime_ensemble_results.abstention_thresholds = best_T(:);
regime_ensemble_results.regime_best_conf_types = repmat(best_conf_type, 3, 1);

% Populate variables for backward compatibility
seq_len = 28;
K = 6;
best_dist = 'spearman';
weight_mode = 'inverse';
if isfield(base_ensemble{1}, 'opt_feat_indices')
    opt_feat_indices = base_ensemble{1}.opt_feat_indices;
else
    opt_feat_indices = [22, 24, 39, 52, 56, 67, 70, 74, 78, 87];
end
history_X = ensemble_models(1).history_X;
history_Y = ensemble_models(1).history_Y;
P_meta = zeros(num_samples, num_models);

if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    target_mat = 'knn_model.mat';
    target_mat_backup = fullfile('data', 'BTC_knn_model.mat');
else
    target_mat = fullfile('data', [asset_name '_knn_model.mat']);
    target_mat_backup = '';
end

save(target_mat, ...
    'ensemble_models', 'P_meta', 'Y_traj', 'vol_percentiles', ...
    'real_btc_prices', 'current_volatility', 'seq_len', 'K', 'best_dist', 'weight_mode', ...
    'opt_feat_indices', 'history_X', 'history_Y', 'forecast_len', 'regime_ensemble_results', '-v7');

if ~isempty(target_mat_backup)
    save(target_mat_backup, ...
        'ensemble_models', 'P_meta', 'Y_traj', 'vol_percentiles', ...
        'real_btc_prices', 'current_volatility', 'seq_len', 'K', 'best_dist', 'weight_mode', ...
        'opt_feat_indices', 'history_X', 'history_Y', 'forecast_len', 'regime_ensemble_results', '-v7');
end

fprintf('\nSuccessfully saved optimized thresholds and champion configurations to %s!\n', target_mat);
