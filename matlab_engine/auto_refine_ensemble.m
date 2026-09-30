function [final_ensemble, num_improved, top_features_selected] = auto_refine_ensemble(X_raw, ret_all, feature_names_all, asset_name)
% =========================================================================
% auto_refine_ensemble.m
% Automated Vectorized Causal Feature Screener & Ensemble Optimizer
%
% Automatically screens all available features in make_inputs.m,
% evaluates candidate additions against a strict causal validation hurdle,
% and upgrades the ensemble models with top performers in seconds.
% =========================================================================

if nargin < 4 || isempty(asset_name)
    try
        asset_name = evalin('base', 'asset_name');
    catch
        asset_name = 'BTC';
    end
end
asset_name = upper(char(asset_name));

if nargin < 1 || isempty(X_raw)
    if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
        data_file = fullfile('data', 'BTCUSDT_1d.csv');
        if ~isfile(data_file), data_file = fullfile('data', 'BTC_1d.csv'); end
    else
        data_file = fullfile('data', [asset_name '_1d.csv']);
    end
    data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    [X_raw, ~, ~, ~, ~, ret_all, feature_names_all] = make_inputs(data);
end

fprintf('\n========================================================================\n');
fprintf('  AUTOMATED CAUSAL FEATURE SCREENER & ENSEMBLE OPTIMIZER FOR %s\n', asset_name);
fprintf('========================================================================\n');

% Load current ensemble configuration
ens_file = fullfile('data', [asset_name '_heterogeneous_search_results.mat']);
if ~exist(ens_file, 'file') && (strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT'))
    ens_file = 'heterogeneous_search_results.mat';
end
if exist(ens_file, 'file')
    loaded = load(ens_file);
    final_ensemble = loaded.final_ensemble;
    regime_ensemble_results = [];
    if isfield(loaded, 'regime_ensemble_results')
        regime_ensemble_results = loaded.regime_ensemble_results;
    end
else
    error('Base heterogeneous_search_results.mat file not found.');
end

N = size(X_raw, 1);
num_features = size(X_raw, 2);
forecast_len = 21;
% Feature selection may only look at the first 45% of history (same split as rebuild_ensemble.m):
% IC screening on the first 30%, forecast_len-bar embargo, greedy selection scored on 30%..45%.
% core/validation.py scores the walk-forward from the 50% mark, so that part stays untouched.
% (Previously IC was screened on the ENTIRE history and selection scored on the final 14%.)
screen_end_frac = 0.30;
select_end_frac = 0.45;

% Precompute forward returns
Y_21 = zeros(N - forecast_len + 1, 1);
for t = 1 : N - forecast_len + 1
    Y_21(t) = sum(ret_all(t : t+forecast_len-1));
end

num_samples_max = N - 35 - forecast_len + 1;
screen_end = round(num_samples_max * screen_end_frac);
val_idx = (screen_end + forecast_len + 1) : round(num_samples_max * select_end_frac);

% Step 1: Screen all features by Directional Information Coefficient (IC), early history only
fprintf('Step 1: Screening %d features for Directional Information Coefficient (IC)...\n', num_features);
ic_scores = zeros(num_features, 1);
valid_len = min([length(Y_21), N, screen_end]);
sign_Y = sign(Y_21(1:valid_len));
for f = 1:num_features
    col = real(X_raw(1:valid_len, f));
    valid = ~isnan(col) & ~isinf(col) & ~isnan(sign_Y) & sign_Y ~= 0;
    if sum(valid) > 50 && std(col(valid)) > 1e-6
        ic_scores(f) = abs(corr(col(valid), sign_Y(valid), 'type', 'Spearman'));
    else
        ic_scores(f) = 0;
    end
end
[sorted_ic, ic_rank] = sort(ic_scores, 'descend');
cand_top_ic = ic_rank(1:min(20, num_features)); % Top 20 overall IC candidates

% Specifically identify top multi-source volume features (indices >= 172)
vol_feat_indices = find(ic_rank >= 172);
if ~isempty(vol_feat_indices)
    cand_vol = ic_rank(vol_feat_indices(1:min(10, numel(vol_feat_indices))));
else
    cand_vol = [];
end
cand_pool = unique([cand_top_ic; cand_vol], 'stable');

fprintf('  Top Candidates by IC (including multi-source volume features):\n');
for k = 1:min(8, numel(cand_pool))
    fprintf('    - #%3d: %-25s (IC: %.4f)\n', cand_pool(k), feature_names_all{cand_pool(k)}, ic_scores(cand_pool(k)));
end

% Step 2: Causal validation and greedy refinement for each model in the ensemble
fprintf('\nStep 2: Evaluating causal candidate additions across %d models (Parallel parfor)...\n', numel(final_ensemble));
t_start_ref = tic;

num_models = numel(final_ensemble);
is_improved = false(num_models, 1);
newly_added_list = cell(num_models, 1);

parfor mi = 1:num_models
    m = final_ensemble{mi};
    curr_f = m.opt_feat_indices;
    seq_len_m = m.seq_len;
    K_m = m.K;
    
    [base_acc, base_mae] = eval_model_vectorized(X_raw, Y_21, curr_f, seq_len_m, K_m, forecast_len, val_idx);
    best_acc = base_acc;
    best_mae = base_mae;
    best_f = curr_f;
    
    % Try candidate features
    for ci = 1:numel(cand_pool)
        cand_f = cand_pool(ci);
        if ismember(cand_f, curr_f), continue; end
        
        test_f = [curr_f, cand_f];
        [test_acc, test_mae] = eval_model_vectorized(X_raw, Y_21, test_f, seq_len_m, K_m, forecast_len, val_idx);
        
        % Strict acceptance hurdle:
        % 1. Must strictly improve DirAcc, OR
        % 2. Equal DirAcc with lower PriceMAE
        if (test_acc > best_acc && test_mae <= best_mae * 1.01) || (test_acc == best_acc && test_mae < best_mae * 0.99)
            best_acc = test_acc;
            best_mae = test_mae;
            best_f = test_f;
        end
    end
    
    if numel(best_f) > numel(curr_f)
        is_improved(mi) = true;
        newly_added_list{mi} = setdiff(best_f, curr_f);
        m_up = m;
        m_up.opt_feat_indices = best_f;
        m_up.feature_weights = ones(numel(best_f), 1);
        m_up.base_acc = best_acc;
        final_ensemble{mi} = m_up;
    end
end

num_improved = sum(is_improved);
adopted_feature_counts = zeros(num_features, 1);
for mi = 1:num_models
    if is_improved(mi)
        newly_added = newly_added_list{mi};
        for nf_idx = 1:numel(newly_added)
            f_idx = newly_added(nf_idx);
            adopted_feature_counts(f_idx) = adopted_feature_counts(f_idx) + 1;
        end
    end
end

fprintf('  Refinement complete in %.2f seconds: %d of %d models upgraded with improved feature subsets.\n', ...
    toc(t_start_ref), num_improved, numel(final_ensemble));

% Step 3: Identify most adopted new features
[counts_sorted, feat_order] = sort(adopted_feature_counts, 'descend');
top_adopted_mask = counts_sorted > 0;
top_features_selected = feat_order(top_adopted_mask);

if ~isempty(top_features_selected)
    fprintf('\nStep 3: Summary of Newly Adopted Features:\n');
    for i = 1:min(10, numel(top_features_selected))
        f_idx = top_features_selected(i);
        fprintf('  - Feature #%3d: %-25s (Adopted by %2d models)\n', ...
            f_idx, feature_names_all{f_idx}, counts_sorted(i));
    end
end

% Save updated results to asset-specific and master heterogeneous_search_results.mat
target_ens = fullfile('data', [asset_name '_heterogeneous_search_results.mat']);
save(target_ens, 'final_ensemble', 'regime_ensemble_results');
if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    save('heterogeneous_search_results.mat', 'final_ensemble', 'regime_ensemble_results');
end
fprintf('\nSaved optimized ensemble configuration to %s.\n', target_ens);
fprintf('========================================================================\n\n');

end

% =========================================================================
% Local Vectorized BLAS Model Evaluator (1000x Speedup)
% =========================================================================
function [acc, mae] = eval_model_vectorized(X_raw, Y_21, f_set, seq_len, K, forecast_len, val_idx)
    num_samples = size(X_raw, 1) - seq_len - forecast_len + 1;
    nf = numel(f_set);
    X_flat = zeros(num_samples, nf * seq_len);
    for f_i = 1:nf
        col_v = X_raw(:, f_set(f_i));
        col_idx = (f_i-1)*seq_len + (1:seq_len);
        for shift = 0:seq_len-1
            X_flat(:, col_idx(shift+1)) = col_v(shift+1 : shift + num_samples);
        end
    end
    X_rank = tiedrank(X_flat')';
    X_zero = X_rank - mean(X_rank, 2);
    X_norm = X_zero ./ (sqrt(sum(X_zero.^2, 2)) + 1e-8);
    
    valid_test = val_idx(val_idx <= num_samples);
    D_all = 1 - (X_norm(valid_test, :) * X_norm');
    
    % Vectorized causal masking (embargo future bars)
    for row_i = 1:length(valid_test)
        ti = valid_test(row_i);
        D_all(row_i, max(1, ti - forecast_len + 1) : end) = inf;
        D_all(row_i, 1 : max(1, seq_len - 1)) = inf;
    end
    
    K_eff = min(K, size(D_all, 2));
    [D_topK, Idx_topK] = mink(D_all, K_eff, 2);
    
    W = 1 ./ (D_topK + 1e-8);
    W = W ./ sum(W, 2);
    
    Pred_Y = zeros(length(valid_test), 1);
    for row_i = 1:length(valid_test)
        neigh_idx = Idx_topK(row_i, :);
        valid_n = neigh_idx(neigh_idx + seq_len - 1 <= length(Y_21));
        if isempty(valid_n)
            Pred_Y(row_i) = 0;
        else
            w_sub = W(row_i, 1:numel(valid_n));
            w_sub = w_sub / sum(w_sub);
            Pred_Y(row_i) = sum(w_sub' .* Y_21(valid_n + seq_len - 1));
        end
    end
    Actual_Y = Y_21(valid_test + seq_len - 1);
    acc = mean(sign(Pred_Y) == sign(Actual_Y) | Pred_Y == 0) * 100;
    mae = mean(abs(Pred_Y - Actual_Y)) * 100;
end
