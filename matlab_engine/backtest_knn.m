function bt = backtest_knn(asset_name, test_fraction)
% BACKTEST_KNN  Causal KNN analog forecasting backtest with dynamic volatility scaling (the walk-forward export of one asset).
%
%   bt = backtest_knn(asset_name, test_fraction)
%
% Writes data/<ASSET>_oos_predictions.csv and data/<ASSET>_backtest.json. test_fraction (default 0.20) is the final share of the history
% reported as held out. Returns bt.dir_acc_test_active_vote (%) and bt.profit_factor of the held-out block. A function since 2026-10-23
% (it was a script that cleared and shared the caller's workspace: calibrate_asset_thresholds.m read these two numbers out of it);
% called with no arguments it still reads asset_name / test_fraction from the base workspace, as the MATLAB batch command did.
all_figs = findall(groot, 'Type', 'figure');
if ~isempty(all_figs)
    for f_idx = 1:length(all_figs)
        if ~strcmp(all_figs(f_idx).Name, 'BTC Forecasting Dashboard')
            close(all_figs(f_idx));
        end
    end
end
if nargin < 1 || isempty(asset_name)
    try
        asset_name = evalin('base', 'asset_name');   % batch form: "asset_name = 'ETH'; <this function>"
    catch
        asset_name = 'BTC';
    end
end
if nargin < 2
    try
        test_fraction = evalin('base', 'test_fraction');
    catch
        test_fraction = [];
    end
end
if isempty(asset_name), asset_name = 'BTC'; end
asset_name = upper(char(asset_name));

warning('off', 'MATLAB:table:ModifiedAndSavedVarnames')

% Load only the Hyperparameters from the Pre-Trained Model
model_file = fullfile('data', [asset_name '_knn_model.mat']);
if ~exist(model_file, 'file') && (strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT'))
    model_file = 'knn_model.mat';
end
if ~exist(model_file, 'file')
    fprintf('Model file %s not found for %s. Auto-training now...\n', model_file, asset_name);
    assignin('base', 'asset_name', asset_name);
    assignin('base', 'scenario', 2);
    run_script('train_knn');                        % scripts: each in its own workspace, so they cannot clear this one
    run_script('phase10_grid_search_thresholds');
end
fprintf('Loading KNN parameters for %s from %s...\n', asset_name, model_file);
mdl = load_knn_model(model_file);
seq_len = mdl.seq_len;
forecast_len = mdl.forecast_len;
K = mdl.K;
best_dist = mdl.best_dist;
has_ensemble = mdl.has_ensemble;
has_regime_info = mdl.has_regime_info;
ensemble_models = mdl.ensemble_models;
regime_ensemble_results = mdl.regime_ensemble_results;
weight_mode = mdl.weight_mode;

if has_ensemble
    num_models = numel(ensemble_models);
    fprintf('  Ensemble Mode: seq_len=%d | K=%d | distance=%s | forecast_len=%d | %d models loaded.\n', ...
        seq_len, K, best_dist, forecast_len, num_models);
else
    opt_feat_indices = mdl.opt_feat_indices;
    fprintf('  Single Model Mode: seq_len=%d | K=%d | distance=%s | forecast_len=%d | num_features=%d\n', ...
        seq_len, K, best_dist, forecast_len, length(opt_feat_indices));
end

% Load the latest asset data
if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    filename = fullfile(cd, 'data', 'BTCUSDT_1d.csv');
    if ~exist(filename, 'file')
        filename = fullfile(cd, 'data', 'BTC_1d.csv');
    end
else
    filename = fullfile(cd, 'data', [asset_name '_1d.csv']);
end
data = readtable(filename, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
real_btc_prices = data.Close;
if ismember('OpenTime', data.Properties.VariableNames)
    opentimes = data.OpenTime;
elseif ismember('Date', data.Properties.VariableNames)
    if iscell(data.Date) || isstring(data.Date)
        opentimes = datetime(extractBefore(data.Date, 11), 'InputFormat', 'yyyy-MM-dd');
    else
        opentimes = data.Date;
    end
else
    col1 = data{:, 1};
    if iscell(col1) || isstring(col1)
        try
            opentimes = datetime(extractBefore(string(col1), 11), 'InputFormat', 'yyyy-MM-dd');
        catch
            opentimes = datetime(today) - days(height(data)-1:-1:0)';
        end
    elseif isa(col1, 'datetime')
        opentimes = col1;
    else
        opentimes = datetime(today) - days(height(data)-1:-1:0)';
    end
end

% The whole price history is used (user rule since 2026-10-13: always train and search analogs on all data available).

% Regenerate history_X and history_Y with the latest data
fprintf('Regenerating memory bank with the latest %s data...\n', asset_name);
[X_raw, ~, current_volatility, curr_p, ~, ret_all, ~] = make_inputs(data);

% Setup sample indices
N = size(X_raw, 1);
num_samples  = N - seq_len - forecast_len + 1;
seq_indices = (1:num_samples)' + (0:seq_len-1);

% ret_all(t) is the return from the bar of feature row t to the NEXT bar (see make_inputs.m), so this row is the
% forecast_len days AFTER that bar. Note: the exported dates (curr_opentimes = opentimes(warmup_period+1:end)) are the
% date of the next bar, i.e. a signal dated D uses information through the close of D-1.
history_Y = zeros(num_samples, forecast_len);
for i = 1:num_samples
    t = i + seq_len - 1;
    history_Y(i, :) = ret_all(t : t+forecast_len-1)';
end

% Initialize variables for parfor static analysis
history_X = [];
history_X_rank_norm_ens = {};
mean_vol_ens = {};
seq_lens_ens = [];
Ks_ens = [];
vote_weights_ens = [];
temporal_lambdas_ens = [];
use_adaptive_k_ens = [];

% Generate universal Y_traj trajectory outcomes
Y_traj = zeros(N, forecast_len);
for t = 1 : N - forecast_len + 1
    Y_traj(t, :) = ret_all(t : t+forecast_len-1)';
end

if has_ensemble
    history_X_rank_norm_ens = cell(num_models, 1);
    norm_single = size(X_raw, 1) * sum(arrayfun(@(m) numel(m.opt_feat_indices) * m.seq_len, ensemble_models)) * 8 > 1.2e9;   % whole-history SP500: store the analog matrices in single precision (RAM)
    mean_vol_ens = cell(num_models, 1);
    seq_lens_ens = zeros(num_models, 1);
    Ks_ens = zeros(num_models, 1);
    vote_weights_ens = zeros(num_models, 1);
    temporal_lambdas_ens = zeros(num_models, 1);
    use_adaptive_k_ens = false(num_models, 1);
    
    open_pool6();

    parfor mi = 1:num_models
        feats = ensemble_models(mi).opt_feat_indices;
        seq_len_m = ensemble_models(mi).seq_len;
        K_m = ensemble_models(mi).K;
        w = ensemble_models(mi).feature_weights;
        nf = numel(feats);
        
        % Build causal sequence bank
        X_flat_m = zeros(N, nf * seq_len_m);
        for f_idx = 1:nf
            f = feats(f_idx);
            col_idx = (f_idx-1)*seq_len_m + (1:seq_len_m);
            for shift = 0:seq_len_m-1
                X_flat_m(seq_len_m:end, col_idx(shift+1)) = X_raw(shift+1 : end - seq_len_m + shift + 1, f) * w(f_idx);
            end
        end
        
        % Global rank pre-normalization (1000x speedup!)
        X_rank_m = rank_rows(X_flat_m);   % = tiedrank(X_flat_m')', vectorised (rank_rows.m)
        X_rank_zero_m = X_rank_m - mean(X_rank_m, 2);
        X_rank_norm_m = X_rank_zero_m ./ (sqrt(sum(X_rank_zero_m.^2, 2)) + 1e-8);
        
        if norm_single, X_rank_norm_m = single(X_rank_norm_m); end
        history_X_rank_norm_ens{mi} = X_rank_norm_m;
        mean_vol_ens{mi} = movmean(current_volatility, [seq_len_m-1 0]);  % trailing window ending at the sequence end (a [0 L-1] window looked L-1 bars into the future)
        seq_lens_ens(mi) = seq_len_m;
        Ks_ens(mi) = K_m;
        vote_weights_ens(mi) = ensemble_models(mi).vote_weight;
        
        % Phase 9 temporal decay
        if isfield(ensemble_models(mi), 'temporal_lambda')
            temporal_lambdas_ens(mi) = ensemble_models(mi).temporal_lambda;
        else
            temporal_lambdas_ens(mi) = 0.0;
        end
        
        % Phase 9 adaptive K flag
        if isfield(ensemble_models(mi), 'use_adaptive_k')
            use_adaptive_k_ens(mi) = ensemble_models(mi).use_adaptive_k;
        else
            use_adaptive_k_ens(mi) = false;
        end
    end
    % Normalize voting weights if not using regime-conditional ensembles
    if ~has_regime_info && sum(vote_weights_ens) > 0
        vote_weights_ens = vote_weights_ens / sum(vote_weights_ens);
    end
    fprintf('Global ranking pre-computation completed for %d ensemble models (1000x Speedup enabled).\n', num_models);
else
    X_all = X_raw(:, opt_feat_indices);
    num_features = size(X_all, 2);
    history_X = zeros(num_samples, num_features * seq_len);
    for i = 1:num_samples
        seq = X_all(i : i+seq_len-1, :);
        history_X(i, :) = seq(:)';
    end
    fprintf('Single model memory bank regenerated with %d samples.\n', num_samples);
end

warmup_period = length(real_btc_prices) - length(curr_p);
curr_opentimes = opentimes(warmup_period+1:end);

% =========================================================================
% Causal K-Nearest Neighbors (No Look-ahead Bias)
% =========================================================================
fprintf('Running K-Nearest Neighbors Analog Forecasting...\n');

Y_pred_traj = zeros(num_samples, forecast_len);
Y_pred_vote_dirs = zeros(num_samples, 1); % Store majority vote directions (with abstention = 0)
Y_pred_raw_vote_dirs = zeros(num_samples, 1); % Store raw vote directions (no abstention)
Conf_arr = zeros(num_samples, 1);   % Per-bar ensemble confidence (exported for honest validation)
Regime_arr = zeros(num_samples, 1); % Per-bar volatility regime
Coh_arr = ones(num_samples, 1);     % Per-bar intra-neighbour analog coherence (meta-model feature)

% Precompute causal volatility vector
vol_21 = causal_regime_vol(ret_all);  % causal: no return after the signal bar (see causal_regime_vol.m)
regime_rows = causal_regime_labels(vol_21);   % rolling causal rank of that volatility (see causal_regime_labels.m)

% Fast path (2026-10-13): every ensemble model's neighbours for all the days it votes on are found in blocks of days with one matrix
% product each (knn_neighbors_block.m) instead of one matrix-vector product per day inside the loop below; the loop only reads them.
% Same days, same causal library (each day only its own past), same K / adaptive-K candidates as before.
nn_d_ens = {}; nn_i_ens = {}; nn_pos_ens = {};
if has_ensemble
    t_all_bt = (1:num_samples)' + seq_len - 1;
    veh_all_bt = t_all_bt - forecast_len;
    ok_bt = veh_all_bt >= max(seq_lens_ens) + max(Ks_ens);
    regimes_of_models_bt = zeros(num_models, 1);
    for mi = 1:num_models
        if isfield(ensemble_models(mi), 'regime'), regimes_of_models_bt(mi) = ensemble_models(mi).regime; end
    end
    if has_regime_info
        reg_bt = regime_rows(t_all_bt);
        reg_has_models_bt = ismember(reg_bt, regimes_of_models_bt);   % a regime without models falls back to all models
    end
    nn_d_ens = cell(num_models, 1); nn_i_ens = cell(num_models, 1); nn_pos_ens = cell(num_models, 1);
    for mi = 1:num_models
        if has_regime_info
            sel_bt = ok_bt & ((reg_bt == regimes_of_models_bt(mi)) | ~reg_has_models_bt);
        else
            sel_bt = ok_bt;
        end
        if use_adaptive_k_ens(mi), Kq_bt = min(Ks_ens(mi) + 8, 20); else, Kq_bt = Ks_ens(mi); end
        [nn_d_ens{mi}, nn_i_ens{mi}] = knn_neighbors_block(history_X_rank_norm_ens{mi}, t_all_bt(sel_bt), seq_lens_ens(mi), ...
            veh_all_bt(sel_bt), Kq_bt);
        pos_bt = zeros(num_samples, 1);
        pos_bt(sel_bt) = 1:nnz(sel_bt);
        nn_pos_ens{mi} = pos_bt;
    end
end

open_pool6();

parfor i = 1:num_samples
    t = i + seq_len - 1;
    valid_history_end = t - forecast_len;
    
    if has_ensemble
        if valid_history_end < max(seq_lens_ens) + max(Ks_ens)
            Y_pred_traj(i, :) = zeros(1, forecast_len);
            Y_pred_vote_dirs(i) = 0;
            Y_pred_raw_vote_dirs(i) = 0;
            continue;
        end
    else
        if i - forecast_len < K
            Y_pred_traj(i, :) = zeros(1, forecast_len);
            Y_pred_vote_dirs(i) = 0;
            Y_pred_raw_vote_dirs(i) = 0;
            continue;
        end
    end
    
    try
        if has_ensemble
            Y_pred_models = zeros(num_models, forecast_len);
            model_dirs = zeros(num_models, 1);
            
            % Dynamically classify current volatility regime causally
            current_regime = 0;
            if has_regime_info
                current_regime = regime_rows(t);
            end
            
            % Resolve active models and normalize their weights for the current regime
            active_models_mask = true(num_models, 1);
            if has_regime_info
                regimes_of_models = zeros(num_models, 1);
                for mi = 1:num_models
                    if isfield(ensemble_models(mi), 'regime')
                        regimes_of_models(mi) = ensemble_models(mi).regime;
                    end
                end
                if any(regimes_of_models == current_regime)
                    active_models_mask = (regimes_of_models == current_regime);
                end
            end
            
            active_weights = zeros(num_models, 1);
            for mi = 1:num_models
                if active_models_mask(mi)
                    active_weights(mi) = ensemble_models(mi).vote_weight;
                end
            end
            
            if sum(active_weights) > 0
                active_weights = active_weights / sum(active_weights);
            else
                active_weights(active_models_mask) = 1 / sum(active_models_mask);
            end
            
            all_paths_returns_pooled = [];
            all_paths_weights_pooled = [];
            
            for mi = 1:num_models
                if ~active_models_mask(mi), continue; end
                
                seq_len_m = seq_lens_ens(mi);
                K_m = Ks_ens(mi);
                mean_vol_m = mean_vol_ens{mi};
                
                % Spearman-distance neighbours of this day, precomputed in blocks before the loop (knn_neighbors_block.m)
                p_bt = nn_pos_ens{mi}(i);
                n_past = valid_history_end - seq_len_m + 1;   % rows seq_len_m .. valid_history_end form this day's library
                
                % Phase 9: Adaptive K
                K_effective = K_m;
                if use_adaptive_k_ens(mi)
                    K_max_adapt = min(K_m + 8, 20);
                    K_min_adapt = max(3, K_m - 4);
                    dv_all = nn_d_ens{mi}(p_bt, 1:K_max_adapt)';
                    idx_all_rel = nn_i_ens{mi}(p_bt, 1:K_max_adapt)' - seq_len_m + 1;
                    
                    median_dist = median(dv_all(1:K_m));
                    kth_dist = dv_all(K_m);
                    if kth_dist > 1e-10
                        density_ratio = median_dist / kth_dist;
                    else
                        density_ratio = 1.0;
                    end
                    K_effective = round(K_m * (1 + (1 - density_ratio)));
                    K_effective = max(K_min_adapt, min(K_max_adapt, K_effective));
                    
                    distances = dv_all(1:K_effective);
                    idx_rel = idx_all_rel(1:K_effective);
                else
                    distances = nn_d_ens{mi}(p_bt, 1:K_m)';
                    idx_rel = nn_i_ens{mi}(p_bt, 1:K_m)' - seq_len_m + 1;
                end
                
                distances = distances(:);
                idx_rel = idx_rel(:);
                
                % Absolute indices
                knn_idx = idx_rel + seq_len_m - 1;
                
                % Phase 9: Temporal decay weighting
                lam = temporal_lambdas_ens(mi);
                if lam > 0
                    ages = (n_past - idx_rel) / n_past;  % 0=newest, 1=oldest
                    weights = (1 ./ (distances + 1e-8)) .* exp(-lam * ages);
                else
                    weights = 1 ./ (distances + 1e-8);
                end
                weights = weights / sum(weights);
                
                % Vol scaling
                sigma_current = mean_vol_m(t);
                scaled_past_Y = zeros(K_effective, forecast_len);
                for j = 1:K_effective
                    neigh_idx = knn_idx(j);
                    sigma_neigh = mean_vol_m(neigh_idx);
                    vol_scale = sigma_current / (sigma_neigh + 1e-8);
                    vol_scale = min(max(vol_scale, 0.2), 5.0);
                    scaled_past_Y(j, :) = Y_traj(neigh_idx, :) * vol_scale;
                end
                
                all_paths_returns_pooled = [all_paths_returns_pooled; scaled_past_Y];
                all_paths_weights_pooled = [all_paths_weights_pooled; active_weights(mi) * weights];
                
                Y_pred_models(mi, :) = sum(weights .* scaled_past_Y, 1);
                model_dirs(mi) = sign(sum(Y_pred_models(mi, :)));
            end
            
            % Weighted average predicted trajectory
            Y_pred_traj(i, :) = sum(active_weights .* Y_pred_models, 1);
            
            % Intra-neighbor analog coherence
            if ~isempty(all_paths_returns_pooled)
                path_endpoints = sum(all_paths_returns_pooled, 2);
                norm_w = all_paths_weights_pooled / (sum(all_paths_weights_pooled) + 1e-8);
                analog_coherence = abs(sum(norm_w .* sign(path_endpoints)));
            else
                analog_coherence = 1.0;
            end
            
            % Weighted voting
            v_sum = sum(active_weights .* model_dirs);
            
            % Raw prediction (no thresholding)
            if v_sum > 0
                Y_pred_raw_vote_dirs(i) = 1;
            elseif v_sum < 0
                Y_pred_raw_vote_dirs(i) = -1;
            else
                Y_pred_raw_vote_dirs(i) = sign(sum(Y_pred_traj(i, :)));
            end
            
            % Phase 9b: Selective Trading Confidence & Coherence calculation
            abstention_threshold = 0.0;
            coherence_threshold = 0.0;
            conf_type = 1;
            if has_regime_info && current_regime > 0
                abstention_threshold = regime_ensemble_results.abstention_thresholds(current_regime);
                if isfield(regime_ensemble_results, 'regime_best_conf_types')
                    conf_type = regime_ensemble_results.regime_best_conf_types(current_regime);
                end
                if isfield(regime_ensemble_results, 'coherence_thresholds')
                    coherence_threshold = regime_ensemble_results.coherence_thresholds(current_regime);
                end
            end
            
            % Calculate confidence depending on conf_type
            if conf_type == 1
                confidence = abs(v_sum);
            elseif conf_type == 2
                consensus_dir = sign(v_sum);
                if consensus_dir == 0
                    confidence = 0;
                else
                    confidence = sum(active_weights(model_dirs == consensus_dir));
                end
            else
                consensus_dir = sign(v_sum);
                if consensus_dir == 0
                    confidence = 0;
                else
                    agreement_val = sum(active_weights(model_dirs == consensus_dir));
                    confidence = abs(v_sum) * agreement_val;
                end
            end
            
            Conf_arr(i) = confidence;
            Regime_arr(i) = current_regime;
            Coh_arr(i) = analog_coherence;

            % Selective Trading Decision
            if confidence < abstention_threshold || analog_coherence < coherence_threshold
                Y_pred_vote_dirs(i) = 0; % Abstain
            else
                Y_pred_vote_dirs(i) = Y_pred_raw_vote_dirs(i);
            end
        else
            % Database of valid historical patterns and their outcomes
            % history_X / history_Y are indexed by SAMPLE (sample j ends at row j+seq_len-1, label reaches j+seq_len+F-2);
            % the last sample whose label is complete before the query's row is i - forecast_len (not t - forecast_len).
            past_X = history_X(1:i-forecast_len, :);
            past_Y = history_Y(1:i-forecast_len, :);
            query_X = history_X(i, :);
            
            % Vectorized fast distance evaluation
            if strcmp(best_dist, 'cosine')
                past_X_cos = past_X ./ (sqrt(sum(past_X.^2, 2)) + 1e-8);
                query_X_cos = query_X ./ (sqrt(sum(query_X.^2, 2)) + 1e-8);
                dists = 1 - (past_X_cos * query_X_cos');
                [distances_val, knn_idx] = mink(dists, K);
            elseif strcmp(best_dist, 'correlation')
                past_X_zero = past_X - mean(past_X, 2);
                past_X_corr = past_X_zero ./ (sqrt(sum(past_X_zero.^2, 2)) + 1e-8);
                query_X_zero = query_X - mean(query_X, 2);
                query_X_corr = query_X_zero ./ (sqrt(sum(query_X_zero.^2, 2)) + 1e-8);
                dists = 1 - (past_X_corr * query_X_corr');
                [distances_val, knn_idx] = mink(dists, K);
            elseif strcmp(best_dist, 'spearman')
                all_X = [past_X; query_X];
                all_X_rank = tiedrank(all_X')';
                all_X_rank_zero = all_X_rank - mean(all_X_rank, 2);
                all_X_rank_norm = all_X_rank_zero ./ (sqrt(sum(all_X_rank_zero.^2, 2)) + 1e-8);
                
                past_X_norm = all_X_rank_norm(1:end-1, :);
                query_X_norm = all_X_rank_norm(end, :);
                dists = 1 - (past_X_norm * query_X_norm');
                [distances_val, knn_idx] = mink(dists, K);
            else
                [knn_idx, distances_val] = knnsearch(past_X, query_X, 'K', K, 'Distance', best_dist);
            end
            
            distances_val = distances_val(:);
            knn_idx = knn_idx(:);
            
            % Dynamic weighting based on weight_mode
            if strcmp(weight_mode, 'exponential')
                tau = median(distances_val) + 1e-8;
                weights = exp(-distances_val / tau);
            else
                weights = 1 ./ (distances_val + 1e-8);
            end
            weights = weights / sum(weights);
            
            % Dynamic Volatility Scaling (Strategy 2: Mean sequence volatility)
            sigma_current = mean(current_volatility(i : i + seq_len - 1));
            scaled_past_Y = zeros(K, forecast_len);
            for j = 1:K
                neigh_idx = knn_idx(j);
                sigma_neigh = mean(current_volatility(neigh_idx : neigh_idx + seq_len - 1));
                vol_scale = sigma_current / (sigma_neigh + 1e-8);
                vol_scale = min(max(vol_scale, 0.2), 5.0);
                scaled_past_Y(j, :) = past_Y(neigh_idx, :) * vol_scale;
            end
            
            Y_pred_traj(i, :) = sum(weights .* scaled_past_Y, 1);
            Y_pred_vote_dirs(i) = sign(sum(Y_pred_traj(i, :)));
            Y_pred_raw_vote_dirs(i) = Y_pred_vote_dirs(i);
        end
    catch
        Y_pred_traj(i, :) = zeros(1, forecast_len);
        Y_pred_vote_dirs(i) = 0;
        Y_pred_raw_vote_dirs(i) = 0;
    end
end

% =========================================================================
% Evaluation
% =========================================================================
% Calculate the cumulative horizon return for actual and predicted paths
actual_cum_return = sum(history_Y, 2);
pred_cum_return = sum(Y_pred_traj, 2);

% Only evaluate on samples where we had enough history to make a real prediction
% First sample that can have a prediction: its history bound (t - forecast_len) must reach the longest sequence + K.
if has_ensemble
    first_pred = max(forecast_len + K, max(seq_lens_ens) + max(Ks_ens) + forecast_len - seq_len + 1);
else
    first_pred = forecast_len + K;
end
eval_idx = first_pred : num_samples;

actual_dir = sign(actual_cum_return(eval_idx));
pred_dir_mean = sign(pred_cum_return(eval_idx));
pred_dir_raw_vote = Y_pred_raw_vote_dirs(eval_idx);
pred_dir_active_vote = Y_pred_vote_dirs(eval_idx);

valid_idx = actual_dir ~= 0;
num_valid = sum(valid_idx);

% Calculate Full-History Directional Accuracy (Raw vs Active)
dir_acc_full_mean = sum(actual_dir(valid_idx) == pred_dir_mean(valid_idx)) / num_valid * 100;
dir_acc_full_raw_vote = sum(actual_dir(valid_idx) == pred_dir_raw_vote(valid_idx)) / num_valid * 100;

active_mask_full = pred_dir_active_vote ~= 0;
valid_active_full = active_mask_full & valid_idx;
if sum(valid_active_full) > 0
    dir_acc_full_active_vote = sum(actual_dir(valid_active_full) == pred_dir_active_vote(valid_active_full)) / sum(valid_active_full) * 100;
else
    dir_acc_full_active_vote = 0.0;
end
coverage_full = sum(active_mask_full) / length(eval_idx) * 100;
price_mae_full = mean(abs(actual_cum_return(eval_idx) - pred_cum_return(eval_idx))) * 100;

% Calculate Held-Out Test Set Directional Accuracy (matching train_knn.m split or user-specified test_fraction)
test_frac = 0.20;
if exist('test_fraction', 'var') && ~isempty(test_fraction) && isnumeric(test_fraction) && test_fraction > 0 && test_fraction < 0.9
    test_frac = double(test_fraction);
end
test_start = round(num_samples * (1 - test_frac));
test_idx = test_start : num_samples;

actual_dir_test = sign(actual_cum_return(test_idx));
pred_dir_test_mean = sign(pred_cum_return(test_idx));
pred_dir_test_raw_vote = Y_pred_raw_vote_dirs(test_idx);
pred_dir_test_active_vote = Y_pred_vote_dirs(test_idx);
valid_test = actual_dir_test ~= 0;
num_valid_test = sum(valid_test);

dir_acc_test_mean = sum(actual_dir_test(valid_test) == pred_dir_test_mean(valid_test)) / num_valid_test * 100;
dir_acc_test_raw_vote = sum(actual_dir_test(valid_test) == pred_dir_test_raw_vote(valid_test)) / num_valid_test * 100;

active_mask_test = pred_dir_test_active_vote ~= 0;
valid_active_test = active_mask_test & valid_test;
if sum(valid_active_test) > 0
    dir_acc_test_active_vote = sum(actual_dir_test(valid_active_test) == pred_dir_test_active_vote(valid_active_test)) / sum(valid_active_test) * 100;
else
    dir_acc_test_active_vote = 0.0;
end
coverage_test = sum(active_mask_test) / length(test_idx) * 100;
price_mae_test = mean(abs(actual_cum_return(test_idx) - pred_cum_return(test_idx))) * 100;

% Export the per-bar causal predictions so core/validation.py can score them without overlap
% double-counting (consecutive bars share 20 of 21 forward days) and over fixed calendar blocks.
try
    n_bar = num_samples;
    t_end = (1:n_bar)' + seq_len - 1;
    t_end = min(t_end, length(curr_opentimes));
    oos_tbl = table(string(datestr(curr_opentimes(t_end), 'yyyy-mm-dd')), Y_pred_raw_vote_dirs, Y_pred_vote_dirs, ...
        Conf_arr, Regime_arr, actual_cum_return, pred_cum_return, Coh_arr, ...
        'VariableNames', {'date', 'raw_dir', 'active_dir', 'confidence', 'regime', 'actual_cum_return', ...
                          'pred_cum_return', 'coherence'});
    oos_tbl = oos_tbl(eval_idx, :);
    writetable(oos_tbl, fullfile('data', [asset_name '_oos_predictions.csv']));
    fprintf('Per-bar OOS predictions exported (%d rows).\n', height(oos_tbl));
catch ME_oos
    fprintf('[OOS export] Notice: %s\n', ME_oos.message);
end

% Run Comprehensive Financial Trade Simulation on Active Ensemble Signals
tm_active_full = simulate_model_trades(pred_dir_active_vote, actual_cum_return(eval_idx), forecast_len, [2, 3, 4, 5, 6, 7]);
tm_active_test = simulate_model_trades(pred_dir_test_active_vote, actual_cum_return(test_idx), forecast_len, [2, 3, 4, 5, 6, 7]);

fprintf('\n========================================================================\n');
fprintf('  %d-DAY KNN ANALOG FORECASTING BACKTEST ANALYTICS\n', forecast_len);
fprintf('========================================================================\n');
if has_ensemble
    fprintf('  --- Full History (Causal Backtest) ---\n');
    fprintf('  Raw Mean Trajectory Accuracy:   %.2f%% (MAE = %.4f%%)\n', dir_acc_full_mean, price_mae_full);
    fprintf('  Raw Ensemble Vote Accuracy:     %.2f%%\n', dir_acc_full_raw_vote);
    fprintf('  Active Ensemble Vote Accuracy:  %.2f%% (Coverage = %.1f%%)\n', dir_acc_full_active_vote, coverage_full);
    
    fprintf('\n  --- Held-Out Test Set (Out-of-Sample) ---\n');
    fprintf('  Raw Mean Trajectory Accuracy:   %.2f%% (MAE = %.4f%%)\n', dir_acc_test_mean, price_mae_test);
    fprintf('  Raw Ensemble Vote Accuracy:     %.2f%%\n', dir_acc_test_raw_vote);
    fprintf('  Active Ensemble Vote Accuracy:  %.2f%% (Coverage = %.1f%%)\n', dir_acc_test_active_vote, coverage_test);
else
    fprintf('  Full-History Causal Accuracy:          %.2f%% (MAE = %.4f%%)\n', dir_acc_full_mean, price_mae_full);
    fprintf('  Held-Out Test Set Accuracy:            %.2f%% (MAE = %.4f%%)\n', dir_acc_test_mean, price_mae_test);
end
fprintf('========================================================================\n');

fprintf('\n====================================================================================================\n');
fprintf('  ACTIVE ENSEMBLE FINANCIAL TRADE PERFORMANCE (Out-of-Sample Held-Out Test Set)\n');
fprintf('====================================================================================================\n');
if ~isempty(tm_active_test.lev_metrics) && numel(tm_active_test.lev_metrics) >= 4
    fprintf('  %-18s | %-12s | %-12s | %-12s | %-12s | %-12s\n', 'Metric', 'Unleveraged 1x', '2x Leverage', '3x Leverage', '5x Leverage', '7x Leverage');
    fprintf('  -------------------|--------------|--------------|--------------|--------------|--------------\n');
    fprintf('  %-18s | %11.2f%% | %11.2f%% | %11.2f%% | %11.2f%% | %11.2f%%\n', 'Directional Acc', tm_active_test.dir_acc, tm_active_test.dir_acc, tm_active_test.dir_acc, tm_active_test.dir_acc, tm_active_test.dir_acc);
    fprintf('  %-18s | %11.2f%% | %11.2f%% | %11.2f%% | %11.2f%% | %11.2f%%\n', 'Win Rate', tm_active_test.win_rate, tm_active_test.lev_metrics(1).win_rate, tm_active_test.lev_metrics(2).win_rate, tm_active_test.lev_metrics(3).win_rate, tm_active_test.lev_metrics(4).win_rate);
    fprintf('  %-18s | %12.2f | %12.2f | %12.2f | %12.2f | %12.2f\n', 'Profit Factor', tm_active_test.profit_factor, tm_active_test.lev_metrics(1).profit_factor, tm_active_test.lev_metrics(2).profit_factor, tm_active_test.lev_metrics(3).profit_factor, tm_active_test.lev_metrics(4).profit_factor);
    fprintf('  %-18s | %12.2f | %12.2f | %12.2f | %12.2f | %12.2f\n', 'Sharpe Ratio', tm_active_test.sharpe, tm_active_test.lev_metrics(1).sharpe, tm_active_test.lev_metrics(2).sharpe, tm_active_test.lev_metrics(3).sharpe, tm_active_test.lev_metrics(4).sharpe);
    fprintf('  %-18s | %12.2f | %12.2f | %12.2f | %12.2f | %12.2f\n', 'Sortino Ratio', tm_active_test.sortino, tm_active_test.lev_metrics(1).sortino, tm_active_test.lev_metrics(2).sortino, tm_active_test.lev_metrics(3).sortino, tm_active_test.lev_metrics(4).sortino);
    fprintf('  %-18s | %+11.1f%% | %+11.1f%% | %+11.1f%% | %+11.1f%% | %+11.1f%%\n', 'Total Return', tm_active_test.total_return, tm_active_test.lev_metrics(1).total_return, tm_active_test.lev_metrics(2).total_return, tm_active_test.lev_metrics(3).total_return, tm_active_test.lev_metrics(4).total_return);
    fprintf('  %-18s | %+11.1f%% | %+11.1f%% | %+11.1f%% | %+11.1f%% | %+11.1f%%\n', 'CAGR', tm_active_test.cagr, tm_active_test.lev_metrics(1).cagr, tm_active_test.lev_metrics(2).cagr, tm_active_test.lev_metrics(3).cagr, tm_active_test.lev_metrics(4).cagr);
    fprintf('  %-18s | %11.1f%% | %11.1f%% | %11.1f%% | %11.1f%% | %11.1f%%\n', 'Max Drawdown', tm_active_test.max_drawdown*100, tm_active_test.lev_metrics(1).max_drawdown*100, tm_active_test.lev_metrics(2).max_drawdown*100, tm_active_test.lev_metrics(3).max_drawdown*100, tm_active_test.lev_metrics(4).max_drawdown*100);
    fprintf('  %-18s | %12d | %12d | %12d | %12d | %12d\n', 'Liquidations', 0, tm_active_test.lev_metrics(1).liquidation_count, tm_active_test.lev_metrics(2).liquidation_count, tm_active_test.lev_metrics(3).liquidation_count, tm_active_test.lev_metrics(4).liquidation_count);
else
    fprintf('  Note: No active trades triggered on held-out test partition.\n');
end
fprintf('====================================================================================================\n');

% =========================================================================
% Plotting: Predicted vs Actual
% =========================================================================
fig_visible = get(0, 'DefaultFigureVisible');
fig = figure('Name', 'Analog Forecasting Backtest Results', 'Position', [100, 100, 1200, 600], 'Visible', fig_visible);

% Subplot 1: Scatter of Returns (Actual vs Predicted)
subplot(1, 2, 1);
scatter(actual_cum_return(eval_idx), pred_cum_return(eval_idx), 15, 'filled', 'MarkerFaceAlpha', 0.5);
hold on;
% Draw lines for quadrants
xline(0, 'k--', 'LineWidth', 1);
yline(0, 'k--', 'LineWidth', 1);
xlabel(sprintf('Actual %d-Day Return (Log)', forecast_len));
ylabel(sprintf('Predicted %d-Day Return (Log)', forecast_len));
title(sprintf('%d-Day Returns: Predicted vs Actual', forecast_len));
grid on;

% Subplot 2: Time-Series Overlay of recent predictions
subplot(1, 2, 2);
% Plot the last 200 days of the actual processed price
plot_start = max(1, length(curr_p) - 200);
plot(curr_opentimes(plot_start:end), curr_p(plot_start:end), 'k-', 'LineWidth', 1.5, 'DisplayName', 'Actual BTC Price');
hold on;

% Overlay the predicted trajectories for the last 5 forecast points
plot_window = 200;
i_start = max(eval_idx(1), num_samples - plot_window + seq_len);
num_overlays = 5;

if num_samples > i_start
    step = floor((num_samples - i_start) / num_overlays);
    step = max(1, step);
    overlay_indices = (num_samples - num_overlays*step) : step : num_samples;
else
    overlay_indices = num_samples;
end

colors = lines(num_overlays+1);
c_idx = 1;

for i = overlay_indices
    % The pattern ends at i + seq_len - 1
    t = i + seq_len - 1;
    start_price_val = curr_p(t);
    
    pred_path_returns = Y_pred_traj(i, :);
    
    % Cumulative sum of log returns
    cum_returns = cumsum(pred_path_returns);
    pred_price_path = start_price_val * exp(cum_returns);
    
    % Plot it
    last_date = curr_opentimes(t);
    plot_x = last_date + (1:forecast_len); % Assumes daily
    plot(plot_x, pred_price_path, '--', 'Color', colors(c_idx,:), 'LineWidth', 2, ...
         'DisplayName', sprintf('Forecast starting %s', datestr(last_date, 'mm/dd')));
    
    % Mark the start point
    plot(last_date, start_price_val, 'o', 'Color', colors(c_idx,:), 'MarkerFaceColor', colors(c_idx,:));
    
    c_idx = c_idx + 1;
end

title(sprintf('Recent %d-Day Analog Forecasts vs Actual Price', forecast_len));
xlabel('Date');
ylabel('Price (USDT)');
legend('Location', 'best');
grid on;
if ~strcmp(get(0, 'DefaultFigureVisible'), 'off')
    set(fig, 'Visible', 'on');
    drawnow;
else
    set(fig, 'Visible', 'off');
    close(fig);
end

% =========================================================================
% Export Structured JSON for OmniKNN Web Hub & API
% =========================================================================
try
    bt_out = struct();
    bt_out.asset_id = asset_name;
    bt_out.forecast_len = forecast_len;
    bt_out.total_tested_cycles = length(test_idx);
    bt_out.active_trades = sum(active_mask_test);
    bt_out.abstain_trades = length(test_idx) - sum(active_mask_test);
    bt_out.coverage_pct = round(coverage_test, 1);
    bt_out.directional_accuracy_pct = round(dir_acc_test_active_vote, 2);
    bt_out.win_rate_pct = round(tm_active_test.win_rate, 2);
    bt_out.profit_factor = round(tm_active_test.profit_factor, 2);
    bt_out.sharpe = round(tm_active_test.sharpe, 2);
    bt_out.sortino = round(tm_active_test.sortino, 2);
    bt_out.net_return_pct = round(tm_active_test.total_return, 2);
    bt_out.cagr = round(tm_active_test.cagr, 2);
    bt_out.max_drawdown_pct = round(tm_active_test.max_drawdown * 100, 2);
    bt_out.starting_capital = 10000;
    bt_out.final_equity = round(10000 * (1 + tm_active_test.total_return / 100), 2);
    
    % Generate Equity Curve points
    eq_pts = {};
    step_eq = max(1, floor(length(test_idx) / 60));
    % test_idx holds SAMPLE indices; the sample's last feature row is test_idx + seq_len - 1, and curr_opentimes / curr_p
    % are indexed by feature row (opentimes / real_btc_prices are indexed by raw bar and are ~warmup bars apart).
    test_rows = min(test_idx + seq_len - 1, numel(curr_p));
    pt_count = 0;
    for k_pt = 1:step_eq:length(test_idx)
        pt_row = test_rows(k_pt);
        cum_ret_so_far = sum(actual_cum_return(test_idx(1:k_pt)) .* pred_dir_test_active_vote(1:k_pt));
        eq_val = round(10000 * exp(cum_ret_so_far / max(1, forecast_len)), 2);
        d_str = datestr(curr_opentimes(min(pt_row, numel(curr_opentimes))), 'yyyy-mm-dd');
        bench_val = round(10000 * curr_p(pt_row) / curr_p(test_rows(1)), 2);
        pt_count = pt_count + 1;
        eq_pts{pt_count} = struct('date', d_str, 'equity', eq_val, 'benchmark', bench_val);
    end
    bt_out.equity_curve = eq_pts;
    
    % Recent trades list
    recent_tr = {};
    recent_n = min(25, length(test_idx));
    for r_i = 1:recent_n
        t_sub_idx = length(test_idx) - recent_n + r_i;
        bar_real_idx = test_idx(t_sub_idx);
        p_dir = pred_dir_test_active_vote(t_sub_idx);
        if p_dir == 0, continue; end
        dir_s = 'LONG';
        if p_dir == -1, dir_s = 'SHORT'; end
        act_ret = actual_cum_return(bar_real_idx);
        pnl = (act_ret * p_dir) * 100;
        reg_val = 2;
        thresh_val = 60.0;
        if has_regime_info
            t_bar = min(length(vol_21), bar_real_idx + seq_len - 1);
            reg_val = regime_rows(t_bar);
            if isfield(regime_ensemble_results, 'abstention_thresholds')
                thresh_val = round(regime_ensemble_results.abstention_thresholds(reg_val) * 100, 1);
            end
        end
        conf_val = round(dir_acc_test_active_vote, 1);
        dollar_val = round(10000 * pnl / 100, 2);
        recent_tr{end+1} = struct('date', datestr(curr_opentimes(min(bar_real_idx + seq_len - 1, numel(curr_opentimes))), 'yyyy-mm-dd'), ...
            'regime', reg_val, ...
            'direction', dir_s, ...
            'confidence', conf_val, ...
            'threshold', thresh_val, ...
            'pnl_pct', round(pnl, 2), ...
            'dollar_pnl', dollar_val, ...
            'result', ternary(pnl >= 0, 'WIN', 'LOSS'));
    end
    bt_out.recent_trades = recent_tr;

    % Export to data/<asset_name>_backtest.json
    bt_json_path = fullfile('data', [asset_name '_backtest.json']);
    fid_bt = fopen(bt_json_path, 'w');
    if fid_bt ~= -1
        fwrite(fid_bt, jsonencode(bt_out), 'char');
        fclose(fid_bt);
        fprintf('Backtest JSON exported to %s\n', bt_json_path);
    end
    if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
        fid_bt0 = fopen(fullfile('data', 'BTC_backtest.json'), 'w');
        if fid_bt0 ~= -1
            fwrite(fid_bt0, jsonencode(bt_out), 'char');
            fclose(fid_bt0);
        end
    end
catch ME_bt_json
    fprintf('[Backtest JSON Export] Notice: %s\n', ME_bt_json.message);
end

close_pool();   % leave no parallel pool open after this asset
bt = struct('dir_acc_test_active_vote', dir_acc_test_active_vote, 'profit_factor', tm_active_test.profit_factor);
end

function run_script(name)
% Run a MATLAB script in this function's own workspace (the training scripts clear their workspace).
eval(name);
end

function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end

