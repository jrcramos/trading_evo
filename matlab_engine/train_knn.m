% train_knn.m
% Hyperparameter Grid Search for KNN Analog Forecasting with Volatility Scaling
% Searches over seq_len, K, and distance metric.
% Evaluates on a held-out final ~10% of data and saves the best configuration.
all_figs = findall(groot, 'Type', 'figure');
if ~isempty(all_figs)
    for f_idx = 1:length(all_figs)
        if ~strcmp(all_figs(f_idx).Name, 'BTC Forecasting Dashboard')
            close(all_figs(f_idx));
        end
    end
end
clearvars -except t_start scenario asset_name
if ~exist('scenario', 'var')
    try
        scenario = evalin('base', 'scenario');
    catch
        scenario = 1;
    end
end
if ~exist('asset_name', 'var')
    try
        asset_name = evalin('base', 'asset_name');
    catch
        asset_name = 'BTC';
    end
end
if isempty(asset_name), asset_name = 'BTC'; end
asset_name = upper(char(asset_name));

rng default % For reproducibility
warning('off', 'MATLAB:table:ModifiedAndSavedVarnames')

% =========================================================================
% Load Data
% =========================================================================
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
        opentimes = datetime(extractBefore(string(col1), 11), 'InputFormat', 'yyyy-MM-dd');
    elseif isa(col1, 'datetime')
        opentimes = col1;
    else
        opentimes = datetime(col1, 'ConvertFrom', 'posixtime');
    end
end


[X_raw, ~, current_volatility, ~, ~, ret_all, feature_names_all, start_price] = make_inputs(data);

% If running Scenario 2 (Full Reset), rebuild the entire ensemble only if not already freshly generated
if exist('scenario', 'var') && scenario == 2
    asset_res_file_check = fullfile('data', [asset_name '_heterogeneous_search_results.mat']);
    if ~exist(asset_res_file_check, 'file') && (strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT'))
        asset_res_file_check = 'heterogeneous_search_results.mat';
    end
    need_rebuild = true;
    if isfile(asset_res_file_check)
        f_info = dir(asset_res_file_check);
        % If modified within last 15 minutes, it was already rebuilt in Step 2 of run_pipeline
        if (now - f_info.datenum) * 24 * 60 < 15
            need_rebuild = false;
            fprintf('Found freshly compiled ensemble search results for %s (skipping redundant rebuild).\n', asset_name);
        end
    end
    if need_rebuild
        try
            rebuild_ensemble(X_raw, ret_all, feature_names_all, asset_name);
        catch ME
            fprintf('Note: rebuild_ensemble encountered warning: %s\n', ME.message);
        end
    end
end
feature_names = feature_names_all;

% Select optimal feature subset (dynamically synchronized with refined ensemble)
asset_res_file = fullfile('data', [asset_name '_heterogeneous_search_results.mat']);
if ~exist(asset_res_file, 'file') && (strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT'))
    asset_res_file = 'heterogeneous_search_results.mat';
end

if ~exist(asset_res_file, 'file')
    fprintf('No ensemble search results found for %s. Auto-rebuilding from scratch...\n', asset_name);
    rebuild_ensemble(X_raw, ret_all, feature_names_all, asset_name);
end

if exist(asset_res_file, 'file')
    try
        loaded_res = load(asset_res_file);
        opt_feat_indices = loaded_res.final_ensemble{1}.opt_feat_indices;
    catch
        opt_feat_indices = [22, 24, 39, 52, 56, 67, 70, 74, 78, 87, 140, 149];
    end
else
    opt_feat_indices = [22, 24, 39, 52, 56, 67, 70, 74, 78, 87, 140, 149];
end
X_all = X_raw(:, opt_feat_indices);
feature_names = feature_names(opt_feat_indices);

fprintf('Selected optimal features:\n');
for f = 1:numel(feature_names)
    fprintf('  - %s (Original Index %d)\n', feature_names{f}, opt_feat_indices(f));
end

fig_feat = figure('Visible', 'off');
for i=1:size(X_all,2)
    subplot(size(X_all,2),1,i)
    plot(X_all(:,i)./max(abs(X_all(:,i)))); hold on; plot(real_btc_prices(start_price:end-1)./max(real_btc_prices(start_price:end-1)))
    title(replace(feature_names{i},'_', '-')); 
end
close(fig_feat);

N = size(X_all, 1);
ys_tr = []; ys_ho = []; ys_sel = [];
if yearsplit_active(), yearsplit_check(asset_name); [ys_tr, ys_ho, ~, ys_sel] = yearsplit_masks(data, N, 21); end

% =========================================================================
% Grid Search Parameters
% =========================================================================
% Primary (best DirAcc): Hor=21 | seq_len=28 | K=6
seq_lens      = [28];                % Lookback windows
forecast_lens = [21];                % Prediction horizons
K_values      = [6];                 % Nearest neighbors
distances     = {'spearman'}; % Spearman is clearly the best metric for this problem
weight_modes  = {'inverse', 'exponential'}; % Both weighting methods tested

% Selection window for the hyperparameter grid: 30%..45% of history (see test_idx below).

% =========================================================================
% Build Combination Grid
% =========================================================================
% Count exact combinations first to preallocate precisely
exact_combos = 0;
for f = 1:numel(forecast_lens)
    for s = 1:numel(seq_lens)
        for k = 1:numel(K_values)
            for d = 1:numel(distances)
                for w = 1:numel(weight_modes)
                    if forecast_lens(f) <= seq_lens(s)
                        exact_combos = exact_combos + 1;
                    end
                end
            end
        end
    end
end

grid_combos = repmat(struct('forecast_len', 0, 'seq_len', 0, 'K', 0, 'distance', '', 'weight_mode', ''), exact_combos, 1);
idx = 1;
for f = 1:numel(forecast_lens)
    for s = 1:numel(seq_lens)
        for k = 1:numel(K_values)
            for d = 1:numel(distances)
                for w = 1:numel(weight_modes)
                    if forecast_lens(f)<=seq_lens(s)
                        grid_combos(idx).forecast_len = forecast_lens(f);
                        grid_combos(idx).seq_len = seq_lens(s);
                        grid_combos(idx).K = K_values(k);
                        grid_combos(idx).distance = distances{d};
                        grid_combos(idx).weight_mode = weight_modes{w};
                        idx = idx + 1;
                    end
                end
            end
        end
    end
end

total_combos  = exact_combos;
tstart=tic;
fprintf('Starting grid search: %d combinations to evaluate...\n\n', total_combos);

% Pre-allocate results array of structs
results = repmat(struct('forecast_len', 0, 'seq_len', 0, 'K', 0, 'distance', '', 'weight_mode', '', ...
                        'dir_acc_test', 0, 'dir_acc_val', 0, 'price_mae_test', 0, ...
                        'sharpe', 0, 'sortino', 0, 'win_rate', 0, 'profit_factor', 0, ...
                        'cagr', 0, 'max_drawdown', 0, 'composite_score', 0), total_combos, 1);

% =========================================================================
% Grid Search Loop (PARALLEL)
% =========================================================================
fprintf('Starting sequential evaluation...\n');

for c = 1:total_combos
    combo = grid_combos(c);
    forecast_len = combo.forecast_len;
    seq_len = combo.seq_len;
    K = combo.K;
    dist = combo.distance;
    weight_mode = combo.weight_mode;
    
    num_features  = size(X_all, 2);
    num_samples   = N - seq_len - forecast_len + 1;
    
    if num_samples < 100
        results(c) = struct('forecast_len', forecast_len, 'seq_len', seq_len, 'K', K, 'distance', dist, ...
                            'weight_mode', weight_mode, 'dir_acc_test', 0, 'dir_acc_val', 0, 'price_mae_test', 0, ...
                            'sharpe', 0, 'sortino', 0, 'win_rate', 0, 'profit_factor', 0, ...
                            'cagr', 0, 'max_drawdown', 0, 'composite_score', 0);
        continue;
    end
    
    % Build flattened sequences inside the worker to avoid massive memory transfer overhead
    X_flat = zeros(num_samples, num_features * seq_len);
    Y_traj = zeros(num_samples, forecast_len);
    
    for i = 1:num_samples
        seq = X_all(i : i+seq_len-1, :);
        X_flat(i, :) = seq(:)';
        t = i + seq_len - 1;
        Y_traj(i, :) = ret_all(t : t+forecast_len-1)';
    end
    
    % Hyperparameters are chosen on the 30%..45% window only (same split as rebuild_ensemble.m), so the
    % walk-forward scored from 50% onward by core/validation.py never influenced the choice.
    test_start  = round(num_samples * 0.30);
    test_idx    = test_start : round(num_samples * 0.45);
    if ~isempty(ys_sel), test_idx = find(ys_sel((1:num_samples) + seq_len - 1))'; end
    
    Y_pred_traj = zeros(num_samples, forecast_len);
    
    % Precompute distance matrices for 1000x speedup
    if strcmp(dist, 'cosine')
        X_flat_norm = X_flat ./ (sqrt(sum(X_flat.^2, 2)) + 1e-8);
    elseif strcmp(dist, 'correlation')
        X_flat_zero = X_flat - mean(X_flat, 2);
        X_flat_norm = X_flat_zero ./ (sqrt(sum(X_flat_zero.^2, 2)) + 1e-8);
    elseif strcmp(dist, 'spearman')
        X_flat_rank = rank_rows(X_flat);   % = tiedrank(X_flat')', vectorised (rank_rows.m)
        X_flat_rank_zero = X_flat_rank - mean(X_flat_rank, 2);
        X_flat_norm = X_flat_rank_zero ./ (sqrt(sum(X_flat_rank_zero.^2, 2)) + 1e-8);
    end
    
    % Fast path (2026-10-13): for the dot-product distances every day's neighbours are found in blocks of days with one matrix
    % product each (knn_neighbors_block.m) instead of one matrix-vector product per day in the loop below.
    fast_tk = strcmp(dist, 'cosine') || strcmp(dist, 'correlation') || strcmp(dist, 'spearman');
    if fast_tk
        last_tk = (1:num_samples)' - forecast_len;
        ok_tk = last_tk >= K;
        bad_tk = [];
        if ~isempty(ys_ho), bad_tk = ys_ho((1:num_samples) + seq_len - 1); end
        [nn_d_tk, nn_i_tk] = knn_neighbors_block(X_flat_norm, find(ok_tk), 1, last_tk(ok_tk), K, bad_tk);
        pos_tk = zeros(num_samples, 1);
        pos_tk(ok_tk) = 1:nnz(ok_tk);
    end

    % Causal KNN loop
    for i = 1:num_samples
        valid_history_end = i - forecast_len;
        if valid_history_end < K
            continue;
        end
        
        try
            past_Y = Y_traj(1:valid_history_end, :);
            
            % Vectorized fast distance evaluation
            if fast_tk
                distances_val = nn_d_tk(pos_tk(i), :)';   % precomputed in blocks before the loop
                knn_idx = nn_i_tk(pos_tk(i), :)';
            else
                past_X = X_flat(1:valid_history_end, :);
                if ~isempty(ys_ho), past_X(ys_ho((1:valid_history_end) + seq_len - 1), :) = inf; end
                query_X = X_flat(i, :);
                [knn_idx, distances_val] = knnsearch(past_X, query_X, 'K', K, 'Distance', dist);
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
            
            % Strategy 2: Causal Output Volatility Scaling (Mean sequence volatility)
            sigma_current = mean(current_volatility(i : i + seq_len - 1));
            scaled_past_Y = zeros(K, forecast_len);
            for j = 1:K
                neigh_idx = knn_idx(j);
                sigma_neigh = mean(current_volatility(neigh_idx : neigh_idx + seq_len - 1));
                vol_scale = sigma_current / (sigma_neigh + 1e-8);
                vol_scale = min(max(vol_scale, 0.2), 5.0); % Cap ratio to restrict scaling anomalies
                scaled_past_Y(j, :) = past_Y(neigh_idx, :) * vol_scale;
            end
            
            Y_pred_traj(i, :) = sum(weights .* scaled_past_Y, 1);
        catch
            Y_pred_traj(i, :) = zeros(1, forecast_len);
        end
    end
    
    % Evaluate on test set
    actual_dir_test = sign(sum(Y_traj(test_idx, :), 2));
    pred_dir_test   = sign(sum(Y_pred_traj(test_idx, :), 2));
    valid_test      = actual_dir_test ~= 0;
    dir_acc_test    = sum(actual_dir_test(valid_test) == pred_dir_test(valid_test)) / sum(valid_test) * 100;
    
    % Evaluate on full history
    eval_all        = (forecast_len + K) : num_samples;
    if ~isempty(ys_tr), eval_all = eval_all(ys_tr(eval_all + seq_len - 1)); end
    actual_dir_all  = sign(sum(Y_traj(eval_all, :), 2));
    pred_dir_all    = sign(sum(Y_pred_traj(eval_all, :), 2));
    valid_all       = actual_dir_all ~= 0;
    dir_acc_val     = sum(actual_dir_all(valid_all) == pred_dir_all(valid_all)) / sum(valid_all) * 100;
    
    % Price MAE at Horizon End
    actual_cum_ret  = sum(Y_traj(test_idx, :), 2);
    pred_cum_ret    = sum(Y_pred_traj(test_idx, :), 2);
    price_mae_test  = mean(abs(actual_cum_ret - pred_cum_ret)) * 100;
    
    % Comprehensive Financial Trade Evaluation (Sharpe, Sortino, Win Rate, Profit Factor, Drawdown, 2x-7x Leverage)
    tm_test = simulate_model_trades(pred_dir_test, actual_cum_ret, forecast_len, [2, 3, 4, 5, 6, 7]);
    
    % Store in pre-allocated array
    results(c) = struct('forecast_len', forecast_len, 'seq_len', seq_len, 'K', K, 'distance', dist, 'weight_mode', weight_mode, ...
                        'dir_acc_test', dir_acc_test, 'dir_acc_val', dir_acc_val, 'price_mae_test', price_mae_test, ...
                        'sharpe', tm_test.sharpe, 'sortino', tm_test.sortino, 'win_rate', tm_test.win_rate, ...
                        'profit_factor', tm_test.profit_factor, 'cagr', tm_test.cagr, 'max_drawdown', tm_test.max_drawdown, ...
                        'composite_score', tm_test.composite_score);
    
    fprintf('Worker finished [%3d/%d] Forecast=%-2d | seq_len=%-3d | K=%-2d | dist=%-12s | weight=%-11s | TestAcc=%4.2f%% | Sharpe=%4.2f | Score=%4.2f | Time: %5.1f \n', ...
            c, total_combos, forecast_len, seq_len, K, dist, weight_mode, dir_acc_test, tm_test.sharpe, tm_test.composite_score, toc(tstart));
end

% =========================================================================
% Rank Results by Composite Financial Score & Directional Accuracy
% =========================================================================
N_top = 3; % How many top models to save per metric

% --- Ranking 1: Best Composite Financial Score (Sharpe, Sortino, Win Rate, Drawdown) ---
[~, rank_comp] = sort([results.composite_score], 'descend');
top_comp_idx   = rank_comp(1:min(N_top, numel(rank_comp)));

% --- Ranking 2: Best Directional Accuracy ---
[~, rank_dir]  = sort([results.dir_acc_test], 'descend');
top_dir_idx    = rank_dir(1:min(N_top, numel(rank_dir)));

% --- Ranking 3: Best Price MAE (lower is better) ---
[~, rank_mae]  = sort([results.price_mae_test], 'ascend');
top_mae_idx    = rank_mae(1:min(N_top, numel(rank_mae)));

fprintf('\n==================================================================================================\n');
fprintf('  TOP %d by Composite Financial Score (Sharpe, Sortino, WinRate, PF, Drawdown, 2x-7x Lev)\n', N_top);
fprintf('==================================================================================================\n');
fprintf('  %-3s | %-4s | %-3s | %-12s | %-11s | Score | DirAcc%% | Sharpe | Sortino | WinRate%% | ProfFact | MaxDD%%\n', ...
    'Hor', 'Seq', 'K', 'Distance', 'Weight');
fprintf('  ----|-----|-----|--------------|-------------|-------|---------|--------|---------|----------|----------|-------\n');
for r = 1:numel(top_comp_idx)
    res = results(top_comp_idx(r));
    fprintf('  %-3d | %-4d | %-3d | %-12s | %-11s | %5.2f | %7.2f%% | %6.2f | %7.2f | %7.1f%% | %8.2f | %6.1f%%\n', ...
        res.forecast_len, res.seq_len, res.K, res.distance, res.weight_mode, res.composite_score, ...
        res.dir_acc_test, res.sharpe, res.sortino, res.win_rate, res.profit_factor, res.max_drawdown*100);
end

fprintf('\n========================================================================\n');
fprintf('  TOP %d by Directional Accuracy (held-out test set)\n', N_top);
fprintf('========================================================================\n');
fprintf('  %-3s | %-4s | %-3s | %-12s | %-11s | DirAcc%%  | PriceMAE%%\n', 'Hor', 'Seq', 'K', 'Distance', 'Weight');
fprintf('  ----|-----|-----|--------------|-------------|----------|----------\n');
for r = 1:numel(top_dir_idx)
    res = results(top_dir_idx(r));
    fprintf('  %-3d | %-4d | %-3d | %-12s | %-11s | %7.2f%% | %.4f%%\n', ...
        res.forecast_len, res.seq_len, res.K, res.distance, res.weight_mode, res.dir_acc_test, res.price_mae_test);
end

fprintf('\n========================================================================\n');
fprintf('  TOP %d by Price MAE (lower = more accurate)\n', N_top);
fprintf('========================================================================\n');
fprintf('  %-3s | %-4s | %-3s | %-12s | %-11s | DirAcc%%  | PriceMAE%%\n', 'Hor', 'Seq', 'K', 'Distance', 'Weight');
fprintf('  ----|-----|-----|--------------|-------------|----------|----------\n');
for r = 1:numel(top_mae_idx)
    res = results(top_mae_idx(r));
    fprintf('  %-3d | %-4d | %-3d | %-12s | %-11s | %7.2f%% | %.4f%%\n', ...
        res.forecast_len, res.seq_len, res.K, res.distance, res.weight_mode, res.dir_acc_test, res.price_mae_test);
end

% =========================================================================
% Build Memory Banks for top models and save
% =========================================================================
top_dir_models = struct();
top_mae_models = struct();

for r = 1:numel(top_dir_idx)
    res = results(top_dir_idx(r));
    fprintf('Building memory bank for DIR top-%d: Hor=%d, seq_len=%d, K=%d, dist=%s, weight=%s\n', r, res.forecast_len, res.seq_len, res.K, res.distance, res.weight_mode);
    [hX, hY] = build_memory_bank(X_all, ret_all, res.seq_len, res.forecast_len, N);
    top_dir_models(r).forecast_len = res.forecast_len;
    top_dir_models(r).seq_len      = res.seq_len;
    top_dir_models(r).K            = res.K;
    top_dir_models(r).best_dist    = res.distance;
    top_dir_models(r).weight_mode  = res.weight_mode;
    top_dir_models(r).history_X    = hX;
    top_dir_models(r).history_Y    = hY;
    top_dir_models(r).dir_acc      = res.dir_acc_test;
    top_dir_models(r).price_mae    = res.price_mae_test;
end

for r = 1:numel(top_mae_idx)
    res = results(top_mae_idx(r));
    fprintf('Building memory bank for MAE top-%d: Hor=%d, seq_len=%d, K=%d, dist=%s, weight=%s\n', r, res.forecast_len, res.seq_len, res.K, res.distance, res.weight_mode);
    [hX, hY] = build_memory_bank(X_all, ret_all, res.seq_len, res.forecast_len, N);
    top_mae_models(r).forecast_len = res.forecast_len;
    top_mae_models(r).seq_len      = res.seq_len;
    top_mae_models(r).K            = res.K;
    top_mae_models(r).best_dist    = res.distance;
    top_mae_models(r).weight_mode  = res.weight_mode;
    top_mae_models(r).history_X    = hX;
    top_mae_models(r).history_Y    = hY;
    top_mae_models(r).dir_acc      = res.dir_acc_test;
    top_mae_models(r).price_mae    = res.price_mae_test;
end

% =========================================================================
% Save — primary model = best directional accuracy
% =========================================================================
primary         = top_dir_models(1);
forecast_len    = primary.forecast_len;
seq_len         = primary.seq_len;
K               = primary.K;
best_dist       = primary.best_dist;
weight_mode     = primary.weight_mode;
history_X       = primary.history_X;
history_Y       = primary.history_Y;

% =========================================================================
% Rebuild and Save Ensemble Models for Live Forecasting
% =========================================================================
ensemble_models = struct();
has_ensemble = false;

% Check if heterogeneous ensemble results exist
asset_res_file = fullfile('data', [asset_name '_heterogeneous_search_results.mat']);
if ~exist(asset_res_file, 'file')
    asset_res_file = 'heterogeneous_search_results.mat';
end

if ~exist(asset_res_file, 'file')
    fprintf('\n%s not found. Attempting to restore verified config...\n', asset_res_file);
    try
        rebuild_ensemble([], [], [], asset_name);
    catch ME
        fprintf('Failed to run rebuild_ensemble.m: %s\n', ME.message);
    end
end

if exist(asset_res_file, 'file')
    try
        loaded_res = load(asset_res_file);
        final_ensemble = loaded_res.final_ensemble;
        regime_ensemble_results = [];
        if isfield(loaded_res, 'regime_ensemble_results')
            regime_ensemble_results = loaded_res.regime_ensemble_results;
        end
        num_models = length(final_ensemble);
        N_raw = size(X_raw, 1);
        
        big_bank = size(X_raw, 1) * sum(cellfun(@(m) numel(m.opt_feat_indices) * m.seq_len, final_ensemble)) * 8 > 1.2e9;
        for mi = 1:num_models
            m_info = final_ensemble{mi};
            feats = m_info.opt_feat_indices;
            seq_len_m = m_info.seq_len;
            K_m = m_info.K;
            w_m = m_info.feature_weights;
            nf = numel(feats);
            
            % Memory Bank Sizes
            num_samples_m = N_raw - seq_len_m - forecast_len + 1;
            seq_indices_m = (1:num_samples_m)' + (0:seq_len_m-1);
            
            % Build flat features memory bank
            X_flat_m = zeros(num_samples_m, nf * seq_len_m);
            for f_idx = 1:nf
                f = feats(f_idx);
                col_idx = (f_idx-1)*seq_len_m + (1:seq_len_m);
                col_vec = X_raw(:, f);
                X_flat_m(:, col_idx) = col_vec(seq_indices_m) * w_m(f_idx);
            end
            
            % Build outcomes memory bank
            hist_Y_m = zeros(num_samples_m, forecast_len);
            for i = 1:num_samples_m
                t = i + seq_len_m - 1;
                hist_Y_m(i, :) = ret_all(t : t+forecast_len-1)';
            end
            
            ensemble_models(mi).opt_feat_indices = feats;
            if big_bank   % whole-history SP500: the per-model memory bank is rebuilt by every reader, so it is not stored (file size, RAM)
                ensemble_models(mi).history_X = [];
                ensemble_models(mi).history_Y = [];
            else
                ensemble_models(mi).history_X = X_flat_m;
                ensemble_models(mi).history_Y = hist_Y_m;
            end
            acc_val = 0;
            if isfield(m_info, 'base_acc')
                acc_val = m_info.base_acc;
            end
            % No fabricated fallback: an unmeasured model accuracy stays 0 (unknown).
            ensemble_models(mi).dir_acc = acc_val;
            ensemble_models(mi).seq_len = seq_len_m;
            ensemble_models(mi).forecast_len = forecast_len;
            ensemble_models(mi).K = K_m;
            ensemble_models(mi).best_dist = 'spearman';
            ensemble_models(mi).weight_mode = 'inverse';
            ensemble_models(mi).feature_weights = w_m;
            ensemble_models(mi).vote_weight = m_info.vote_weight;
            
            % Save regime metadata if present
            if isfield(m_info, 'regime')
                ensemble_models(mi).regime = m_info.regime;
            else
                ensemble_models(mi).regime = 0;  % universal/no regime
            end
            
            % Save abstention threshold if present
            if isfield(m_info, 'abstention_threshold')
                ensemble_models(mi).abstention_threshold = m_info.abstention_threshold;
            else
                ensemble_models(mi).abstention_threshold = 0.0;
            end
            
            % Save Phase 9 temporal decay lambda
            if isfield(m_info, 'temporal_lambda')
                ensemble_models(mi).temporal_lambda = m_info.temporal_lambda;
            else
                ensemble_models(mi).temporal_lambda = 0.0;  % no decay (backward compatible)
            end
            
            % Save Phase 9 adaptive K flag
            if isfield(m_info, 'use_adaptive_k')
                ensemble_models(mi).use_adaptive_k = m_info.use_adaptive_k;
            else
                ensemble_models(mi).use_adaptive_k = false;
            end
            
            % Save Phase 9b confidence type
            if isfield(m_info, 'conf_type')
                ensemble_models(mi).conf_type = m_info.conf_type;
            else
                ensemble_models(mi).conf_type = 1;  % default to VoteMagnitude
            end
        end
        has_ensemble = true;
        fprintf('Successfully built and updated %d ensemble models with the latest data.\n', num_models);
    catch ME
        fprintf('Failed to compile ensemble: %s\n', ME.message);
    end
end

if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    target_mat = 'knn_model.mat';
    target_mat_backup = fullfile('data', 'BTC_knn_model.mat');
else
    target_mat = fullfile('data', [asset_name '_knn_model.mat']);
    target_mat_backup = '';
end

if has_ensemble
    save(target_mat, ...
        'history_X', 'history_Y', 'current_volatility', ...
        'seq_len', 'forecast_len', 'K', 'best_dist', 'weight_mode', ...
        'real_btc_prices', 'opentimes', 'results', ...
        'top_dir_models', 'top_mae_models', 'opt_feat_indices', ...
        'ensemble_models', 'regime_ensemble_results', '-v7');
    if ~isempty(target_mat_backup)
        save(target_mat_backup, ...
            'history_X', 'history_Y', 'current_volatility', ...
            'seq_len', 'forecast_len', 'K', 'best_dist', 'weight_mode', ...
            'real_btc_prices', 'opentimes', 'results', ...
            'top_dir_models', 'top_mae_models', 'opt_feat_indices', ...
            'ensemble_models', 'regime_ensemble_results', '-v7');
    end
else
    save(target_mat, ...
        'history_X', 'history_Y', 'current_volatility', ...
        'seq_len', 'forecast_len', 'K', 'best_dist', 'weight_mode', ...
        'real_btc_prices', 'opentimes', 'results', ...
        'top_dir_models', 'top_mae_models', 'opt_feat_indices', '-v7');
    if ~isempty(target_mat_backup)
        save(target_mat_backup, ...
            'history_X', 'history_Y', 'current_volatility', ...
            'seq_len', 'forecast_len', 'K', 'best_dist', 'weight_mode', ...
            'real_btc_prices', 'opentimes', 'results', ...
            'top_dir_models', 'top_mae_models', 'opt_feat_indices', '-v7');
    end
end

fprintf('\nSaved all models to %s\n', target_mat);
if has_ensemble
    fprintf('  Ensemble Mode: %d models saved into ensemble_models.\n', num_models);
    if ~isempty(regime_ensemble_results)
        fprintf('  Regime-Conditional Metadata loaded and saved successfully.\n');
    end
else
    fprintf('  Single Model Mode: no ensemble saved.\n');
end
fprintf('Primary (best DirAcc): Hor=%d | seq_len=%d | K=%d | dist=%s | weight=%s | DirAcc=%.2f%% | PriceMAE=%.4f%%\n', ...
    forecast_len, seq_len, K, best_dist, weight_mode, primary.dir_acc, primary.price_mae);

% =========================================================================
% Helper: Build Memory Bank
% =========================================================================
function [history_X, history_Y] = build_memory_bank(X_all, ret_all, seq_len, forecast_len, N)
    num_samples  = N - seq_len - forecast_len + 1;
    num_features = size(X_all, 2);
    history_X = zeros(num_samples, num_features * seq_len);
    history_Y = zeros(num_samples, forecast_len);
    for i = 1:num_samples
        seq = X_all(i : i+seq_len-1, :);
        history_X(i, :) = seq(:)';
        t = i + seq_len - 1;
        history_Y(i, :) = ret_all(t : t+forecast_len-1)';
    end
end
