function [final_ensemble, regime_ensemble_results] = rebuild_ensemble(X_raw, ret_all, feature_names_all, asset_name)
% =========================================================================
% rebuild_ensemble.m
% Complete Hyperparameter & Feature Re-Optimization from Scratch
%
% Tasks:
% 1. Screens all available features by Information Coefficient (IC) strictly on train partition.
% 2. Automatically filters collinear/redundant features to construct diverse, high-IC feature pools.
% 3. Safely bypasses volume features for assets without genuine volume action (e.g. Forex/Index).
% 4. Dynamically partitions data into 3 Volatility Regimes (Low, Medium, High) based on asset EWMA vol.
% 5. Evaluates diverse architectures (seq_len in [14, 21, 28, 32, 35], K in [4, 6, 8, 10, 12])
%    using vectorized causal BLAS evaluation.
% 6. Assembles 63 optimal champion models (21 Low Vol, 21 Med Vol, 21 High Vol)
%    with top-performing feature subsets tailored uniquely to this asset.
% 7. Optimizes voting weights and saves to data/{asset}_heterogeneous_search_results.mat.
% =========================================================================

if ~exist('asset_name', 'var') || isempty(asset_name)
    try
        asset_name = evalin('base', 'asset_name');
    catch
        asset_name = 'BTC';
    end
end
if isempty(asset_name), asset_name = 'BTC'; end
asset_name = upper(char(asset_name));
set(0, 'DefaultFigureVisible', 'off');

if nargin < 1 || isempty(X_raw)
    if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
        data_file = fullfile('data', 'BTCUSDT_1d.csv');
        if ~isfile(data_file)
            data_file = fullfile('data', 'BTC_1d.csv');
        end
        if ~isfile(data_file)
            run('get_historical_data.m');
        end
    else
        data_file = fullfile('data', [asset_name '_1d.csv']);
    end
    data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    [X_raw, ~, current_volatility, ~, ~, ret_all, feature_names_all] = make_inputs(data);
else
    if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
        data_file = fullfile('data', 'BTC_1d.csv');
    else
        data_file = fullfile('data', [asset_name '_1d.csv']);
    end
    if isfile(data_file)
        data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    else
        data = table();
    end
end

fprintf('\n========================================================================\n');
fprintf('  REBUILDING KNN REGIME ENSEMBLE FOR %s (21-DAY FORECAST)\n', asset_name);
fprintf('========================================================================\n');

N = size(X_raw, 1);
num_features = size(X_raw, 2);
forecast_len = 21;

% Step 1: Precompute Forward 21-Day Returns
Y_21 = zeros(N - forecast_len + 1, 1);
for t = 1 : N - forecast_len + 1
    Y_21(t) = sum(ret_all(t : t+forecast_len-1));
end

% Feature selection may only look at the first 45% of history. core/validation.py scores the walk-forward
% from the 50% mark onward, so anything chosen here using later data would leak into that "honest"
% number (previously IC screening used the first 80% and greedy selection scored on the final 20%).
%   IC screening   : first 30%
%   embargo        : forecast_len bars (labels look 21 bars ahead)
%   greedy select  : 30% .. 45%
select_end_frac = 0.45;
screen_end_frac = 0.30;
num_samples_max = N - 35 - forecast_len + 1;
train_end = round(num_samples_max * screen_end_frac);
train_idx = 1 : train_end;
val_idx   = (train_end + forecast_len + 1) : round(num_samples_max * select_end_frac);
ys_sel = []; ys_ho = [];
if yearsplit_active()
    yearsplit_check(asset_name);
    [~, ys_ho, ys_sc, ys_sel] = yearsplit_masks(data, N, forecast_len);
    train_idx = find(ys_sc(1:num_samples_max))';
    val_idx = 1:num_samples_max;
    fprintf('[yearsplit] IC screening on %d TRAIN rows, selection on %d TRAIN rows, %d held-out rows never used\n', numel(train_idx), sum(ys_sel), sum(ys_ho));
end

% Check for Genuine Volume Action (Forex pairs do not possess real orderbook exchange volume)
has_real_volume = false;
is_forex = contains(asset_name, '_USD') || contains(asset_name, 'JPY') || contains(asset_name, 'EUR') || contains(asset_name, 'GBP');
if ~is_forex && istable(data) && ismember('Volume', data.Properties.VariableNames)
    v_col = double(data.Volume);
    if sum(v_col > 1e4) > 100 && std(v_col) > 1e-4
        has_real_volume = true;
    end
end

% Step 2: Directional Information Coefficient (IC) Screening on Training Set
fprintf('Step 1/4: Screening %d features by Directional IC on %s training set (%d bars, HasRealVolume=%d)...\n', ...
    num_features, asset_name, length(train_idx), has_real_volume);

non_dir_keywords = {'NATR', 'Vol_Compression', 'ulcer', 'Ulcer', 'IQR_Vol', 'Choppiness', 'Entropy', ...
    'Realized_Vol', 'Vol_EMA_Ratio', 'GARCH_Proxy', 'SampEn', 'Hurst', 'Kurtosis', 'T2Min', 'T2Max', ...
    'Autocorr', 'FFT_Ratio', 'Drawdown', 'Vol_Surprise', 'Vol_Ratio', 'ATR_Ratio', 'VWMA_Vol', ...
    'Vol_Asymmetry', 'Skewness', 'DFA_Alpha', 'Regime_Persistence'};

volume_keywords = {'Volume', 'Vol_', 'CMF', 'OBV', 'PVT', 'MFI', 'VWMA', 'Force_Index', 'True_VWMA', ...
    'Chaikin', 'Price_Vol', 'ER_Flow', 'Vol_Flow'};

sign_Y_tr = sign(Y_21(train_idx));
valid_y = ~isnan(sign_Y_tr) & sign_Y_tr ~= 0;

ic_scores = zeros(num_features, 1);
for f = 1:num_features
    fn = feature_names_all{f};
    is_non_dir = false;
    for kw = non_dir_keywords
        if contains(fn, kw{1}, 'IgnoreCase', true)
            is_non_dir = true;
            break;
        end
    end
    if is_non_dir, continue; end
    
    if ~has_real_volume
        is_vol = false;
        for kw = volume_keywords
            if contains(fn, kw{1}, 'IgnoreCase', true)
                is_vol = true;
                break;
            end
        end
        if is_vol, continue; end
    end
    
    % Asset-Selective Feature Gatekeepers
    % On BTC, ETH, GOLD, and SP500, pure price action and internal liquidity are empirically superior
    if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT') || ...
       strcmp(asset_name, 'ETH') || strcmp(asset_name, 'ETHUSDT') || ...
       strcmp(asset_name, 'GOLD') || strcmp(asset_name, 'SP500') || strcmp(asset_name, '^GSPC')
        if startsWith(fn, 'Macro_')
            continue;
        end
    end
    
    col = real(X_raw(train_idx, f));
    valid = valid_y & ~isnan(col) & ~isinf(col);
    if sum(valid) > 100 && std(col(valid)) > 1e-6
        % Screen for Directional Predictive Power: correlation with sign(Y_21)
        ic_scores(f) = abs(corr(col(valid), sign_Y_tr(valid), 'type', 'Spearman'));
    else
        ic_scores(f) = 0;
    end
end
[~, ic_rank] = sort(ic_scores, 'descend');

% Step 3: Collinearity Filtering (Enforce Feature Diversity)
cand_pool = [];
for i = 1:num_features
    cand = ic_rank(i);
    if ic_scores(cand) < 1e-4, continue; end
    
    if isempty(cand_pool)
        cand_pool = [cand];
    else
        max_c = 0;
        for s = cand_pool
            c = abs(corr(real(X_raw(train_idx, cand)), real(X_raw(train_idx, s)), 'rows', 'complete'));
            if c > max_c, max_c = c; end
        end
        if max_c < 0.80 % Enforce orthogonal signals
            cand_pool = [cand_pool, cand];
        end
    end
    if length(cand_pool) >= 18, break; end
end

fprintf('  Selected Top Diverse Directional Candidates for %s:\n', asset_name);
for k = 1:min(10, numel(cand_pool))
    fprintf('    - #%3d: %-25s (Dir-IC: %.4f)\n', cand_pool(k), feature_names_all{cand_pool(k)}, ic_scores(cand_pool(k)));
end

% Step 4: Classify Volatility Regimes (33.3% / 66.7% percentiles on training history)
vol_21 = causal_regime_vol(ret_all);  % causal: no return after the signal bar (see causal_regime_vol.m)
valid_vol = vol_21(train_idx);
vol_percentiles = prctile(valid_vol, [33.33, 66.67]);
fprintf('\nStep 2/4: Volatility regimes = rolling causal terciles of the 21-bar volatility (causal_regime_labels.m).\n');
fprintf('  Reference cut-offs on the training slice (information only):\n');
fprintf('  Regime 1 (Low Vol):    vol < %.5f\n', vol_percentiles(1));
fprintf('  Regime 2 (Medium Vol): %.5f <= vol < %.5f\n', vol_percentiles(1), vol_percentiles(2));
fprintf('  Regime 3 (High Vol):   vol >= %.5f\n', vol_percentiles(2));

% Build Diverse Regime Seeds
% Every asset, BTC included, seeds each regime from its own top screened orthogonal directional candidates (screened on the
% training years only). BTC's former fixed 10-feature foundation was removed on 2026-10-13 (user decision): it had been chosen
% on BTC's whole history, i.e. also on what are now validation / test years, and it made BTC's models ~3x wider (RAM).
n_cand = numel(cand_pool);
base_seed_R1 = cand_pool(1 : min(4, n_cand));
base_seed_R2 = cand_pool(min(2, n_cand) : min(5, n_cand));
base_seed_R3 = cand_pool(min(3, n_cand) : min(6, n_cand));

% Step 5: Search Architectural Combinations across Regimes
fprintf('\nStep 3/4: Searching optimal models and feature subsets across 3 regimes...\n');
t_search = tic;

% Regime 1 (Low Vol): 21 Models
seq_grid_R1 = [14, 14, 14, 21, 21, 21, 28, 28, 28, 28, 32, 32, 32, 35, 35, 35, 14, 21, 28, 32, 35];
k_grid_R1   = [ 4,  6,  8,  4,  6,  8,  4,  6,  8, 10,  4,  6,  8,  4,  6,  8, 10, 10, 12, 10, 12];

% Regime 2 (Medium Vol): 21 Models
seq_grid_R2 = [14, 14, 14, 21, 21, 21, 28, 28, 28, 28, 32, 32, 32, 35, 35, 35, 14, 21, 28, 32, 35];
k_grid_R2   = [ 4,  6,  8,  4,  6,  8,  4,  6,  8, 10,  6,  8, 10,  6,  8, 10, 10, 12, 12, 12, 12];

% Regime 3 (High Vol): 21 Models
seq_grid_R3 = [14, 14, 14, 21, 21, 21, 28, 28, 28, 28, 32, 32, 32, 35, 35, 35, 14, 21, 28, 32, 35];
k_grid_R3   = [ 4,  6,  8,  4,  6,  8,  4,  6,  8, 10,  6,  8, 10,  6,  8, 10,  8, 10, 12, 12, 12];

total_models = length(seq_grid_R1) + length(seq_grid_R2) + length(seq_grid_R3); % 63
final_ensemble = cell(1, total_models);

% Fast path (2026-10-14): a model's score depends only on its feature set, seq_len and K, and every model tests its regime seed plus
% one candidate at a time (curr_f never changes). So each (feature set, seq_len) is searched ONCE with the largest K of the grids and
% every K reads the first K of those neighbours (the K nearest are the first K of the 12 nearest, ties in row order); a set already
% scored in another regime is reused. The same scores as evaluating every model separately, ~4x fewer neighbour searches.
k_all = unique([k_grid_R1, k_grid_R2, k_grid_R3]);
score_cache = containers.Map('KeyType', 'char', 'ValueType', 'any');

model_idx = 0;
for reg = 1:3
    switch reg
        case 1
            seq_list = seq_grid_R1;
            k_list   = k_grid_R1;
            base_seed = base_seed_R1;
        case 2
            seq_list = seq_grid_R2;
            k_list   = k_grid_R2;
            base_seed = base_seed_R2;
        case 3
            seq_list = seq_grid_R3;
            k_list   = k_grid_R3;
            base_seed = base_seed_R3;
    end
    
    fprintf('  Optimizing Regime %d (%d models)...\n', reg, length(seq_list));
    
    for m = 1:length(seq_list)
        model_idx = model_idx + 1;
        s_len = seq_list(m);
        k_val = k_list(m);
        
        curr_f = base_seed;
        [base_acc, base_mae] = cached_score(score_cache, X_raw, Y_21, curr_f, s_len, k_val, k_all, forecast_len, val_idx, ys_sel, ys_ho);
        best_acc = base_acc;
        best_mae = base_mae;
        best_f = curr_f;
        
        % Greedily test candidate pool additions
        for ci = 1:numel(cand_pool)
            cand_f = cand_pool(ci);
            if ismember(cand_f, curr_f), continue; end
            
            test_f = [curr_f, cand_f];
            [test_acc, test_mae] = cached_score(score_cache, X_raw, Y_21, test_f, s_len, k_val, k_all, forecast_len, val_idx, ys_sel, ys_ho);
            
            % Strict hurdle: improve DirAcc or decrease MAE without degrading DirAcc
            if (test_acc > best_acc && test_mae <= best_mae * 1.01) || (test_acc == best_acc && test_mae < best_mae * 0.99)
                best_acc = test_acc;
                best_mae = test_mae;
                best_f = test_f;
            end
        end
        
        model_struct = struct();
        model_struct.opt_feat_indices = best_f;
        model_struct.seq_len = s_len;
        model_struct.K = k_val;
        model_struct.feature_weights = ones(numel(best_f), 1);
        model_struct.vote_weight = 1.0 / length(seq_list);
        model_struct.base_acc = best_acc;
        model_struct.regime = reg;
        model_struct.abstention_threshold = 0.00;
        model_struct.temporal_lambda = 0;
        model_struct.use_adaptive_k = 0;
        model_struct.conf_type = 1; % VoteMagnitude
        
        final_ensemble{model_idx} = model_struct;
    end
end

fprintf('  Model parameter search completed in %.2f seconds!\n', toc(t_search));

% Step 6: Normalize Voting Weights per Regime
regime_ensemble_results = struct();
regime_ensemble_results.vol_percentiles = vol_percentiles;      % information only: the regime is a rolling causal rank
regime_ensemble_results.regime_method = 'rolling_rank_756';     % causal_regime_labels.m (win 756, min_hist 63)
regime_ensemble_results.abstention_thresholds = [0.65; 0.65; 0.65];
regime_ensemble_results.regime_best_weights = cell(3, 1);
regime_ensemble_results.regime_selected_models = cell(3, 1);
regime_ensemble_results.regime_best_lambdas = zeros(3, 1);
regime_ensemble_results.regime_best_use_adaptive = false(3, 1);
regime_ensemble_results.regime_best_conf_types = ones(3, 1);

for r = 1:3
    r_idx = find(cellfun(@(m) m.regime == r, final_ensemble));
    accs = cellfun(@(m) m.base_acc, final_ensemble(r_idx));
    w = (accs - min(accs) + 1e-4) .^ 2;
    w = w / sum(w);
    for wi = 1:length(r_idx)
        final_ensemble{r_idx(wi)}.vote_weight = w(wi);
    end
    regime_ensemble_results.regime_best_weights{r} = w(:);
    regime_ensemble_results.regime_selected_models{r} = r_idx(:);
    regime_ensemble_results.regime_best_accs(r, 1) = mean(accs);
end

% Step 7: Save Isolated Asset Configuration
if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    save('heterogeneous_search_results.mat', 'final_ensemble', 'regime_ensemble_results');
    save_file = fullfile('data', 'BTC_heterogeneous_search_results.mat');
else
    save_file = fullfile('data', [asset_name '_heterogeneous_search_results.mat']);
end
save(save_file, 'final_ensemble', 'regime_ensemble_results');

fprintf('\nStep 4/4: Successfully saved %d optimized champion models (21 per regime) to %s!\n', total_models, save_file);
fprintf('========================================================================\n\n');

end

% =========================================================================
% Score of one (feature set, seq_len, K): from the cache, else one evaluation that scores every K of the grids
% =========================================================================
function [acc, mae] = cached_score(cache, X_raw, Y_21, f_set, seq_len, K, k_all, forecast_len, val_idx, sel_row, ho_row)
    key = sprintf('%d|%s', seq_len, sprintf('%d,', sort(f_set)));   % the order of the features does not change a score
    if ~isKey(cache, key)
        [acc_k, mae_k] = eval_model_vectorized(X_raw, Y_21, f_set, seq_len, k_all, forecast_len, val_idx, sel_row, ho_row);
        cache(key) = [acc_k(:), mae_k(:)];
    end
    am = cache(key);
    acc = am(k_all == K, 1);
    mae = am(k_all == K, 2);
end

% =========================================================================
% Local Vectorized BLAS Model Evaluator (Fast Causal Evaluation)
% =========================================================================
function [acc_k, mae_k] = eval_model_vectorized(X_raw, Y_21, f_set, seq_len, Ks, forecast_len, val_idx, sel_row, ho_row)
    % Scores for every K in Ks from ONE neighbour search with the largest K (fast path, 2026-10-14; see cached_score above).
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
    X_rank = rank_rows(X_flat);   % = tiedrank(X_flat')', vectorised (rank_rows.m)
    X_zero = X_rank - mean(X_rank, 2);
    X_norm = X_zero ./ (sqrt(sum(X_zero.^2, 2)) + 1e-8);

    valid_test = val_idx(val_idx <= num_samples);
    if nargin >= 9 && ~isempty(sel_row)
        valid_test = valid_test(sel_row(valid_test + seq_len - 1));
    end
    % K nearest past samples of every validation query, in blocks of 500 queries (knn_neighbors_block.m): the library of query ti
    % is samples seq_len .. ti - forecast_len (causal), held-out-year samples are never neighbours. Same neighbours as the former
    % code, which sorted every query's whole distance row; picking only the K smallest is ~3x faster on SP500's whole history.
    lib_bad = [];
    if nargin >= 9 && ~isempty(ho_row)
        lib_bad = ho_row((1:num_samples) + seq_len - 1);   % held-out years are never neighbours
    end
    [D_all, Idx_all] = knn_neighbors_block(X_norm, valid_test(:), seq_len, valid_test(:) - forecast_len, min(max(Ks), num_samples), lib_bad);
    Actual_Y = Y_21(valid_test + seq_len - 1);

    acc_k = zeros(numel(Ks), 1);
    mae_k = zeros(numel(Ks), 1);
    for ki = 1:numel(Ks)
        K_eff = min(Ks(ki), num_samples);
        D_topK = D_all(:, 1:K_eff);       % the K_eff nearest = the first K_eff of the nearest max(Ks)
        Idx_topK = Idx_all(:, 1:K_eff);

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
        valid_signs = Pred_Y ~= 0 & Actual_Y ~= 0;
        if sum(valid_signs) > 0
            acc_k(ki) = sum(sign(Pred_Y(valid_signs)) == sign(Actual_Y(valid_signs))) / sum(valid_signs) * 100;
        else
            acc_k(ki) = 50.0;
        end
        mae_k(ki) = mean(abs(Pred_Y - Actual_Y)) * 100;
    end
end
