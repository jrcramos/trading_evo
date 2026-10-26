function signal = future_forecast_knn(asset_name)
% FUTURE_FORECAST_KNN  Today's 21-bar forecast for one asset: the daily KNN vote, the timescale KNNs, the fan, the chart, the signal file.
%
%   signal = future_forecast_knn(asset_name)
%
% Causal recursive out-of-sample forecasting with dynamic volatility scaling. Writes data/<ASSET>_last_signal.mat / .json and
% data/<ASSET>_forecast.png and returns the signal. A function since 2026-10-23 (it was a script that cleared and shared the caller's
% workspace); called with no argument it still reads asset_name from the base workspace, as the MATLAB batch command did.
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
if isempty(asset_name), asset_name = 'BTC'; end
asset_name = upper(char(asset_name));

warning('off', 'MATLAB:table:ModifiedAndSavedVarnames')

% Load pre-trained parameters and data
model_file = fullfile('data', [asset_name '_knn_model.mat']);
if ~exist(model_file, 'file')
    model_file = 'knn_model.mat';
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
        opentimes = datetime(extractBefore(string(col1), 11), 'InputFormat', 'yyyy-MM-dd');
    elseif isa(col1, 'datetime')
        opentimes = col1;
    else
        opentimes = datetime(col1, 'ConvertFrom', 'posixtime');
    end
end

% The weekly KNN (multiscale_knn.m) and the 2- to 6-bar stride KNNs (stride_knn.m) search the full history (so does the daily KNN now).
ms_dn_full = floor(datenum(opentimes));
ms_close_full = double(real_btc_prices);

% The whole price history is used (user rule since 2026-10-13: always train and search analogs on all data available).

% ---- Which bar do the live features describe? --------------------------------------------------------------------
% Only a CLOSED bar may feed the features. The data engine writes today's live price into a bar dated today (UTC); that
% bar is still moving, so it is left out and the features end at the previous bar. When the newest bar is dated before
% today it is a finished close (weekend, holiday, pre-market) and is used. make_inputs never emits a row for the last
% bar, so in that case one flat placeholder bar is appended purely to obtain the row for the newest closed bar; every
% feature is causal (verified: rows do not change when later bars are added), so the placeholder cannot alter any row
% that is used.
today_day = dateshift(datetime('now', 'TimeZone', 'UTC'), 'start', 'day');
today_day.TimeZone = '';
newest_day = opentimes(end);
newest_day.TimeZone = '';
last_bar_partial = dateshift(newest_day, 'start', 'day') >= today_day;
n_bars = height(data);
% A cached intraday snapshot of a past day (written while the day was still forming) must not pass as a finished close:
% a bar with far less volume than its recent neighbours is treated as unfinished.
if ~last_bar_partial && ismember('Volume', data.Properties.VariableNames) && n_bars > 25
    v_recent = double(data.Volume(end-20:end-1));
    if median(v_recent) > 0 && double(data.Volume(end)) < 0.35 * median(v_recent)
        last_bar_partial = true;
        fprintf('Newest bar %s has only %.0f%% of the recent median volume: treated as unfinished.\n', ...
            datestr(newest_day, 'yyyy-mm-dd'), 100 * double(data.Volume(end)) / median(v_recent));
    end
end
data_feat = data;
if last_bar_partial
    feat_bar = n_bars - 1;      % features end at the last CLOSED bar
    fprintf('Newest bar %s is still forming: features end at the previous closed bar.\n', datestr(newest_day, 'yyyy-mm-dd'));
else
    feat_bar = n_bars;          % newest bar is a finished close: use it
    pad = data(end, :);
    for cn = {'Open', 'High', 'Low'}
        if ismember(cn{1}, pad.Properties.VariableNames), pad.(cn{1}) = pad.Close; end
    end
    data_feat = [data_feat; pad];
    fprintf('Newest bar %s is a finished close: features include it.\n', datestr(newest_day, 'yyyy-mm-dd'));
end
anchor_date = opentimes(feat_bar);

% Regenerate history_X, history_Y, and current_volatility with the latest data
fprintf('Regenerating memory bank with the latest %s data...\n', asset_name);
[X_raw, ~, current_volatility, ~, ~, ret_all, ~] = make_inputs(data_feat);
if ~last_bar_partial
    ret_all(end) = NaN;         % the placeholder bar's return is not a real return and must never be used as a label
end

N = size(X_raw, 1);
num_samples  = N - seq_len - forecast_len + 1;
seq_indices = (1:num_samples)' + (0:seq_len-1);

history_Y = zeros(num_samples, forecast_len);
for i = 1:num_samples
    t = i + seq_len - 1;
    history_Y(i, :) = ret_all(t : t+forecast_len-1)';
end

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
    feat_weights_ens = cell(num_models, 1);
    
    open_pool6();

    parfor mi = 1:num_models
        feats = ensemble_models(mi).opt_feat_indices;
        seq_len_m = ensemble_models(mi).seq_len;
        K_m = ensemble_models(mi).K;
        w = ones(numel(feats), 1);
        if isfield(ensemble_models(mi), 'feature_weights') && ~isempty(ensemble_models(mi).feature_weights)
            w = ensemble_models(mi).feature_weights;
        end
        feat_weights_ens{mi} = w;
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
        
        % Phase 9: temporal decay and adaptive K parameters
        if isfield(ensemble_models(mi), 'temporal_lambda')
            temporal_lambdas_ens(mi) = ensemble_models(mi).temporal_lambda;
        else
            temporal_lambdas_ens(mi) = 0.0;
        end
        if isfield(ensemble_models(mi), 'use_adaptive_k')
            use_adaptive_k_ens(mi) = ensemble_models(mi).use_adaptive_k;
        else
            use_adaptive_k_ens(mi) = false;
        end
    end
    % Normalize voting weights globally if not using regime-specific ensembles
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

num_forecasts = 1;  % E.g., 2 blocks of forecast_len days deep into the future

% =========================================================================
% Step 2: Recursive Future Forecasting Loop
% =========================================================================
current_prices = real_btc_prices(1:feat_bar);   % the forecast fan starts from the last CLOSED bar that the features describe
predicted_prices_all = [];

% Proper Quantiles & Confidence Bands
predicted_p5_all = [];
predicted_p25_all = [];
predicted_p50_all = [];
predicted_p75_all = [];
predicted_p95_all = [];

% To store individual analog paths and weights for plotting
all_price_paths_by_block = cell(num_forecasts, 1);
all_price_paths_weights = cell(num_forecasts, 1);
first_block_consensus = 'NEUTRAL';

fprintf('Starting recursive %d-day forecasting for %d iterations...\n', forecast_len, num_forecasts);

for f = 1:num_forecasts
    % Rebuild features with current expanding prices (including appended forecasts)
    if f == 1 && exist('data_feat', 'var') && istable(data_feat)
        [X_current_raw, ~, current_vol_live, ~, ~, ~, ~] = make_inputs(data_feat);
    else
        [X_current_raw, ~, current_vol_live, ~, ~, ~, ~] = make_inputs(current_prices);
    end
    
    % Dynamically classify current volatility regime for the forecast step
    current_regime = 0;
    if has_regime_info
        ret_temp = [0; diff(log(current_prices))];
        vol_21_temp = movstd(ret_temp, [20 0]);
        vol_current = vol_21_temp(end);
        
        % Same rule as the backtest: where this bar's volatility ranks within its own trailing history
        regime_series = causal_regime_labels(vol_21_temp);
        current_regime = regime_series(end);
        regime_names = {'LOW VOLATILITY', 'MEDIUM VOLATILITY', 'HIGH VOLATILITY'};
        fprintf('Forecast Iteration %d: Current Volatility = %.6f (Classified as %s Regime %d)\n', ...
            f, vol_current, regime_names{current_regime}, current_regime);
    end
    
    try
        if has_ensemble
            Y_pred_models = zeros(num_models, forecast_len);
            all_paths_returns_pooled = [];
            all_idx_pooled = [];                 % feature row of every pooled analog (to count the distinct days they come from)
            all_paths_weights_pooled = [];
            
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
            
            for mi = 1:num_models
                if ~active_models_mask(mi), continue; end
                
                feats = ensemble_models(mi).opt_feat_indices;
                seq_len_m = seq_lens_ens(mi);
                K_m = Ks_ens(mi);
                w = feat_weights_ens{mi};
                X_rank_norm_m = history_X_rank_norm_ens{mi};
                mean_vol_m = mean_vol_ens{mi};
                
                % Extract live query sequence from X_current_raw
                query_seq = zeros(1, numel(feats) * seq_len_m);
                for f_idx = 1:numel(feats)
                    feat_col = feats(f_idx);
                    col_idx = (f_idx-1)*seq_len_m + (1:seq_len_m);
                    col_vec = X_current_raw(:, feat_col);
                    query_seq(col_idx) = col_vec(end-seq_len_m+1 : end)' * w(f_idx);
                end
                
                % Causal Rank normalization of query sequence
                query_rank = tiedrank(query_seq);
                query_rank_zero = query_rank - mean(query_rank);
                query_norm = query_rank_zero ./ (sqrt(sum(query_rank_zero.^2)) + 1e-8);
                
                % History rank norms up to the end of the history bank (before live predictions)
                past_norm = X_rank_norm_m(seq_len_m : end - forecast_len, :);
                
                % Compute Spearman distance
                dists = 1 - (past_norm * query_norm');
                
                % Phase 9: Adaptive K
                K_effective = K_m;
                if use_adaptive_k_ens(mi)
                    K_max_adapt = min(K_m + 8, 20);
                    K_min_adapt = max(3, K_m - 4);
                    [dv_all, idx_all_rel] = mink(dists, K_max_adapt);
                    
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
                    [distances, idx_rel] = mink(dists, K_m);
                end
                
                distances = distances(:);
                idx_rel = idx_rel(:);
                
                % Absolute indices
                idx = idx_rel + seq_len_m - 1;
                
                % Phase 9: Temporal decay weighting
                lam = temporal_lambdas_ens(mi);
                if lam > 0
                    n_past = size(past_norm, 1);
                    ages = (n_past - idx_rel) / n_past;  % 0=newest, 1=oldest
                    weights = (1 ./ (distances + 1e-8)) .* exp(-lam * ages);
                else
                    weights = 1 ./ (distances + 1e-8);
                end
                weights = weights / sum(weights);
                
                % Vol scaling
                sigma_current = mean(current_vol_live(end-seq_len_m+1 : end));
                all_paths_returns = zeros(K_effective, forecast_len);
                for j = 1:K_effective
                    neigh_idx = idx(j);
                    sigma_neigh = mean_vol_m(neigh_idx);
                    vol_scale = sigma_current / (sigma_neigh + 1e-8);
                    vol_scale = min(max(vol_scale, 0.2), 5.0);
                    all_paths_returns(j, :) = Y_traj(neigh_idx, :) * vol_scale;
                end
                
                % Pool analog paths for error/forecast spread calculation
                all_paths_returns_pooled = [all_paths_returns_pooled; all_paths_returns];
                all_idx_pooled = [all_idx_pooled; idx];
                all_paths_weights_pooled = [all_paths_weights_pooled; active_weights(mi) * weights];
                
                Y_pred_models(mi, :) = sum(weights .* all_paths_returns, 1);
            end
            
            % Ensemble combined predicted returns path (weighted average of active models)
            pred_path_returns = sum(active_weights .* Y_pred_models, 1);
            all_paths_weights_pooled = all_paths_weights_pooled / sum(all_paths_weights_pooled);
            
            % Intra-neighbor analog coherence (agreement among historical analog endpoints)
            if ~isempty(all_paths_returns_pooled)
                path_endpoints = sum(all_paths_returns_pooled, 2);
                norm_w = all_paths_weights_pooled / (sum(all_paths_weights_pooled) + 1e-8);
                analog_coherence = abs(sum(norm_w .* sign(path_endpoints)));
            else
                analog_coherence = 1.0;
            end
            
            % Generate bands using pooled paths
            all_paths_returns = all_paths_returns_pooled;
            
        else
            X_current = X_current_raw(:, opt_feat_indices);
            query_seq = X_current(end-seq_len+1 : end, :);
            query_X = query_seq(:)';
            
            % Vectorized fast distance evaluation
            if strcmp(best_dist, 'cosine')
                past_X_cos = history_X ./ (sqrt(sum(history_X.^2, 2)) + 1e-8);
                query_X_cos = query_X ./ (sqrt(sum(query_X.^2, 2)) + 1e-8);
                dists = 1 - (past_X_cos * query_X_cos');
                [distances, idx] = mink(dists, K);
            elseif strcmp(best_dist, 'correlation')
                past_X_zero = history_X - mean(history_X, 2);
                past_X_corr = past_X_zero ./ (sqrt(sum(past_X_zero.^2, 2)) + 1e-8);
                query_X_zero = query_X - mean(query_X, 2);
                query_X_corr = query_X_zero ./ (sqrt(sum(query_X_zero.^2, 2)) + 1e-8);
                dists = 1 - (past_X_corr * query_X_corr');
                [distances, idx] = mink(dists, K);
            elseif strcmp(best_dist, 'spearman')
                all_X = [history_X; query_X];
                all_X_rank = tiedrank(all_X')';
                all_X_rank_zero = all_X_rank - mean(all_X_rank, 2);
                all_X_rank_norm = all_X_rank_zero ./ (sqrt(sum(all_X_rank_zero.^2, 2)) + 1e-8);
                
                past_X_norm = all_X_rank_norm(1:end-1, :);
                query_X_norm = all_X_rank_norm(end, :);
                dists = 1 - (past_X_norm * query_X_norm');
                [distances, idx] = mink(dists, K);
            else
                [idx, distances] = knnsearch(history_X, query_X, 'K', K, 'Distance', best_dist);
            end
            
            distances = distances(:);
            idx = idx(:);
            
            weights = 1 ./ (distances + 1e-8);
            weights = weights / sum(weights);
            
            sigma_current = mean(current_vol_live(end-seq_len+1 : end));
            all_paths_returns = zeros(K, forecast_len);
            for j = 1:K
                neigh_idx = idx(j);
                sigma_neigh = mean(current_volatility(neigh_idx : neigh_idx + seq_len - 1));
                vol_scale = sigma_current / (sigma_neigh + 1e-8);
                vol_scale = min(max(vol_scale, 0.2), 5.0);
                all_paths_returns(j, :) = history_Y(neigh_idx, :) * vol_scale;
            end
            pred_path_returns = sum(weights .* all_paths_returns, 1);
        end
    catch ME
        fprintf('Warning in forecasting calculation: %s\n', ME.message);
        all_paths_returns_pooled = zeros(K, forecast_len);
        all_idx_pooled = [];
        all_paths_weights_pooled = ones(K, 1) / K;
        pred_path_returns = zeros(1, forecast_len);
    end
    
    if ~has_ensemble
        all_paths_returns_pooled = all_paths_returns;
        all_paths_weights_pooled = weights;
    end
    
    % Convert scaled log return paths to absolute price paths
    start_price = current_prices(end);
    all_cum_returns = cumsum(all_paths_returns_pooled, 2);
    all_price_paths = start_price * exp(all_cum_returns);
    
    % Store the individual paths and their pooled weights for this block
    all_price_paths_by_block{f} = all_price_paths;
    all_price_paths_weights{f} = all_paths_weights_pooled;
    
    % Calculate Majority Vote Consensus for this block
    if has_ensemble
        model_dirs = zeros(num_models, 1);
        for mi = 1:num_models
            if active_models_mask(mi)
                model_dirs(mi) = sign(sum(Y_pred_models(mi, :)));
            end
        end
        v_sum = sum(active_weights .* model_dirs);
        
        % Check for abstention and coherence thresholds in the current regime
        abstention_threshold = 0.0;
        coherence_threshold = 0.0;
        conf_type = 1;  % Default to VoteMagnitude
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
            % VoteMagnitude
            confidence = abs(v_sum);
            conf_name = 'VoteMagnitude';
        elseif conf_type == 2
            % Agreement: sum of weight of active models that agree with the final consensus direction
            consensus_dir = sign(v_sum);
            if consensus_dir == 0
                confidence = 0;
            else
                confidence = sum(active_weights(model_dirs == consensus_dir));
            end
            conf_name = 'Agreement';
        else
            % Combined: VoteMagnitude * Agreement
            consensus_dir = sign(v_sum);
            if consensus_dir == 0
                confidence = 0;
            else
                agreement_val = sum(active_weights(model_dirs == consensus_dir));
                confidence = abs(v_sum) * agreement_val;
            end
            conf_name = 'Combined';
        end
        
        vote_consensus_pct = abs(v_sum) * 100;
        
        if confidence < abstention_threshold || analog_coherence < coherence_threshold
            % Say which way the daily vote points and why it cannot trade (it used to read "Low Conf" even at 100% confidence)
            if v_sum > 0, vote_word = 'UP'; elseif v_sum < 0, vote_word = 'DOWN'; else, vote_word = 'TIE'; end
            if abstention_threshold > 1
                vote_dir_str = sprintf('ABSTAIN: regime %d switched off for %s (daily vote %s, %s %.3f)', ...
                    current_regime, asset_name, vote_word, conf_name, confidence);
            else
                vote_dir_str = sprintf('ABSTAIN (daily vote %s | %s %.3f, needs %.3f | coherence %.2f, needs %.2f)', ...
                    vote_word, conf_name, confidence, abstention_threshold, analog_coherence, coherence_threshold);
            end
        else
            if v_sum > 0
                vote_dir_str = sprintf('UP (Consensus: %.1f%% | %s Conf: %.3f | Coherence: %.1f%%)', vote_consensus_pct, conf_name, confidence, analog_coherence*100);
            elseif v_sum < 0
                vote_dir_str = sprintf('DOWN (Consensus: %.1f%% | %s Conf: %.3f | Coherence: %.1f%%)', vote_consensus_pct, conf_name, confidence, analog_coherence*100);
            else
                vote_dir_str = 'NEUTRAL / TIE';
            end
        end
    else
        v_sum = sign(sum(pred_path_returns));
        if v_sum > 0
            vote_dir_str = 'UP (100% Consensus)';
        elseif v_sum < 0
            vote_dir_str = 'DOWN (100% Consensus)';
        else
            vote_dir_str = 'NEUTRAL';
        end
    end
    
    if f == 1
        first_block_consensus = vote_dir_str;
    end
    
    % Compute proper weighted percentiles along the path dimension (1)
    p5_path = zeros(1, forecast_len);
    p25_path = zeros(1, forecast_len);
    p50_path = zeros(1, forecast_len);
    p75_path = zeros(1, forecast_len);
    p95_path = zeros(1, forecast_len);
    
    for t = 1:forecast_len
        p5_path(t)  = weighted_prctile(all_price_paths(:, t), all_paths_weights_pooled, 5);
        p25_path(t) = weighted_prctile(all_price_paths(:, t), all_paths_weights_pooled, 25);
        p50_path(t) = weighted_prctile(all_price_paths(:, t), all_paths_weights_pooled, 50);
        p75_path(t) = weighted_prctile(all_price_paths(:, t), all_paths_weights_pooled, 75);
        p95_path(t) = weighted_prctile(all_price_paths(:, t), all_paths_weights_pooled, 95);
    end
    
    % Calculate the mean forecast path as the voting-coefficient-weighted arithmetic average of all individual paths
    pred_price_path = sum(all_paths_weights_pooled .* all_price_paths, 1);
    
    % Append the predicted prices to current_prices for the NEXT iteration
    current_prices = [current_prices; pred_price_path'];
    
    % Save all arrays for plotting
    predicted_prices_all = [predicted_prices_all; pred_price_path'];
    predicted_p5_all  = [predicted_p5_all; p5_path'];
    predicted_p25_all = [predicted_p25_all; p25_path'];
    predicted_p50_all = [predicted_p50_all; p50_path'];
    predicted_p75_all = [predicted_p75_all; p75_path'];
    predicted_p95_all = [predicted_p95_all; p95_path'];
    
    fprintf('Forecast block %d (Days %d to %d) complete.\n', f, (f-1)*forecast_len + 1, f*forecast_len);
end

% =========================================================================
% Range source. The fan's outer lines (P5 / P25 / P75 / P95) come from the mixture-of-experts range that Python wrote just before this run
% (apply_range_override.m checks that it describes this very bar); the KNN's own band is kept in the signal as knn_predicted_p*. The KNN median
% and mean paths (direction, take-profit) are untouched.
% =========================================================================
knn_p5_all = predicted_p5_all;  knn_p25_all = predicted_p25_all;  knn_p75_all = predicted_p75_all;  knn_p95_all = predicted_p95_all;
[predicted_p5_all, predicted_p25_all, predicted_p75_all, predicted_p95_all, range_info] = apply_range_override(asset_name, anchor_date, ...
    real_btc_prices(feat_bar), forecast_len, predicted_p5_all, predicted_p25_all, predicted_p75_all, predicted_p95_all);
fprintf('Forecast range source: %s (%s)\n', range_info.source, range_info.note);
if strcmp(range_info.source, 'moe'), range_tag = ' (MoE)'; else, range_tag = ''; end

% =========================================================================
% Timescale KNNs (information only: they do not change the call, the stop or the gates), all over the full history:
%   weekly      weekly closes ending on the anchor's weekday; mean / median analog closes 1, 2, ... weeks after the anchor, splined to the 21 bars
%   s2 ... s6   every 2nd ... 6th daily close; the analogs' next 21 daily bars directly
%   agreement   how many of the 7 voices (daily vote, weekly, 2- to 6-bar) point up and how many down
% Method: multiscale_knn.m, stride_knn.m.
% =========================================================================
multiscale = struct();
try
    ms_anchor = feat_bar + (numel(ms_close_full) - n_bars);
    if ms_dn_full(ms_anchor) ~= floor(datenum(anchor_date))
        error('anchor %s not found in the full history', datestr(anchor_date, 'yyyy-mm-dd'));
    end
    ms_wd = weekday(ms_dn_full(max(1, ms_anchor - 59):ms_anchor));
    ms_every_day = any(ms_wd == 1 | ms_wd == 7);            % crypto: a bar for every calendar day
    ms_fc = trading_days_after(ms_dn_full(ms_anchor), forecast_len, ms_every_day);
    for ms_scale = {'weekly'}
        ms_out = multiscale_knn(ms_dn_full, ms_close_full, ms_anchor, ms_scale{1}, ms_fc, struct('every_day', ms_every_day));
        multiscale.(ms_scale{1}) = ms_out;
        if ms_out.available
            fprintf('%s KNN: %+.2f%% mean / %+.2f%% median over %d bars (%d analogs of %d, %.0f%% up; knots %s)\n', ...
                ms_scale{1}, ms_out.ret_mean_pct, ms_out.ret_median_pct, forecast_len, ms_out.K, ms_out.n_library, ...
                ms_out.analogs_up_pct, strjoin(ms_out.knot_dates, ', '));
        else
            fprintf('%s KNN unavailable: %s\n', ms_scale{1}, ms_out.note);
        end
    end
    for ms_k = 2:6
        ms_out = stride_knn(ms_close_full, ms_anchor, ms_k, struct('dn', ms_dn_full));
        multiscale.(sprintf('s%d', ms_k)) = ms_out;
        if ms_out.available
            fprintf('%d-bar KNN: %+.2f%% mean / %+.2f%% median, 90%% band %+.1f%% to %+.1f%% (%d analogs of %d, %.0f%% up)\n', ...
                ms_k, ms_out.ret_mean_pct, ms_out.ret_median_pct, ms_out.ret_p5_pct, ms_out.ret_p95_pct, ms_out.K, ...
                ms_out.n_library, ms_out.analogs_up_pct);
        else
            fprintf('%d-bar KNN unavailable: %s\n', ms_k, ms_out.note);
        end
    end
    ms_names = {'daily', 'weekly', 's2', 's3', 's4', 's5', 's6'};
    ms_votes = nan(1, numel(ms_names));
    ms_votes(1) = sign(v_sum);
    for ms_i = 2:numel(ms_names)
        if isfield(multiscale, ms_names{ms_i}) && multiscale.(ms_names{ms_i}).available
            ms_votes(ms_i) = sign(multiscale.(ms_names{ms_i}).ret_mean_pct);
        end
    end
    ms_have = isfinite(ms_votes);
    multiscale.agreement = struct('voices', {ms_names(ms_have)}, 'votes', ms_votes(ms_have), 'n_voices', sum(ms_have), ...
        'n_up', sum(ms_votes(ms_have) > 0), 'n_down', sum(ms_votes(ms_have) < 0), ...
        'all_agree', sum(ms_have) == numel(ms_names) && all(ms_votes == ms_votes(1)) && ms_votes(1) ~= 0);
    fprintf('Timescale KNNs: %d up, %d down of %d%s\n', multiscale.agreement.n_up, multiscale.agreement.n_down, multiscale.agreement.n_voices, ...
        repmat(' (all agree)', 1, multiscale.agreement.all_agree));
catch ME_ms
    fprintf('[Multiscale KNN] Notice: %s\n', ME_ms.message);
end

% =========================================================================
% The forecast fan as the average of the KNNs. On every forecast bar the fan's mean is the average
% of the KNNs' mean paths, its median the average of their medians, and each of P5 / P25 / P75 / P95 (take-profit P95 / stop P5
% so the stop-loss) the average of that line across the KNNs; each analog shapes only its own KNN's lines. The KNNs: the daily
% ensemble with its OWN analog band (not the mixture-of-experts range), weekly, and 2- to 6-bar.
% Off (data/fan_settings.json timescale_fan = false, written by Python from timescale_fan_enabled) or fewer than two KNNs:
% the fan stays as before (KNN mean / median, mixture-of-experts or KNN band). The LONG / SHORT call is not affected.
% =========================================================================
knn_mean_all = predicted_prices_all;
knn_p50_all = predicted_p50_all;
fan_knns = {};
if read_fan_setting()
    try
        fan_lv = {'mean', 'p5', 'p25', 'median', 'p75', 'p95'};
        F = struct('mean', knn_mean_all(:)', 'p5', knn_p5_all(:)', 'p25', knn_p25_all(:)', 'median', knn_p50_all(:)', ...
            'p75', knn_p75_all(:)', 'p95', knn_p95_all(:)');
        fan_knns = {'daily'};
        n_fc = numel(knn_mean_all);
        for fan_name = {'weekly', 's2', 's3', 's4', 's5', 's6'}
            if isfield(multiscale, fan_name{1}) && multiscale.(fan_name{1}).available && numel(multiscale.(fan_name{1}).path_mean) == n_fc
                fan_o = multiscale.(fan_name{1});
                for li = 1:numel(fan_lv)
                    F.(fan_lv{li}) = [F.(fan_lv{li}); fan_o.(['path_' fan_lv{li}])(:)'];
                end
                fan_knns{end+1} = fan_name{1}; %#ok<SAGROW>
            end
        end
        if numel(fan_knns) >= 2
            predicted_prices_all = mean(F.mean, 1)';
            predicted_p50_all = mean(F.median, 1)';
            predicted_p5_all = mean(F.p5, 1)';
            predicted_p25_all = mean(F.p25, 1)';
            predicted_p75_all = mean(F.p75, 1)';
            predicted_p95_all = mean(F.p95, 1)';
            range_info.source = 'timescales';
            range_info.note = sprintf('average of %d KNNs (%s)', numel(fan_knns), strjoin(fan_knns, ', '));
            range_info.trained_through = '';
            range_tag = sprintf(' (avg of %d KNNs)', numel(fan_knns));
        else
            fan_knns = {};
        end
    catch ME_fan
        fprintf('[Timescale fan] Notice: %s\n', ME_fan.message);
        fan_knns = {};
    end
end
if strcmp(range_info.source, 'timescales'), mid_tag = range_tag; else, mid_tag = ''; end
fprintf('Forecast fan: %s\n', range_info.note);

% =========================================================================
% Step 3: Visualization
% =========================================================================
fig = figure('Name', 'Multi-Block Future Analog Forecast', 'Position', [100, 100, 950, 520], 'Renderer', 'painters', 'Visible', 'off');

% Plot the last 90 days of the REAL price
plot_start = max(1, length(real_btc_prices) - 90);
plot(opentimes(plot_start:end), real_btc_prices(plot_start:end), 'k-', 'LineWidth', 2, 'DisplayName', sprintf('Actual %s Price', asset_name));
hold on;

% Define X coordinates for the future forecast
last_real_date = anchor_date;
future_x = last_real_date + (1:length(predicted_prices_all));
% Every forecast line is drawn from the anchor (the last closed bar, blue square) so it visibly starts at the price it is built on
fx0 = [last_real_date, future_x];
a0 = real_btc_prices(feat_bar);

% 1. The analogs of the KNNs, in the background, tinted like each KNN's own line: daily grey, weekly light orange, 2- to 6-bar
% light pink. Only each KNN's n_show heaviest analogs are drawn (all of them made the chart too heavy); the fan still uses all.
n_show = 5;
an_sets = {};
d_paths = all_price_paths_by_block{1};
[~, d_ord] = sort(all_price_paths_weights{1}(:), 'descend');
an_sets(end+1, :) = {d_paths(d_ord(1:min(n_show, end)), :), [0.72, 0.72, 0.72], ...
    sprintf('Daily KNN analogs (%d heaviest of %d)', min(n_show, size(d_paths, 1)), size(d_paths, 1))};
if isfield(multiscale, 'weekly') && multiscale.weekly.available && size(multiscale.weekly.analog_paths, 2) == forecast_len
    an_sets(end+1, :) = {heaviest(multiscale.weekly, n_show), [0.98, 0.80, 0.60], ...
        sprintf('Weekly KNN analogs (%d heaviest of %d)', min(n_show, multiscale.weekly.K), multiscale.weekly.K)};
end
s_paths = [];
for ms_k = 2:6
    ms_f = sprintf('s%d', ms_k);
    if isfield(multiscale, ms_f) && multiscale.(ms_f).available && size(multiscale.(ms_f).analog_paths, 2) == forecast_len
        s_paths = [s_paths; heaviest(multiscale.(ms_f), n_show)]; %#ok<AGROW>
    end
end
if ~isempty(s_paths)
    an_sets(end+1, :) = {s_paths, [0.94, 0.75, 0.88], sprintf('2-6 bar KNN analogs (%d heaviest of each)', n_show)};
end
for si = size(an_sets, 1):-1:1                         % 2- to 6-bar first, daily last so it stays on top
    P_set = an_sets{si, 1};
    for j = 1:size(P_set, 1)
        if j == 1
            plot(fx0, [a0, P_set(j, :)], 'Color', an_sets{si, 2}, 'LineWidth', 0.5, 'DisplayName', an_sets{si, 3});
        else
            plot(fx0, [a0, P_set(j, :)], 'Color', an_sets{si, 2}, 'LineWidth', 0.5, 'HandleVisibility', 'off');
        end
    end
end

% 2. Plot Quantile Confidence Boundary Lines (Clean paired limits without shaded fills)
% 90% Outer Tail Limits (P5 and P95) in Red (dashed)
plot(fx0, [a0; predicted_p95_all(:)], '--', 'Color', [0.90, 0.20, 0.20], 'LineWidth', 1.8, 'DisplayName', ['90% Upper Limit (P95)' range_tag]);
plot(fx0, [a0; predicted_p5_all(:)],  '--', 'Color', [0.90, 0.20, 0.20], 'LineWidth', 1.8, 'DisplayName', ['90% Lower Limit (P5)' range_tag]);

% 50% Core Limits (P25 and P75) in Green (solid)
plot(fx0, [a0; predicted_p75_all(:)], '-',  'Color', [0.10, 0.75, 0.35], 'LineWidth', 1.8, 'DisplayName', ['50% Core Upper (P75)' range_tag]);
plot(fx0, [a0; predicted_p25_all(:)], '-',  'Color', [0.10, 0.75, 0.35], 'LineWidth', 1.8, 'DisplayName', ['50% Core Lower (P25)' range_tag]);

% 3. Plot the Median Future Forecast Trajectory (Typical Path)
plot(fx0, [a0; predicted_p50_all(:)], 'b-', 'LineWidth', 1.8, 'DisplayName', ['Median Path (P50)' mid_tag]);

% 4. Plot the Mean Future Forecast Trajectory (Expected Path - Sky Blue, matching Web UI)
plot(fx0, [a0; predicted_prices_all(:)], '-', 'Color', [0.38, 0.65, 0.98], 'LineWidth', 2.2, 'DisplayName', sprintf('%d-Day Mean Path%s', forecast_len * num_forecasts, mid_tag));

% 4b. Weekly / monthly KNN mean (solid) and median (dotted) paths, information only
ms_styles = struct('weekly', [0.95, 0.55, 0.10]);
for ms_scale = {'weekly'}
    if isfield(multiscale, ms_scale{1}) && multiscale.(ms_scale{1}).available
        ms_o = multiscale.(ms_scale{1});
        ms_name = [upper(ms_scale{1}(1)) ms_scale{1}(2:end)];
        plot(fx0, [a0, ms_o.path_mean(:)'], '-', 'Color', ms_styles.(ms_scale{1}), 'LineWidth', 1.4, ...
            'DisplayName', sprintf('%s KNN mean (%+.1f%%)', ms_name, ms_o.ret_mean_pct));
        plot(fx0, [a0, ms_o.path_median(:)'], ':', 'Color', ms_styles.(ms_scale{1}), 'LineWidth', 1.6, ...
            'DisplayName', sprintf('%s KNN median (%+.1f%%)', ms_name, ms_o.ret_median_pct));
    end
end
ms_paths = [];
for ms_k = 2:6
    ms_f = sprintf('s%d', ms_k);
    if isfield(multiscale, ms_f) && multiscale.(ms_f).available
        ms_paths = [ms_paths; multiscale.(ms_f).path_mean]; %#ok<AGROW>
    end
end
if ~isempty(ms_paths)
    ms_avg = mean(ms_paths, 1);
    plot(fx0, [a0, ms_avg], '-', 'Color', [0.85, 0.30, 0.65], 'LineWidth', 1.4, 'DisplayName', ...
        sprintf('2-6 bar KNNs, avg of %d means (%+.1f%%)', size(ms_paths, 1), (ms_avg(end) / real_btc_prices(feat_bar) - 1) * 100));
end

% 5. TimesFM 3.0 Foundation AI & 70/30 Hybrid Trajectory Overlay
has_tfm_plot = false;
tfm_plot_data = struct();
tfm_forecast_file = fullfile('data', [asset_name '_timesfm_forecast.json']);

try
    py_script = '';
    if exist(fullfile('..', 'core', 'export_timesfm.py'), 'file')
        py_script = fullfile('..', 'core', 'export_timesfm.py');
    elseif exist(fullfile('core', 'export_timesfm.py'), 'file')
        py_script = fullfile('core', 'export_timesfm.py');
    elseif exist(fullfile(pwd, 'core', 'export_timesfm.py'), 'file')
        py_script = fullfile(pwd, 'core', 'export_timesfm.py');
    elseif exist(fullfile(pwd, '..', 'core', 'export_timesfm.py'), 'file')
        py_script = fullfile(pwd, '..', 'core', 'export_timesfm.py');
    end
    if ~isempty(py_script)
        cmd_tfm = sprintf('python "%s" %s', py_script, asset_name);
        [st_tfm, ~] = system(cmd_tfm);
        if st_tfm == 0 && exist(tfm_forecast_file, 'file')
            tfm_plot_data = jsondecode(fileread(tfm_forecast_file));
            if isfield(tfm_plot_data, 'timesfm_forecast') && isfield(tfm_plot_data.timesfm_forecast, 'trajectory')
                tfm_traj = reshape(tfm_plot_data.timesfm_forecast.trajectory, 1, []);
                if length(tfm_traj) >= length(future_x)
                    tfm_traj_sub = tfm_traj(1:length(future_x));
                    % Plot TimesFM Foundation Forecast (single row vector)
                    plot(future_x, tfm_traj_sub, '--', 'Color', [0.65, 0.35, 0.95], 'LineWidth', 2.0, ...
                        'DisplayName', sprintf('TimesFM (%+.1f%%)', tfm_plot_data.timesfm_forecast.predicted_return_pct));
                    
                    % Compute and plot 70/30 Blended Trajectory (strictly 1D row vector to avoid matrix expansion)
                    pred_knn_row = reshape(predicted_prices_all(1:length(future_x)), 1, []);
                    blended_traj = 0.70 * pred_knn_row + 0.30 * tfm_traj_sub;
                    blend_ret = ((blended_traj(end) - real_btc_prices(end)) / real_btc_prices(end)) * 100;
                    plot(future_x, blended_traj, '-.', 'Color', [0.0, 0.85, 0.75], 'LineWidth', 2.2, ...
                        'DisplayName', sprintf('70/30 Blend (%+.1f%%)', blend_ret));
                    has_tfm_plot = true;
                end
            end
        end
    end
catch ME_tfm_plot
    fprintf('[TimesFM-Plot] Notice: %s\n', ME_tfm_plot.message);
end

% Plot a marker at the junction (Today)
plot(opentimes(end), real_btc_prices(end), 'ko', 'MarkerFaceColor', 'r', 'HandleVisibility', 'off');
plot(anchor_date, real_btc_prices(feat_bar), 'ks', 'MarkerFaceColor', 'b', 'HandleVisibility', 'off');

if has_tfm_plot
    title({ sprintf('%s KNN + TimesFM Hybrid Forecast (70/30 Blend)', asset_name), ...
            sprintf('Consensus: %s (%d blocks of %d days)', first_block_consensus, num_forecasts, forecast_len) }, ...
            'FontSize', 10);
else
    title({ sprintf('%s KNN Forecast with Weighted Quantile Bands', asset_name), ...
            sprintf('Consensus: %s (%d blocks of %d days)', first_block_consensus, num_forecasts, forecast_len) }, ...
            'FontSize', 10);
end
% Fit the y axis to the price history and the fan with a margin; the few most extreme analogs may run off the edge.
y_lo = min([real_btc_prices(plot_start:end); predicted_p5_all(:)]);
y_hi = max([real_btc_prices(plot_start:end); predicted_p95_all(:)]);
ylim([y_lo - 0.25 * (y_hi - y_lo), y_hi + 0.25 * (y_hi - y_lo)]);
xlabel('Date');
ylabel('Price (USD)');
legend('Location', 'northwest', 'NumColumns', 2, 'FontSize', 8, 'Box', 'on', 'Color', [1 1 1 0.9]);
grid on;

% Save figure to file
plot_file = fullfile('data', [asset_name '_forecast.png']);
saveas(fig, plot_file);
if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    saveas(fig, 'future_forecast.png');
end
fprintf('Figure saved as %s\n', plot_file);
close(fig);

% Save trade signal data for trade_signal.m
signal = struct();
signal.asset = asset_name;
signal.date = datestr(opentimes(end), 'yyyy-mm-dd');
signal.entry_price = real_btc_prices(end);
signal.forecast_len = forecast_len;
signal.exit_date = datestr(opentimes(end) + forecast_len, 'yyyy-mm-dd');
signal.feature_date = datestr(anchor_date, 'yyyy-mm-dd');   % last CLOSED bar the features and the regime describe
signal.last_bar_partial = last_bar_partial;
signal.anchor_price = real_btc_prices(feat_bar);            % the forecast fan starts here
signal.predicted_mean = predicted_prices_all';
signal.predicted_p5 = predicted_p5_all';
signal.predicted_p25 = predicted_p25_all';
signal.predicted_p50 = predicted_p50_all';
signal.predicted_p75 = predicted_p75_all';
signal.predicted_p95 = predicted_p95_all';
signal.knn_predicted_mean = knn_mean_all';                 % the daily KNN's own mean / median paths (the fan's are the KNN average when range_source = 'timescales')
signal.knn_predicted_p50 = knn_p50_all';
signal.knn_predicted_p5 = knn_p5_all';                     % the daily KNN analogs' own band (replaced in the fan by the mixture-of-experts range or the KNN average)
signal.knn_predicted_p25 = knn_p25_all';
signal.knn_predicted_p75 = knn_p75_all';
signal.knn_predicted_p95 = knn_p95_all';
signal.range_source = range_info.source;                    % 'timescales' = mean, median and band are the average of the KNNs; 'moe' = band is the mixture-of-experts range; 'knn' = the daily analog band
signal.fan_knns = fan_knns;                                 % the KNNs averaged into the fan (empty when the fan is not the average)
signal.range_note = range_info.note;
signal.range_trained_through = range_info.trained_through;
signal.multiscale = multiscale;                             % weekly + 2- to 6-bar KNN readings and their agreement (information only)
signal.consensus_str = first_block_consensus;
if has_ensemble
    signal.num_models = num_models;
    signal.num_active = sum(active_models_mask);
    signal.num_agree = sum(model_dirs == sign(v_sum) & active_models_mask);
    signal.agree_weight = sum(active_weights(model_dirs == sign(v_sum) & active_models_mask));   % vote-weight share of those models
    signal.v_sum = v_sum;
    signal.confidence = confidence;
    signal.conf_name = conf_name;
    signal.abstention_threshold = abstention_threshold;
    signal.current_regime = current_regime;
    signal.analog_coherence = analog_coherence;
    signal.coherence_threshold = coherence_threshold;
    signal.regime_no_edge = false;               % this regime's best training-year threshold was right < 52% (it trades anyway)
    if has_regime_info && current_regime > 0 && isfield(regime_ensemble_results, 'regime_no_edge')
        signal.regime_no_edge = logical(regime_ensemble_results.regime_no_edge(current_regime));
    end
    % How independent the daily analogs are: the 21 models often pick the same few historical episodes (and neighbouring days
    % of them), so "21 of 21 models agree" can rest on a handful of episodes. Feature row r describes price bar r + feat_bar - N.
    an_bar = all_idx_pooled(:) + (feat_bar - N);
    an_bar = an_bar(an_bar >= 1 & an_bar <= numel(opentimes));
    an_day = dateshift(opentimes(an_bar), 'start', 'day');
    signal.analog_n = numel(all_idx_pooled);
    signal.analog_n_days = numel(unique(an_day));
    signal.analog_n_months = numel(unique(dateshift(an_day, 'start', 'month')));
    an_end = sum(all_paths_returns_pooled, 2);
    signal.analog_up_weight = sum(all_paths_weights_pooled(an_end > 0)) / max(sum(all_paths_weights_pooled), eps);
else
    signal.num_models = 1;
    signal.num_active = 1;
    signal.num_agree = 1;
    signal.v_sum = v_sum;
    signal.confidence = 1.0;
    signal.conf_name = 'Single';
    signal.abstention_threshold = 0;
    signal.current_regime = 0;
end

if has_tfm_plot
    signal.has_timesfm = true;
    signal.timesfm_forecast = tfm_plot_data.timesfm_forecast;
    signal.timesfm_validation = tfm_plot_data.timesfm_validation;
    if isfield(tfm_plot_data, 'timesfm_volatility')
        signal.timesfm_volatility = tfm_plot_data.timesfm_volatility;
    end
    signal.blended_return_pct = blend_ret;
    signal.blended_trajectory = blended_traj;
end

sig_file = fullfile('data', [asset_name '_last_signal.mat']);
save(sig_file, 'signal');
if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    save(fullfile('data', 'last_signal.mat'), 'signal');
end
fprintf('Trade signal data saved to %s\n', sig_file);

% Export studio indicators calculated directly by make_inputs
try
    if exist('data', 'var') && istable(data)
        export_studio_indicators(asset_name, data);
    else
        export_studio_indicators(asset_name);
    end
catch ME_ind
    fprintf('[Studio Export] Notice: %s\n', ME_ind.message);
end

close_pool();   % leave no parallel pool open after this asset
end

% =========================================================================
% Local Helper Functions
% =========================================================================
function on = read_fan_setting()
% data/fan_settings.json, written by Python before every run from timescale_fan_enabled; missing or unreadable = on.
on = true;
f = fullfile('data', 'fan_settings.json');
if isfile(f)
    try
        st = jsondecode(fileread(f));
        if isfield(st, 'timescale_fan'), on = logical(st.timescale_fan); end
    catch
    end
end
end

function val = weighted_prctile(Y, W, p)
    % Double precision, and only strictly increasing cumulative-weight points: with whole-history SP500 the analog weights come
    % from single-precision distances and an accumulated weight can stop increasing, which interp1 rejects. Otherwise identical.
    [Y_sorted, idx] = sort(double(Y(:)));
    W_sorted = double(W(idx));
    C = cumsum(W_sorted(:));
    C = C / C(end);
    C_adj = [0; C];
    Y_adj = [Y_sorted(1); Y_sorted];
    keep = [true; diff(C_adj) > 0];
    val = interp1(C_adj(keep), Y_adj(keep), p/100, 'linear');
end

function P = heaviest(o, n)
% The n analog paths of a timescale KNN reading with the largest weights.
[~, ord] = sort(o.analog_weights(:), 'descend');
P = o.analog_paths(ord(1:min(n, end)), :);
end
