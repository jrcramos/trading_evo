function calibrate_asset_thresholds(asset_name, min_acc_target)
% =========================================================================
% calibrate_asset_thresholds.m
% Precision Threshold Calibration for OmniKNN Assets
%
% Sweeps selective abstention thresholds and per-regime confidence metrics on a TUNING WINDOW
% (35%..80% of history, embargoed from the end), choosing by Wilson lower bound on independent
% trades. The final 20% is never used for selection and is reported separately as held-out.
% min_acc_target is accepted for backward compatibility but no longer drives selection.
% Directly updates data/{asset}_knn_model.mat and re-runs backtest_knn.m.
% =========================================================================

if nargin < 1 || isempty(asset_name)
    asset_name = 'GOLD';
end
if nargin < 2 || isempty(min_acc_target)
    min_acc_target = 75.0;
end
asset_name = upper(char(asset_name));

set(0, 'DefaultFigureVisible', 'off');

fprintf('========================================================================\n');
fprintf('  CALIBRATING SELECTIVE THRESHOLDS FOR %s (tuning window only; final 20%% held out)\n', asset_name);
fprintf('========================================================================\n');

model_file = fullfile('data', [asset_name '_knn_model.mat']);
if strcmp(asset_name, 'BTC') && ~isfile(model_file)
    model_file = 'knn_model.mat';
end
if ~isfile(model_file)
    error('Model file %s does not exist. Train model first.', model_file);
end

if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    data_file = fullfile('data', 'BTCUSDT_1d.csv');
    if ~isfile(data_file)
        data_file = fullfile('data', 'BTC_1d.csv');
    end
else
    data_file = fullfile('data', [asset_name '_1d.csv']);
end
if ~isfile(data_file)
    error('Data file %s does not exist.', data_file);
end

data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
[X_raw, ~, current_volatility, ~, ~, ret_all, ~] = make_inputs(data);

load(model_file, 'ensemble_models', 'forecast_len', 'regime_ensemble_results');
num_models = length(ensemble_models);
N = size(X_raw, 1);
% The held-out boundary must be the one backtest_knn.m uses, which reads seq_len from the model file (not from model 1).
seq_len = 28;
try
    sl_file = load(model_file, 'seq_len');
    if ~isempty(sl_file.seq_len), seq_len = sl_file.seq_len; end
catch
    if isfield(ensemble_models(1), 'seq_len') && ~isempty(ensemble_models(1).seq_len)
        seq_len = ensemble_models(1).seq_len;
    end
end

num_samples = N - seq_len - forecast_len + 1;
% Honest split: thresholds are tuned ONLY on an earlier window; the final 20% (the block backtest_knn
% reports as held-out) is never used to choose anything. A forecast_len-bar embargo separates them
% because each label looks 21 bars ahead.
test_frac = 0.20;
test_start = round(num_samples * (1 - test_frac));
tune_start = round(num_samples * 0.35);
tune_end = test_start - forecast_len - 1;
calc_idx = [tune_start : tune_end, test_start : num_samples];
num_test = length(calc_idx);
is_tune = calc_idx <= tune_end;
is_tune = is_tune(:);
is_heldout = ~is_tune;
ys_ho = [];
if yearsplit_active()
    yearsplit_check(asset_name);
    [ys_tr, ys_ho] = yearsplit_masks(data, N, forecast_len);
    calc_idx = (forecast_len + 60) : num_samples;
    is_tune = ys_tr(calc_idx + seq_len - 1); is_tune = is_tune(:);
    is_heldout = ~is_tune;
    num_test = length(calc_idx);
    fprintf('[yearsplit] thresholds tuned on %d TRAIN samples only\n', sum(is_tune));
end

% Use a shared-memory THREAD pool, created BEFORE the first parfor. If the first parfor runs with no
% pool, MATLAB auto-starts a process pool (one full copy of ensemble_models per worker, which holds a
% large history_X per model) and can exhaust RAM on long histories such as BTC.
% Exactly 6 workers; closed again at the end (and on any error) via pool_guard.
open_pool6();
pool_guard = onCleanup(@close_pool); %#ok<NASGU>

% Precompute causal rank norms for all models
history_X_rank_norm = cell(num_models, 1);
norm_single = size(X_raw, 1) * sum(arrayfun(@(m) numel(m.opt_feat_indices) * m.seq_len, ensemble_models)) * 8 > 1.2e9;   % whole-history SP500: store the analog matrices in single precision (RAM)
mean_vol_ens = cell(num_models, 1);
parfor mi = 1:num_models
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
    X_rank = rank_rows(X_flat);   % = tiedrank(X_flat')', vectorised (rank_rows.m)
    X_zero = X_rank - mean(X_rank, 2);
    history_X_rank_norm{mi} = X_zero ./ (sqrt(sum(X_zero.^2, 2)) + 1e-8);
    if norm_single, history_X_rank_norm{mi} = single(history_X_rank_norm{mi}); end
    mean_vol_ens{mi} = movmean(current_volatility, [s_len-1 0]);  % trailing window ending at the sequence end (a [0 L-1] window looked L-1 bars into the future)
end

% Precompute trajectory and regime for test samples
vol_21 = causal_regime_vol(ret_all);  % causal: no return after the signal bar (see causal_regime_vol.m)
regime_rows = causal_regime_labels(vol_21);   % rolling causal rank of that volatility (see causal_regime_labels.m)
vol_percentiles = regime_ensemble_results.vol_percentiles;

regimes_test = zeros(num_test, 1);
confidences_all = zeros(num_test, 3);
coherence_all = zeros(num_test, 1);
pred_dirs = zeros(num_test, 1);
actual_returns = zeros(num_test, 1);

vote_weights_all = [ensemble_models.vote_weight]';
model_regimes = [ensemble_models.regime]';

% Fast path (2026-10-13): each model's neighbours for all the days it votes on, in blocks of days with one matrix product each
% (knn_neighbors_block.m) instead of one matrix-vector product per day inside the loop below; the loop only reads them.
t_all_c = calc_idx(:) + seq_len - 1;
reg_all_c = regime_rows(t_all_c);
nn_d_c = cell(num_models, 1); nn_i_c = cell(num_models, 1); nn_pos_c = cell(num_models, 1);
for mi = 1:num_models
    sel_c = reg_all_c == model_regimes(mi);
    [nn_d_c{mi}, nn_i_c{mi}] = knn_neighbors_block(history_X_rank_norm{mi}, t_all_c(sel_c), ensemble_models(mi).seq_len, ...
        t_all_c(sel_c) - forecast_len, ensemble_models(mi).K, ys_ho);
    pos_c = zeros(num_test, 1);
    pos_c(sel_c) = 1:nnz(sel_c);
    nn_pos_c{mi} = pos_c;
end

open_pool6();

parfor ti = 1:num_test
    i = calc_idx(ti);
    t = i + seq_len - 1;
    valid_history_end = t - forecast_len;
    actual_returns(ti) = sum(ret_all(t : t+forecast_len-1));
    
    reg = regime_rows(t);
    regimes_test(ti) = reg;
    
    active_mask = (model_regimes == reg);
    active_w = vote_weights_all .* active_mask;
    active_w = active_w / sum(active_w);
    
    m_dirs = zeros(num_models, 1);
    all_pooled_ret = [];
    all_pooled_w = [];
    for mi = 1:num_models
        if ~active_mask(mi), continue; end
        s_len = ensemble_models(mi).seq_len;
        K = ensemble_models(mi).K;
        p_c = nn_pos_c{mi}(ti);   % neighbours precomputed in blocks before the loop (knn_neighbors_block.m)
        dv_all = nn_d_c{mi}(p_c, 1:K)';
        knn_idx = nn_i_c{mi}(p_c, 1:K)';
        
        weights = 1 ./ (dv_all(:) + 1e-8);
        weights = weights / sum(weights);
        
        mean_v = mean_vol_ens{mi};
        sig_curr = mean_v(t);
        scaled_Y = zeros(K, 1);
        for j = 1:K
            n_t = knn_idx(j);
            % Index 0 = no usable past day for this place (the day has fewer than K non-held-out past days, e.g. SP500's first
            % days of 1929 when 1929 is a held-out year): its distance is Inf, so its weight is 0 and it adds nothing, exactly as
            % in the per-day engine, where such a place pointed at a held-out row with Inf distance.
            if n_t < 1, continue; end
            vol_scale = min(max(sig_curr / (mean_v(n_t) + 1e-8), 0.2), 5.0);
            scaled_Y(j) = sum(ret_all(n_t : n_t+forecast_len-1)) * vol_scale;
        end
        m_dirs(mi) = sign(sum(weights .* scaled_Y));
        all_pooled_ret = [all_pooled_ret; scaled_Y];
        all_pooled_w = [all_pooled_w; active_w(mi) * weights];
    end
    
    if ~isempty(all_pooled_ret)
        norm_w = all_pooled_w / (sum(all_pooled_w) + 1e-8);
        coherence_all(ti) = abs(sum(norm_w .* sign(all_pooled_ret)));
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
    
    confidences_all(ti, :) = [abs(v_sum), ag_val, abs(v_sum) * ag_val];
    pred_dirs(ti) = sign(v_sum);
end

actual_dirs = sign(actual_returns);
valid_all = actual_dirs ~= 0 & pred_dirs ~= 0;

% Decoupled Independent Regime Optimization (Confidence + Coherence + Selective Abstention)
best_reg_T = [0.45; 0.45; 0.45];
best_reg_ct = [1; 1; 1];
best_reg_coh = [0.0; 0.0; 0.0];
reg_no_edge = false(3, 1);   % regimes whose best tuning-window threshold was right less than 52% of the time (they still trade)
conf_type_names = {'VoteMagnitude', 'ConsensusAgreement', 'Combined'};

coherence_candidates = [0.0, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75];

for reg = 1:3
    r_idx = find(regimes_test == reg & valid_all & is_tune);   % tuning window only
    n_r = length(r_idx);
    if isempty(r_idx)
        % No tuning bar in this regime: no filter, every vote of the regime trades (a regime is never switched off, 2026-10-23)
        best_reg_T(reg) = 0;
        best_reg_coh(reg) = 0;
        best_reg_ct(reg) = 1;
        reg_no_edge(reg) = true;
        continue;
    end
    
    best_r_score = -inf;
    best_r_T = 0.40;
    best_r_ct = 1;
    best_r_coh = 0.0;
    best_r_acc = 0;
    best_r_trades = 0;
    best_r_cov = 0;
    
    % Minimum signals: at least one horizon's worth and 15% of the regime's tuning bars
    min_trades_regime = max(forecast_len, round(n_r * 0.15));
    is_correct = (actual_dirs(r_idx) == pred_dirs(r_idx));
    
    for ct = 1:3
        c_vals = confidences_all(r_idx, ct);
        coh_vals = coherence_all(r_idx);
        
        if ct == 1
            thresh_candidates = 0.20 : 0.03 : 0.98;
        elseif ct == 2
            thresh_candidates = 0.50 : 0.03 : 0.99;
        else
            thresh_candidates = 0.15 : 0.03 : 0.95;
        end
        
        for th = thresh_candidates
            for coh_th = coherence_candidates
                act_sub = (c_vals >= th) & (coh_vals >= coh_th);
                n_act = sum(act_sub);
                
                if n_act >= min_trades_regime
                    acc = sum(is_correct(act_sub)) / n_act * 100;
                    cov_sub = n_act / n_r * 100;

                    % Robust score: Wilson lower bound on the EFFECTIVE number of independent trades
                    % (consecutive bars share ~all of their outcome, so n_eff = n / forecast_len).
                    % A lucky high-accuracy/low-count threshold scores poorly; a stable one scores well.
                    n_eff = max(1, n_act / forecast_len);
                    lb = wilson_lower(acc / 100 * n_eff, n_eff) * 100;
                    score = lb + 0.05 * min(cov_sub, 50.0);
                    
                    if score > best_r_score
                        best_r_score = score;
                        best_r_T = th;
                        best_r_ct = ct;
                        best_r_coh = coh_th;
                        best_r_acc = acc;
                        best_r_trades = n_act;
                        best_r_cov = cov_sub;
                    end
                end
            end
        end
    end
    
    % A regime is never switched off (user decision 2026-10-23; until then a threshold of 1.01 blocked every vote of a regime whose
    % best tuning-window threshold was right less than 52% of the time). It keeps that best threshold, flagged in reg_no_edge; with
    % too few signals at every threshold, every vote of the regime trades.
    if best_r_score == -inf
        best_reg_T(reg) = 0;
        best_reg_coh(reg) = 0;
        best_reg_ct(reg) = 1;
        reg_no_edge(reg) = true;
        fprintf('  Regime %d (N=%d): no threshold gives %d signals: no filter, every vote trades.\n', reg, n_r, min_trades_regime);
    else
        best_reg_T(reg) = best_r_T;
        best_reg_ct(reg) = best_r_ct;
        best_reg_coh(reg) = best_r_coh;
        reg_no_edge(reg) = best_r_acc < 52.0;
        fprintf('  Regime %d: Metric = %s | Thresh = %.2f | Coherence = %.2f | Acc = %6.2f%% | Trades = %d (Cov: %5.1f%%)%s\n', ...
            reg, conf_type_names{best_r_ct}, best_r_T, best_r_coh, best_r_acc, best_r_trades, best_r_cov, ...
            repmat(' [below 52%: still trades]', 1, reg_no_edge(reg)));
    end
end

% Total test set active directional accuracy
act_all = false(num_test, 1);
for reg = 1:3
    r_mask = (regimes_test == reg) & valid_all;
    act_all(r_mask) = (confidences_all(r_mask, best_reg_ct(reg)) >= best_reg_T(reg)) & ...
                      (coherence_all(r_mask) >= best_reg_coh(reg));
end
fprintf('  Tuning window (thresholds chosen here, so optimistic):\n');
tw = act_all & is_tune;
fprintf('    Active accuracy %6.2f%% | coverage %5.1f%% | signals %d\n', ...
    sum(actual_dirs(tw) == pred_dirs(tw)) / max(1, sum(tw)) * 100, sum(tw) / max(1, sum(is_tune)) * 100, sum(tw));
ho = act_all & is_heldout;
calib_acc = sum(actual_dirs(ho) == pred_dirs(ho)) / max(1, sum(ho)) * 100;
calib_cov = sum(ho) / max(1, sum(is_heldout)) * 100;
fprintf('  Untouched held-out block (final 20%%, never used for tuning): accuracy %6.2f%% | coverage %5.1f%% | signals %d\n', ...
    calib_acc, calib_cov, sum(ho));

% Save to model file
regime_ensemble_results.abstention_thresholds = best_reg_T(:);
regime_ensemble_results.regime_best_conf_types = best_reg_ct(:);
regime_ensemble_results.coherence_thresholds = best_reg_coh(:);
regime_ensemble_results.regime_no_edge = reg_no_edge(:);   % shown on the card: the regime trades, but showed no edge in tuning
save(model_file, 'regime_ensemble_results', '-append');
fprintf('  Saved calibrated thresholds & conf_types into %s\n', model_file);
if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    btc_backup = fullfile('data', 'BTC_knn_model.mat');
    if isfile(btc_backup) && ~strcmp(model_file, btc_backup)
        save(btc_backup, 'regime_ensemble_results', '-append');
    end
    btc_root = 'knn_model.mat';
    if isfile(btc_root) && ~strcmp(model_file, btc_root)
        save(btc_root, 'regime_ensemble_results', '-append');
    end
end

% Execute out-of-sample backtest to update JSON
fprintf('  Verifying with causal backtest_knn.m...\n');
assignin('base', 'asset_name', asset_name);
assignin('base', 'test_fraction', 0.20);
eval('backtest_knn');

fprintf('========================================================================\n');
fprintf('  CALIBRATION COMPLETED FOR %s: Acc=%.2f%% | PF=%.2f\n', ...
    asset_name, dir_acc_test_active_vote, tm_active_test.profit_factor);
fprintf('========================================================================\n\n');

end

function lb = wilson_lower(wins, n)
% Lower bound of the 95% Wilson interval for a binomial proportion (returned as a fraction).
    if n <= 0
        lb = 0;
        return;
    end
    z = 1.96;
    p = min(max(wins / n, 0), 1);
    denom = 1 + z^2 / n;
    centre = p + z^2 / (2 * n);
    half = z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2));
    lb = (centre - half) / denom;
end
