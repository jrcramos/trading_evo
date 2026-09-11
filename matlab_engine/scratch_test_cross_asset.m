% scratch_test_cross_asset.m
% Test JPY_USD with Yield/DXY and MSTR with BTC

fprintf('\n========================================================================\n');
fprintf('  TESTING CROSS-ASSET INGESTION: JPY_USD (Macro) & MSTR (BTC)\n');
fprintf('========================================================================\n');

% 1. JPY_USD with Macro Indicators
fprintf('\n--- Evaluating JPY_USD with TNX_10Y & DXY Features ---\n');
jpy_file = fullfile('data', 'JPY_USD_1d.csv');
macro_file = fullfile('data', 'macro_indicators_1d.csv');

jpy_data = readtable(jpy_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
if height(jpy_data) > 2500, jpy_data = jpy_data(end-2500+1:end, :); end
macro_data = readtable(macro_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');

assignin('base', 'asset_name', 'JPY_USD');
[X_base, ~, ~, ~, ~, ret_jpy, fn_base] = make_inputs(jpy_data);

% Parse dates
raw_jd = string(jpy_data.Date);
jpy_dates = datetime(extractBefore(raw_jd, 11), 'InputFormat', 'yyyy-MM-dd');

raw_md = string(macro_data.Date);
macro_dates = datetime(extractBefore(raw_md, 11), 'InputFormat', 'yyyy-MM-dd');

N = height(jpy_data);
macro_vars = macro_data.Properties.VariableNames(2:end);
aligned_macro = nan(N, numel(macro_vars));
last_known = nan(1, numel(macro_vars));
m_idx = 1;
for t = 1:N
    target_d = jpy_dates(t);
    while m_idx <= height(macro_data) && macro_dates(m_idx) <= target_d
        row_vals = table2array(macro_data(m_idx, 2:end));
        valid_m = ~isnan(row_vals);
        last_known(valid_m) = row_vals(valid_m);
        m_idx = m_idx + 1;
    end
    aligned_macro(t, :) = last_known;
end
aligned_macro = fillmissing(fillmissing(aligned_macro, 'previous'), 'next');

% Build Macro Rate Features
y10 = aligned_macro(:, strcmp(macro_vars, 'TNX_10Y'));
dxy = aligned_macro(:, strcmp(macro_vars, 'DXY'));

y10_roc21 = [zeros(21,1); log(max(y10(22:end), 0.1) ./ max(y10(1:end-21), 0.1))];
y10_ema_dist = (y10 - movmean(y10, [20 0])) ./ (movmean(y10, [20 0]) + 1e-6);
dxy_roc21 = [zeros(21,1); log(max(dxy(22:end), 0.1) ./ max(dxy(1:end-21), 0.1))];
dxy_ema_dist = (dxy - movmean(dxy, [20 0])) ./ (movmean(dxy, [20 0]) + 1e-6);

% Evaluate Directional IC with JPY 21-day returns
valid_len = size(X_base, 1);
y10_roc21 = y10_roc21(end-valid_len+1 : end);
y10_ema_dist = y10_ema_dist(end-valid_len+1 : end);
dxy_roc21 = dxy_roc21(end-valid_len+1 : end);
dxy_ema_dist = dxy_ema_dist(end-valid_len+1 : end);

forecast_len = 21;
seq_len = 28;
K = 7;
num_samples = valid_len - seq_len - forecast_len + 1;
Y_21 = zeros(valid_len, 1);
for t = 1:valid_len-forecast_len+1
    Y_21(t) = sum(ret_jpy(t : t+forecast_len-1));
end

test_frac = 0.20;
train_idx = 1 : round(num_samples * (1 - test_frac));
test_idx = (round(num_samples * (1 - test_frac)) + 1) : num_samples;

ic_y10 = corr(y10_roc21(train_idx), sign(Y_21(train_idx)), 'type', 'Spearman');
ic_dxy = corr(dxy_roc21(train_idx), sign(Y_21(train_idx)), 'type', 'Spearman');
fprintf('  TNX 10Y ROC21 Directional IC with USDJPY: %+.4f\n', ic_y10);
fprintf('  DXY ROC21 Directional IC with USDJPY:     %+.4f\n', ic_dxy);

% Test KNN with Macro Features
macro_sub = [y10_roc21, y10_ema_dist, dxy_roc21, dxy_ema_dist];
% Add 4 top technical features from X_base
f_top = [22, 24, 52, 70];
X_jpy_macro = [X_base(:, f_top), macro_sub];
nf = size(X_jpy_macro, 2);

X_flat = zeros(valid_len, nf * seq_len);
for fi = 1:nf
    col_v = X_jpy_macro(:, fi);
    col_idx = (fi-1)*seq_len + (1:seq_len);
    for shift = 0:seq_len-1
        X_flat(seq_len:end, col_idx(shift+1)) = col_v(shift+1 : end-seq_len+shift+1);
    end
end
X_rank = tiedrank(X_flat')';
X_zero = X_rank - mean(X_rank, 2);
X_norm = X_zero ./ (sqrt(sum(X_zero.^2, 2)) + 1e-8);

num_test = length(test_idx);
actual_returns = zeros(num_test, 1);
pred_returns = zeros(num_test, 1);
agreements = zeros(num_test, 1);

for ti = 1:num_test
    t = test_idx(ti) + seq_len - 1;
    valid_history_end = t - forecast_len;
    
    query_n = X_norm(t, :);
    past_n = X_norm(seq_len : valid_history_end, :);
    
    dists = 1 - (past_n * query_n');
    [~, idx_rel] = mink(dists, K);
    knn_idx = idx_rel + seq_len - 1;
    
    neigh_returns = zeros(K, 1);
    for j = 1:K
        n_t = knn_idx(j);
        neigh_returns(j) = sum(ret_jpy(n_t : n_t+forecast_len-1));
    end
    
    pred_returns(ti) = mean(neigh_returns);
    actual_returns(ti) = sum(ret_jpy(t : t+forecast_len-1));
    agreements(ti) = abs(sum(neigh_returns > 0) - sum(neigh_returns < 0)) / K;
end

valid = actual_returns ~= 0;
acc_raw = sum(sign(pred_returns(valid)) == sign(actual_returns(valid))) / sum(valid) * 100;
m75 = agreements >= 0.70 & valid;
if sum(m75) > 10
    acc_75 = sum(sign(pred_returns(m75)) == sign(actual_returns(m75))) / sum(m75) * 100;
else
    acc_75 = nan;
end
fprintf('  JPY_USD (Macro + Neighbor Coherence):\n');
fprintf('    Raw Accuracy:         %.2f%%\n', acc_raw);
fprintf('    Coherence >= 70%% Acc: %.2f%% (Trades: %d)\n', acc_75, sum(m75));

% 2. MSTR with BTC Features
fprintf('\n--- Evaluating MSTR with BTC Ingestion ---\n');
mstr_file = fullfile('data', 'MSTR_1d.csv');
btc_file = fullfile('data', 'BTCUSDT_1d.csv');
if ~exist(btc_file, 'file'), btc_file = fullfile('data', 'BTC_1d.csv'); end

mstr_data = readtable(mstr_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
if height(mstr_data) > 2500, mstr_data = mstr_data(end-2500+1:end, :); end
btc_data = readtable(btc_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');

assignin('base', 'asset_name', 'MSTR');
[X_mstr_base, ~, ~, ~, ~, ret_mstr, ~] = make_inputs(mstr_data);

% Align BTC returns with MSTR dates
raw_md = string(mstr_data.Date);
mstr_dates = datetime(extractBefore(raw_md, 11), 'InputFormat', 'yyyy-MM-dd');

if ismember('OpenTime', btc_data.Properties.VariableNames)
    raw_bd = string(btc_data.OpenTime);
else
    raw_bd = string(btc_data.Date);
end
try
    btc_dates = datetime(raw_bd, 'InputFormat', 'dd-MMM-yyyy');
catch
    try
        btc_dates = datetime(extractBefore(raw_bd, 11), 'InputFormat', 'yyyy-MM-dd');
    catch
        btc_dates = datetime(raw_bd);
    end
end
btc_close = btc_data.Close;

btc_aligned = nan(height(mstr_data), 1);
b_idx = 1;
for t = 1:height(mstr_data)
    target_d = mstr_dates(t);
    while b_idx <= height(btc_data) && btc_dates(b_idx) <= target_d
        btc_aligned(t) = btc_close(b_idx);
        b_idx = b_idx + 1;
    end
end
btc_aligned = fillmissing(btc_aligned, 'previous');
btc_aligned = fillmissing(btc_aligned, 'next');

btc_ret21 = [zeros(21, 1); log(btc_aligned(22:end) ./ btc_aligned(1:end-21))];
btc_dist55 = (btc_aligned - movmean(btc_aligned, [54 0])) ./ (movmean(btc_aligned, [54 0]) + 1e-6);

valid_len = size(X_mstr_base, 1);
btc_ret21 = btc_ret21(end-valid_len+1 : end);
btc_dist55 = btc_dist55(end-valid_len+1 : end);

ic_btc_ret = corr(btc_ret21(train_idx), sign(Y_21(train_idx)), 'type', 'Spearman');
fprintf('  BTC Return 21 Directional IC with MSTR: %+.4f\n', ic_btc_ret);

% Evaluate MSTR with BTC + Neighbor Agreement
X_mstr_btc = [X_mstr_base(:, f_top), btc_ret21, btc_dist55];
nf = size(X_mstr_btc, 2);

X_flat = zeros(valid_len, nf * seq_len);
for fi = 1:nf
    col_v = X_mstr_btc(:, fi);
    col_idx = (fi-1)*seq_len + (1:seq_len);
    for shift = 0:seq_len-1
        X_flat(seq_len:end, col_idx(shift+1)) = col_v(shift+1 : end-seq_len+shift+1);
    end
end
X_rank = tiedrank(X_flat')';
X_zero = X_rank - mean(X_rank, 2);
X_norm = X_zero ./ (sqrt(sum(X_zero.^2, 2)) + 1e-8);

for ti = 1:num_test
    t = test_idx(ti) + seq_len - 1;
    valid_history_end = t - forecast_len;
    
    query_n = X_norm(t, :);
    past_n = X_norm(seq_len : valid_history_end, :);
    
    dists = 1 - (past_n * query_n');
    [~, idx_rel] = mink(dists, K);
    knn_idx = idx_rel + seq_len - 1;
    
    neigh_returns = zeros(K, 1);
    for j = 1:K
        n_t = knn_idx(j);
        neigh_returns(j) = sum(ret_mstr(n_t : n_t+forecast_len-1));
    end
    
    pred_returns(ti) = mean(neigh_returns);
    actual_returns(ti) = sum(ret_mstr(t : t+forecast_len-1));
    agreements(ti) = abs(sum(neigh_returns > 0) - sum(neigh_returns < 0)) / K;
end

valid = actual_returns ~= 0;
acc_raw = sum(sign(pred_returns(valid)) == sign(actual_returns(valid))) / sum(valid) * 100;
m75 = agreements >= 0.70 & valid;
if sum(m75) > 10
    acc_75 = sum(sign(pred_returns(m75)) == sign(actual_returns(m75))) / sum(m75) * 100;
else
    acc_75 = nan;
end
fprintf('  MSTR (BTC Ingestion + Neighbor Coherence):\n');
fprintf('    Raw Accuracy:         %.2f%%\n', acc_raw);
fprintf('    Coherence >= 70%% Acc: %.2f%% (Trades: %d)\n', acc_75, sum(m75));
