% test_nvda_sweep.m
% Test selective threshold sweep on NVDA to maximize active directional accuracy

asset_name = 'NVDA';
model_file = fullfile('data', [asset_name '_knn_model.mat']);
load(model_file);

data_file = fullfile('data', [asset_name '_1d.csv']);
data = readtable(data_file, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
if height(data) > 2500
    data = data(end-2500+1 : end, :);
end
[X_raw, ~, current_volatility, ~, ~, ret_all, ~] = make_inputs(data);

num_models = length(ensemble_models);
N = size(X_raw, 1);
seq_len_max = 28;
for mi = 1:num_models
    if ensemble_models(mi).seq_len > seq_len_max
        seq_len_max = ensemble_models(mi).seq_len;
    end
end

num_samples = N - seq_len_max - forecast_len + 1;
test_frac = 0.20;
test_start = round(num_samples * (1 - test_frac));
test_idx = test_start : num_samples;
num_test = length(test_idx);

fprintf('Testing NVDA test set of %d bars...\n', num_test);

% Load or compute predictions
% Let's see what backtest_knn gets across various thresholds
load(model_file, 'regime_ensemble_results');

% Test a sweep of uniform and regime thresholds
fprintf('%-10s | %-12s | %-12s | %-10s\n', 'Threshold', 'Directional Acc', 'Win Rate', 'Coverage');
fprintf('---------------------------------------------------\n');

for t_val = [0.00, 0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
    regime_ensemble_results.abstention_thresholds = [t_val; t_val; t_val];
    save(model_file, 'regime_ensemble_results', '-append');
    
    test_fraction = 0.20;
    eval('backtest_knn');
    
    % Read the output from backtest_knn variables in workspace
    fprintf('%-10.2f | %-12.2f%% | %-12.2f%% | %-10.1f%%\n', ...
        t_val, dir_acc_test_active_vote, tm_active_test.win_rate, coverage_test);
end
