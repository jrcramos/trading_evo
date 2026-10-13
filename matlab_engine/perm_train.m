function perm_train(asset)
% PERM_TRAIN  One training of the asset's KNN ensemble on the year split in data/yearsplit.txt (the Full Reset tuning steps:
% rebuild_ensemble -> train_knn -> calibrate_asset_thresholds, which ends with the causal backtest_knn export). Called once per
% year permutation by core/permutation_search.py; the Python side scores the export on the permutation's validation + test years.
asset = upper(char(asset));
assignin('base', 'asset_name', asset);
assignin('base', 'scenario', 2);
open_pool6();
pool_guard = onCleanup(@close_pool); %#ok<NASGU>
t0 = tic;
rebuild_ensemble([], [], [], asset);
fprintf('[perm_train] %s rebuild done (%.1f min)\n', asset, toc(t0) / 60);
run_train(asset);
fprintf('[perm_train] %s train done (%.1f min)\n', asset, toc(t0) / 60);
calibrate_asset_thresholds(asset, 72.0);
fprintf('PERM_TRAIN_DONE %s (%.1f min)\n', asset, toc(t0) / 60);
end

function run_train(asset)
% train_knn is a script that clears its workspace; run it in this function's own workspace.
asset_name = asset; %#ok<NASGU>
scenario = 2; %#ok<NASGU>
train_knn;
end
