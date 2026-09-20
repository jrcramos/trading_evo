% optimize_all_assets.m
% Optimizes features and selective thresholds for all registered assets

assets_to_optimize = {'BTC', 'ETH', 'NVDA', 'MSTR', 'SP500', 'GOLD', 'JPY_USD', 'GOOGL', 'BRK_B'};

% Try to dynamically read from config/assets.json if available
config_path = fullfile('..', 'config', 'assets.json');
if isfile(config_path)
    try
        raw_json = fileread(config_path);
        parsed = jsondecode(raw_json);
        if isfield(parsed, 'assets')
            asset_ids = {};
            for i = 1:length(parsed.assets)
                if isfield(parsed.assets(i), 'enabled') && ~parsed.assets(i).enabled
                    continue;
                end
                asset_ids{end+1} = upper(char(parsed.assets(i).id));
            end
            if ~isempty(asset_ids)
                assets_to_optimize = asset_ids;
            end
        end
    catch
    end
end

fprintf('========================================================================\n');
fprintf('  STARTING BATCH FEATURE OPTIMIZATION FOR %d ASSETS\n', length(assets_to_optimize));
fprintf('========================================================================\n\n');

total_tic = tic;
success_count = 0;
failed_assets = {};
set(0, 'DefaultFigureVisible', 'off');

for i = 1:length(assets_to_optimize)
    a_id = assets_to_optimize{i};
    fprintf('\n>>> [%d/%d] Optimizing %s...\n', i, length(assets_to_optimize), a_id);
    try
        optimize_asset_engine(a_id);
        success_count = success_count + 1;
    catch ME
        fprintf('[ERROR] Optimization failed for %s: %s\n', a_id, ME.message);
        failed_assets{end+1} = a_id;
    end
end

fprintf('\n========================================================================\n');
fprintf('  BATCH OPTIMIZATION FINISHED in %.1f seconds!\n', toc(total_tic));
fprintf('  Successfully optimized: %d / %d assets.\n', success_count, length(assets_to_optimize));
if ~isempty(failed_assets)
    fprintf('  Failed assets: %s\n', strjoin(failed_assets, ', '));
end
fprintf('========================================================================\n');
