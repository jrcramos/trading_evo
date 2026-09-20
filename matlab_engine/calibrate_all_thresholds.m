% calibrate_all_thresholds.m
% Calibrates selective thresholds for all non-BTC assets to reach institutional accuracy

assets = {'BTC', 'ETH', 'NVDA', 'MSTR', 'SP500', 'GOLD', 'JPY_USD', 'GOOGL', 'BRK_B'};

fprintf('========================================================================\n');
fprintf('  CALIBRATING SELECTIVE THRESHOLDS FOR %d ASSETS\n', length(assets));
fprintf('========================================================================\n\n');

set(0, 'DefaultFigureVisible', 'off');
t_total = tic;

for i = 1:length(assets)
    a_id = assets{i};
    fprintf('\n>>> [%d/%d] Calibrating %s...\n', i, length(assets), a_id);
    try
        calibrate_asset_thresholds(a_id, 70.0);
    catch ME
        fprintf('[ERROR] Calibration failed for %s: %s\n', a_id, ME.message);
    end
end

fprintf('\n========================================================================\n');
fprintf('  ALL ASSET THRESHOLD CALIBRATIONS FINISHED in %.1f seconds!\n', toc(t_total));
fprintf('========================================================================\n');
