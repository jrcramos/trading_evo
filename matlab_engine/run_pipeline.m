% run_pipeline.m
% Master Execution Script for the KNN Analog Forecasting Engine. There are exactly two scenarios:
%
%   1 : Today's prediction (default daily run)
%       - Takes the latest data (BTC: multi-source refresh; other assets are synced by the Python side).
%       - Classifies the CURRENT volatility regime with the asset's stored, causal volatility cut-offs.
%       - Runs future_forecast_knn: 21-day forecast from the trained ensemble and the current regime's own thresholds.
%       - Runs trade_signal: the actionable Trade Card and Discord alert.
%       - If the asset has no trained model yet, it is trained first.
%
%   2 : Full reset
%       - Takes the latest data, then rebuilds the entire 63-model regime ensemble from scratch (21 models per regime):
%         * Screens all features by Information Coefficient, searches seq_len / K, selects feature subsets per regime.
%         * Fits the regime volatility cut-offs (terciles of the causal 21-bar volatility) on the training history.
%       - Calibrates the per-regime confidence / coherence thresholds and runs the causal walk-forward backtest.
%       - Re-scores the weekly and 2- to 6-bar KNN walk-forwards (data/<ASSET>_multiscale_oos.csv, _stride_oos.csv).
%       - Then runs today's prediction exactly as in Scenario 1.
%
% Usage:
%   run_pipeline          % Scenario 1
%   run_pipeline(1)       % Today's prediction
%   run_pipeline(2)       % Full reset

function run_pipeline(asset_name, scenario)
    if nargin < 1 || isempty(asset_name)
        asset_name = 'BTC';
    end
    if nargin < 2 || isempty(scenario)
        if isnumeric(asset_name)
            scenario = asset_name;
            asset_name = 'BTC';
        else
            scenario = 1;
        end
    end
    asset_name = upper(char(asset_name));

    % Share asset_name and scenario with the base workspace so downstream scripts that read
    % it via evalin('base', ...) still see the correct value.
    assignin('base', 'asset_name', asset_name);
    assignin('base', 'scenario', scenario);

    all_figs = findall(groot, 'Type', 'figure');
    if ~isempty(all_figs)
        for f_idx = 1:length(all_figs)
            if ~strcmp(all_figs(f_idx).Name, 'BTC Forecasting Dashboard')
                close(all_figs(f_idx));
            end
        end
    end
    clearvars -except scenario asset_name; clc;

    % Set all figures to invisible by default to prevent graphics rendering hangs in headless mode
    set(0, 'DefaultFigureVisible', 'off');

    % Validate flag
    if scenario ~= 1 && scenario ~= 2
        error('Invalid scenario selection. Set the flag "scenario" to 1 (today''s prediction) or 2 (full reset).');
    end

    % Initialize Parallel Thread Pool for the compute-heavy full reset
    if scenario == 2
        ensure_parpool();
    end
    % Whatever happens (success or error), never leave a pool open for the next asset.
    pool_guard = onCleanup(@close_pool); %#ok<NASGU>

tic_id = tic;

if scenario == 1
    fprintf('========================================================================\n');
    fprintf('  EXECUTING SCENARIO 1: Today''s Prediction (new data, current volatility)\n');
    fprintf('========================================================================\n');
    
    % Every asset's file, BTC included, is written by the Python data engine before MATLAB runs (BTC: Binance prices +
    % Binance/Bitfinex/Coinbase/Kraken volume, core/data_sources.py), so every BTC file holds the same series.
    fprintf('\n--- Step 1/3: Using synced market data for %s ---\n', asset_name);
    
    % Ensure calibrated model exists; if missing, train and calibrate
    model_file = fullfile('data', [asset_name '_knn_model.mat']);
    if (strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')) && ~isfile(model_file)
        model_file = 'knn_model.mat';
    end
    if ~isfile(model_file)
        fprintf('\n--- Auto-training missing model for %s ---\n', asset_name);
        run_isolated('train_knn', asset_name, 1);
        calibrate_asset_thresholds(asset_name);
    end
    
    fprintf('\n--- Step 2/3: Generating live 21-day future forecast ---\n');
    run_isolated('future_forecast_knn', asset_name, 1);
    
    fprintf('\n--- Step 3/3: Generating Trade Signal Card ---\n');
    run_isolated('trade_signal', asset_name, 1);
    
    fprintf('\n========================================================================\n');
    fprintf('  SCENARIO 1 COMPLETED SUCCESSFULLY in %.1f seconds!\n', toc(tic_id));
    fprintf('  Live forecast saved to future_forecast.png\n');
    fprintf('  Trade signal appended to data/trade_journal.txt\n');
    fprintf('  Trade signal and forecast picture sent to Discord channel\n');
    fprintf('========================================================================\n');
    
else % Scenario 2: full reset
    fprintf('========================================================================\n');
    fprintf('  EXECUTING SCENARIO 2: Full Reset (rebuild, recalibrate, backtest, predict)\n');
    fprintf('========================================================================\n');
    
    % BTC included: the Python data engine wrote the file (see Scenario 1 above).
    fprintf('\n--- Step 1/6: Using synced market data for %s ---\n', asset_name);
    
    fprintf('\n--- Step 2/6: Rebuilding entire 63-model ensemble from scratch ---\n');
    rebuild_ensemble([], [], [], asset_name);
    
    fprintf('\n--- Step 3/6: Compiling memory banks with new champion configurations ---\n');
    run_isolated('train_knn', asset_name, 2);
    
    fprintf('\n--- Step 4/6: Calibrating 5-Pillar Selective Thresholds & Backtesting ---\n');
    calibrate_asset_thresholds(asset_name, 72.0);

    % Evidence for the weekly and 2- to 6-bar KNNs (information only), no parallel pool: weekly 10 s to 2.5 min per asset;
    % the stride file only gains the days added since it was written (a full rebuild takes up to ~8 min, SP500).
    try
        multiscale_walkforward(asset_name);
        stride_walkforward(asset_name, true, [], true);
    catch ME_ms
        fprintf('[Timescale KNN walk-forward] Notice: %s\n', ME_ms.message);
    end

    % Per-asset tuned gates (core/gate_tuner.py) from the walk-forward files written above, BEFORE the card, so this run's
    % card already uses the new tuning (the Python research refresh afterwards re-tunes from the same files: same result).
    try
        [st_gt, out_gt] = system(sprintf('cd .. && python -m scripts.research.refresh_honest_wf_and_backtests %s && python -m core.gate_tuner %s', asset_name, asset_name));
        gt_lines = strsplit(strtrim(out_gt), newline);
        if st_gt == 0
            fprintf('[Tuned gates] %s\n', strtrim(gt_lines{end}));
        else
            fprintf('[Tuned gates] Notice: tuning failed, the card uses the previous tuning (%s)\n', strtrim(gt_lines{end}));
        end
    catch ME_gt
        fprintf('[Tuned gates] Notice: %s\n', ME_gt.message);
    end

    fprintf('\n--- Step 5/6: Generating live 21-day future forecast ---\n');
    run_isolated('future_forecast_knn', asset_name, 2);
    
    fprintf('\n--- Step 6/6: Generating Trade Signal Card ---\n');
    run_isolated('trade_signal', asset_name, 2);
    
    fprintf('\n========================================================================\n');
    fprintf('  SCENARIO 2 COMPLETED SUCCESSFULLY in %.1f seconds!\n', toc(tic_id));
    fprintf('  Entire model pool rebuilt from scratch with multi-source volume.\n');
    fprintf('  Backtest verified and live forecast saved to future_forecast.png\n');
    fprintf('  Trade signal appended to data/trade_journal.txt\n');
    fprintf('  Trade signal and forecast picture sent to Discord channel\n');
    fprintf('========================================================================\n');
end

% Ensure all figures remain off and are cleanly closed before exit to prevent batch execution hangs
all_figs = findall(groot, 'Type', 'figure');
if ~isempty(all_figs)
    close(all_figs);
end

end

% =========================================================================
% Helper: Run a script in its own isolated workspace so that clearvars
% inside the sub-script does not destroy our pipeline variables.
% =========================================================================
function run_isolated(script_name, a_name, sc_num)
    if nargin >= 2 && ~isempty(a_name)
        asset_name = a_name; %#ok<NASGU>
        assignin('base', 'asset_name', a_name);
    end
    if nargin >= 3 && ~isempty(sc_num)
        scenario = sc_num; %#ok<NASGU>
        assignin('base', 'scenario', sc_num);
    end
    eval(script_name);
end

% =========================================================================
% Helper: Auto-initialize lightweight Parallel Thread Pool for 8-core speed
% =========================================================================
function ensure_parpool()
    try
        fprintf('\n--- Initializing Parallel Thread Pool (6 workers, shared memory) ---\n');
        open_pool6();
    catch ME
        fprintf('Parallel pool notice: %s (falling back to serial execution)\n', ME.message);
    end
end
