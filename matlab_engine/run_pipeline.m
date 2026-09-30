% run_pipeline.m
% Master Execution Script for BTC KNN Analog Forecasting Engine
% Set the scenario flag below to execute Scenario 1, Scenario 2, or Scenario 3 end-to-end.
%
% Options:
%   1 : Scenario 1 (Daily Price Update & Forecasting + Trade Signal)
%       - Runs get_historical_data to fetch/consolidate multi-source data (Binance, Coinbase, Bitfinex, Kraken).
%       - Runs train_knn to update memory banks with latest consolidated volume and prices.
%       - Runs phase10_grid_search_thresholds to re-align 3D selective thresholds.
%       - Runs future_forecast_knn to generate the live 21-day forecast chart.
%       - Runs trade_signal to output the actionable Trade Card and Discord alert.
%
%   2 : Scenario 2 (Full Ensemble Refinement & Backtesting + Trade Signal)
%       - Runs get_historical_data to fetch/consolidate multi-source data.
%       - Runs train_knn (which auto-refines features across candidate pool).
%       - Runs phase10_grid_search_thresholds to optimize 3D selective thresholds.
%       - Runs backtest_knn to causally verify out-of-sample accuracy and performance.
%       - Runs future_forecast_knn to generate the live 21-day forecast.
%       - Runs trade_signal to output the actionable Trade Card and Discord alert.
%
%   3 : Scenario 3 (Full Rebuild from Scratch & Optimization)
%       - Runs get_historical_data to ensure latest multi-source data is complete.
%       - Rebuilds the entire 63-model regime ensemble from scratch (21 models per regime):
%         * Screens all 196 features (Price + Consolidated Volume) by Information Coefficient (IC).
%         * Searches optimal architectures (seq_len in [14, 28, 32, 35], K in [3, 4, 6, 8, 10, 12]).
%         * Greedily selects top feature subsets per regime using causal BLAS evaluation.
%       - Runs phase10_grid_search_thresholds to optimize 3D selective thresholds.
%       - Runs backtest_knn to verify causal out-of-sample performance.
%       - Runs future_forecast_knn to generate the live 21-day forecast.
%       - Runs trade_signal to output the actionable Trade Card and Discord alert.
%
% Usage:
%   run_pipeline          % Scenario 1 (default daily run)
%   run_pipeline(1)       % Scenario 1: Daily Price & Multi-Source Volume Update + 21-Day Forecast
%   run_pipeline(2)       % Scenario 2: Ensemble Refinement & Backtesting + 21-Day Forecast
%   run_pipeline(3)       % Scenario 3: Full Rebuild from Scratch (Parameter & Feature Search) + Backtest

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
    if scenario ~= 1 && scenario ~= 2 && scenario ~= 3
        error('Invalid scenario selection. Set the flag "scenario" to 1, 2, or 3.');
    end

    % Initialize Parallel Thread Pool for compute-heavy scenarios
    if scenario >= 2
        ensure_parpool();
    end
    % Whatever happens (success or error), never leave a pool open for the next asset.
    pool_guard = onCleanup(@close_pool); %#ok<NASGU>

tic_id = tic;

if scenario == 1
    fprintf('========================================================================\n');
    fprintf('  EXECUTING SCENARIO 1: Daily Multi-Source Update & 21-Day Forecasting\n');
    fprintf('========================================================================\n');
    
    if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
        fprintf('\n--- Step 1/3: Updating multi-source data (Binance, Coinbase, Bitfinex, Kraken) ---\n');
        run_isolated('get_historical_data', asset_name, 1);
    else
        fprintf('\n--- Step 1/3: Using synced market data for %s ---\n', asset_name);
    end
    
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
    
elseif scenario == 2
    fprintf('========================================================================\n');
    fprintf('  EXECUTING SCENARIO 2: Full Ensemble Refinement & Backtesting\n');
    fprintf('========================================================================\n');
    
    if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
        fprintf('\n--- Step 1/5: Updating multi-source data (Binance, Coinbase, Bitfinex, Kraken) ---\n');
        run_isolated('get_historical_data', asset_name, 2);
    else
        fprintf('\n--- Step 1/5: Using synced market data for %s ---\n', asset_name);
    end
        
    fprintf('\n--- Step 2/5: Auto-refining features and assembling ensemble models ---\n');
    run_isolated('train_knn', asset_name, 2);
    
    fprintf('\n--- Step 3/5: Calibrating 5-Pillar Selective Thresholds & Backtesting ---\n');
    calibrate_asset_thresholds(asset_name, 72.0);
    
    fprintf('\n--- Step 4/5: Generating live 21-day future forecast ---\n');
    run_isolated('future_forecast_knn', asset_name, 2);
    
    fprintf('\n--- Step 5/5: Generating Trade Signal Card ---\n');
    run_isolated('trade_signal', asset_name, 2);
    
    fprintf('\n========================================================================\n');
    fprintf('  SCENARIO 2 COMPLETED SUCCESSFULLY in %.1f seconds!\n', toc(tic_id));
    fprintf('  Backtest verified and live forecast saved to future_forecast.png\n');
    fprintf('  Trade signal appended to data/trade_journal.txt\n');
    fprintf('  Trade signal and forecast picture sent to Discord channel\n');
    fprintf('========================================================================\n');

else % Scenario 3
    fprintf('========================================================================\n');
    fprintf('  EXECUTING SCENARIO 3: Full Rebuild from Scratch & Optimization\n');
    fprintf('========================================================================\n');
    
    if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
        fprintf('\n--- Step 1/6: Updating multi-source data (Binance, Coinbase, Bitfinex, Kraken) ---\n');
        run_isolated('get_historical_data', asset_name, 3);
    else
        fprintf('\n--- Step 1/6: Using synced market data for %s ---\n', asset_name);
    end
    
    fprintf('\n--- Step 2/6: Rebuilding entire 63-model ensemble from scratch ---\n');
    rebuild_ensemble([], [], [], asset_name);
    
    fprintf('\n--- Step 3/6: Compiling memory banks with new champion configurations ---\n');
    run_isolated('train_knn', asset_name, 3);
    
    fprintf('\n--- Step 4/6: Calibrating 5-Pillar Selective Thresholds & Backtesting ---\n');
    calibrate_asset_thresholds(asset_name, 72.0);
    
    fprintf('\n--- Step 5/6: Generating live 21-day future forecast ---\n');
    run_isolated('future_forecast_knn', asset_name, 3);
    
    fprintf('\n--- Step 6/6: Generating Trade Signal Card ---\n');
    run_isolated('trade_signal', asset_name, 3);
    
    fprintf('\n========================================================================\n');
    fprintf('  SCENARIO 3 COMPLETED SUCCESSFULLY in %.1f seconds!\n', toc(tic_id));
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
