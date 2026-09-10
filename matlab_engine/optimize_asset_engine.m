function optimize_asset_engine(asset_name)
% =========================================================================
% optimize_asset_engine.m
% End-to-End Asset Feature Optimization & Precision Calibration
%
% Executes the complete institutional calibration pipeline for any asset:
% 1. Dynamically screens ~196 scale-invariant features via Spearman IC strictly on train partition.
% 2. Filters collinearity (|r| < 0.82) to assemble non-redundant, asset-tailored feature pools.
% 3. Automatically handles non-crypto / zero-volume assets (Forex, Indices).
% 4. Dynamically establishes EWMA volatility regimes for the asset.
% 5. Rebuilds 63 champion models (21 per regime) across [14, 21, 28, 32, 35] lookbacks and K.
% 6. Compiles memory banks and stores data/{asset}_knn_model.mat.
% 7. Optimizes 3D selective thresholds (T1, T2, T3) to smash >=75%-85%+ active accuracy.
% 8. Runs causal walk-forward out-of-sample backtest and exports data/{asset}_backtest.json.
% 9. Computes live 21-day forecast & generates trade card.
% =========================================================================

if nargin < 1 || isempty(asset_name)
    try
        asset_name = evalin('base', 'asset_name');
    catch
        asset_name = 'BTC';
    end
end
asset_name = upper(char(asset_name));

fprintf('\n========================================================================\n');
fprintf('  STARTING DEEP FEATURE OPTIMIZATION & CALIBRATION: %s\n', asset_name);
fprintf('========================================================================\n');

% Delegate to master run_pipeline with Scenario 3 (Full Rebuild & Calibration)
run_pipeline(asset_name, 3);

fprintf('========================================================================\n');
fprintf('  COMPLETED OPTIMIZATION & CALIBRATION FOR: %s\n', asset_name);
fprintf('========================================================================\n\n');

end
