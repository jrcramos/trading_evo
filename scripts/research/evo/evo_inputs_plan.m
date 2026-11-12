function [sets, assets, data_dir] = evo_inputs_plan(which)
% EVO_INPUTS_PLAN  Input sets (name, feature prefixes left out), assets and dataset folder of run_evo_inputs_test.m.
if strcmp(which, 'stocks')
    sets = {'base', {'knn_', 'mkt_'}; 'mkt', {'knn_'}};
    assets = {'NVDA', 'GOOGL', 'SP500'};
    data_dir = 'data_xs';
else
    sets = {'base', {'knn_', 'mkt_', 'pos_'}; 'mkt', {'knn_', 'pos_'}; 'pos', {'knn_', 'mkt_'}; 'all', {'knn_'}};
    assets = {'BTC', 'ETH'};
    data_dir = 'data_x';
end
end
