function [sets, assets, data_dir, tag] = evo_inputs_plan(which)
% EVO_INPUTS_PLAN  Input sets (name, feature prefixes left out), assets, dataset folder and run-tag prefix of run_evo_inputs_test.m.
%   'crypto' / 'stocks': the 2026-11-11/12 tests of market stress (mkt_) and crypto positioning (pos_), runs x_<set>_<ASSET>.
%   'groups' (2026-11-13): the extra groups of core/evo_extra_inputs.py on EVERY asset of the standard dataset folder 'data'
%            (prep_evo_data.py builds them into every dataset): base = the 230 price / Fibonacci inputs | ast = + astral |
%            cal = + calendar | xm = + other markets | all = + the three. Runs g_<set>_<ASSET>.
%            Since 2026-12-04 each set also runs with one weight per input FAMILY (fam_base .. fam_all, dataset folder 'data_fam',
%            evo_families.m), so every asset tests both kinds of strategy.
% sets: one row per set {name, prefixes left out, dataset folder}.
tag = 'x';
if strcmp(which, 'stocks')
    sets = {'base', {'knn_', 'mkt_'}; 'mkt', {'knn_'}};
    assets = {'NVDA', 'GOOGL', 'SP500'};
    data_dir = 'data_xs';
elseif strcmp(which, 'groups')
    sets = {'base', {'knn_', 'ast_', 'cal_', 'xm_'}; 'ast', {'knn_', 'cal_', 'xm_'}; 'cal', {'knn_', 'ast_', 'xm_'}; ...
            'xm', {'knn_', 'ast_', 'cal_'}; 'all', {'knn_'}};
    sets = [[sets, repmat({'data'}, 5, 1)]; [strcat('fam_', sets(:, 1)), sets(:, 2), repmat({'data_fam'}, 5, 1)]];
    root = fileparts(mfilename('fullpath'));
    files = dir(fullfile(root, '..', '_work', 'evo', 'data', '*_evo.mat'));
    assets = erase({files.name}, '_evo.mat');
    data_dir = 'data';
    tag = 'g';
else
    sets = {'base', {'knn_', 'mkt_', 'pos_'}; 'mkt', {'knn_', 'pos_'}; 'pos', {'knn_', 'mkt_'}; 'all', {'knn_'}};
    assets = {'BTC', 'ETH'};
    data_dir = 'data_x';
end
if size(sets, 2) == 2, sets(:, 3) = {data_dir}; end
end
