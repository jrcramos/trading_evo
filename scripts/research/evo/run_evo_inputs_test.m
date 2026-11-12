function run_evo_inputs_test(seed0, restarts, per_restart, which)
% RUN_EVO_INPUTS_TEST  Do extra inputs help the evolved strategies? (2026-11-11, user picked: crypto positioning and market-wide
% stress.) Per asset, several input sets with the same seeds and the same number of restarts each, fair bar (mode 3):
%   which = 'crypto' (default): BTC, ETH from _work/evo/data_x; base = the app's 230 inputs | mkt = + market stress (mkt_*) |
%                               pos = + crypto positioning (pos_*) | all = + both. Runs x_<set>_<ASSET>.
%   which = 'stocks':           NVDA, GOOGL, SP500 from _work/evo/data_xs; base | mkt (stress one business day behind).
% No run stops on a pass (opt.restarts), so the test years take no part in which strategies are kept: every restart's final
% leader is the best on train and validation years only. evo_inputs_score.m then scores those leaders on all three year sets.
if nargin < 2 || isempty(restarts), restarts = 12; end
if nargin < 3 || isempty(per_restart), per_restart = 40000; end
if nargin < 4 || isempty(which), which = 'crypto'; end
[sets, assets, data_dir] = evo_inputs_plan(which);
root = fileparts(mfilename('fullpath'));
files = dir(fullfile(root, '..', '_work', 'evo', data_dir, '*_evo.mat'));
order = erase({files.name}, '_evo.mat');
opt = struct('data_dir', data_dir, 'restarts', restarts);
for a = 1:numel(assets)
    ia = find(strcmp(order, assets{a}), 1);
    for s = 1:size(sets, 1)
        tag = sprintf('x_%s_%s', sets{s, 1}, assets{a});
        try
            run_evo_until(tag, sets{s, 2}, seed0 + 1000 * a, per_restart, 99, 3, ia, opt);
        catch err
            fprintf('[%s] FAILED: %s\n', tag, err.message);
        end
    end
end
evo_inputs_score(which);
fprintf('[x] ALL DONE\n');
end
