function run_evo_inputs_test(seed0, restarts, per_restart, which, only)
% RUN_EVO_INPUTS_TEST  Do extra inputs help the evolved strategies? Per asset, several input sets with the same seeds and the same
% number of restarts each, fair bar (mode 3). The sets, assets and data folder come from evo_inputs_plan(which):
%   'crypto' (default, 2026-11-11): BTC, ETH; base | mkt (market stress) | pos (crypto positioning) | all. Runs x_<set>_<ASSET>.
%   'stocks' (2026-11-12):          NVDA, GOOGL, SP500; base | mkt (stress one business day behind).
%   'groups' (2026-11-13):          every asset; base | ast (astral) | cal (calendar) | xm (other markets) | all. Runs g_<set>_<ASSET>.
%                                   Since 2026-12-04 also fam_base .. fam_all: the same sets with one weight per input family.
% only (optional): asset names to run in this process (to split the assets over several MATLAB processes).
% No run stops on a pass (opt.restarts), so the test years take no part in which strategies are kept: every restart's final
% leader is the best on train and validation years only. evo_inputs_score.m then scores those leaders on all three year sets.
if nargin < 2 || isempty(restarts), restarts = 12; end
if nargin < 3 || isempty(per_restart), per_restart = 40000; end
if nargin < 4 || isempty(which), which = 'crypto'; end
[sets, assets, data_dir, tag] = evo_inputs_plan(which);
if nargin >= 5 && ~isempty(only)
    if ischar(only) || isstring(only), only = cellstr(only); end
    assets = assets(ismember(upper(assets), upper(only)));
end
root = fileparts(mfilename('fullpath'));
files = dir(fullfile(root, '..', '_work', 'evo', data_dir, '*_evo.mat'));
order = erase({files.name}, '_evo.mat');
opt = struct('data_dir', data_dir, 'restarts', restarts);
if any(strcmp(sets(:, 3), 'data_fam')) && ~isfolder(fullfile(root, '..', '_work', 'evo', 'data_fam'))
    evo_build_families('data', 'data_fam');
end
for a = 1:numel(assets)
    ia = find(strcmp(order, assets{a}), 1);
    for s = 1:size(sets, 1)
        run_tag = sprintf('%s_%s_%s', tag, sets{s, 1}, assets{a});
        if isfile(fullfile(root, '..', '_work', 'evo', 'runs', [run_tag '_done.txt']))
            fprintf('[%s] already done, skipped\n', run_tag);
            continue
        end
        opt.data_dir = sets{s, 3};
        try
            % 'groups': the seed depends on the asset's place in the folder, not on this process's share of the assets, so a rerun
            % gives the same strategies; the older tests keep their own seeding (the asset's place in their list)
            if strcmp(which, 'groups'), k_seed = ia; else, k_seed = a; end
            run_evo_until(run_tag, sets{s, 2}, seed0 + 1000 * k_seed, per_restart, 99, 3, ia, opt);
            fid = fopen(fullfile(root, '..', '_work', 'evo', 'runs', [run_tag '_done.txt']), 'w'); fprintf(fid, '%s\n', datestr(now)); fclose(fid);
        catch err
            fprintf('[%s] FAILED: %s\n', run_tag, err.message);
        end
    end
end
if nargin < 5 || isempty(only)
    evo_inputs_score(which);
end
fprintf('[%s] ALL DONE\n', tag);
end
