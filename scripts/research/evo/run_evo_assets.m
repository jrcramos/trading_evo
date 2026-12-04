function run_evo_assets(seed0, per_restart, hours_each, mode, prefix, drop_prefixes, only, data_dir)
% RUN_EVO_ASSETS  One strategy PER ASSET (2026-11-10, user: "us10y yield be wildly different than btc"): for each asset in turn,
% run_evo_until on that asset alone with the harder bar (fit_val 2): fitness = the worse of train and validation growth minus the
% asset's own 1x spot hold, minus 0.03 log a year; the asset's run stops when a leader beats its own hold by that margin on
% train, validation AND test, or after hours_each. Leaders of asset X are in runs/peras_X_leaders.csv / .mat.
if nargin < 2 || isempty(per_restart), per_restart = 40000; end
if nargin < 3 || isempty(hours_each), hours_each = 1.5; end
if nargin < 4 || isempty(mode), mode = 2; end                 % 3 = the fair bar (evo_fair_scores.m)
if nargin < 5 || isempty(prefix), prefix = 'peras'; end
if nargin < 6, drop_prefixes = {}; end                        % {'knn_'} = strategies that need no KNN reading (app module)
root = fileparts(mfilename('fullpath')); addpath(root);
work = fullfile(root, '..', '_work', 'evo');
D = evo_load(fullfile(work, 'data'), {});
names = {D.asset}; clear D
if nargin < 7 || isempty(only), only = 1:numel(names); end     % asset indices of this process (to split the assets over two)
if ischar(only) || isstring(only), only = cellstr(only); end
if iscell(only)                                              % asset names instead of indices (train_assets.py)
    [found, idx] = ismember(upper(only), upper(names));
    if ~all(found), error('run_evo_assets: no data file for %s', strjoin(only(~found), ', ')); end
    only = idx(:)';
end
if nargin < 8 || isempty(data_dir), data_dir = 'data'; end      % 'data_fam': one weight per input family (evo_families.m)
for a = only
    try
        run_evo_until([prefix '_' names{a}], drop_prefixes, seed0 + 1000 * a, per_restart, hours_each, mode, a, struct('data_dir', data_dir));
    catch err
        fprintf('[%s_%s] FAILED: %s\n', prefix, names{a}, err.message);
    end
end
fprintf('[%s] ALL ASSETS DONE\n', prefix);
end
