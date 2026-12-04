function evo_asset_export(prefix)
% EVO_ASSET_EXPORT  For every per-asset run (runs/peras_<ASSET>_leaders.mat, run_evo_assets.m) that stopped on a winner: the
% winner's daily position, daily log growth and the asset's own daily return with the year-set role, to
% runs/peras_<ASSET>_daily.csv; all winners' settings and five largest input contributions to runs/peras_winners.csv.
% Input for report_evo_assets.py.
if nargin < 1 || isempty(prefix), prefix = 'peras'; end      % 'fair' = the runs with the fair bar
root = fileparts(mfilename('fullpath')); addpath(root);
work = fullfile(root, '..', '_work', 'evo'); runs = fullfile(work, 'runs');
D0 = evo_load(fullfile(work, 'data'), {});
assets = {D0.asset}; clear D0
rows = {};
for a = 1:numel(assets)
    f = fullfile(runs, [prefix '_' assets{a} '_leaders.mat']);
    if ~isfile(f), continue, end
    % each asset's own run settings: since 2026-11-13 assets may use different extra input groups (models/evo/input_groups.json)
    drop = {}; data_dir = 'data';
    cf = fullfile(runs, [prefix '_' assets{a} '_cfg.mat']);
    if isfile(cf), K = load(cf); drop = K.drop_prefixes; if isfield(K, 'data_dir'), data_dir = K.data_dir; end, end
    [D, names] = evo_load(fullfile(work, 'data'), drop);
    F = numel(names);
    S = load(f);
    if isempty(S.winner), fprintf('%s: no winner\n', D(a).asset); continue, end
    Dp = evo_prepare(D, S.cfg); d = Dp(a);
    x = S.winner;
    if strcmp(data_dir, 'data_fam')                % one weight per input family (2026-12-04): the same strategy on the inputs
        [~, fam_names] = evo_load(fullfile(work, 'data_fam'), drop);
        FM = load(fullfile(work, 'data_fam', [d.asset '_evo.mat']), 'fam_A', 'fam_c', 'fam_src_names', 'feature_names');
        x = evo_family_to_inputs(x, FM, fam_names, names);
    end
    [G, P] = evo_returns(d, x, S.cfg);
    T = table(string(d.dates), d.role, d.r, P, G, d.dd, repmat(d.fund, numel(d.r), 1), 'VariableNames', {'date', 'role', 'asset_return', 'position', 'log_growth', 'calendar_days', 'funding'});
    writetable(T, fullfile(runs, [prefix '_' d.asset '_daily.csv']));
    lev = d.lev; emax = S.cfg.Emax; feature_names = names; %#ok<NASGU>
    save(fullfile(runs, [prefix '_' d.asset '_strategy.mat']), 'x', 'feature_names', 'lev', 'emax', '-v7');   % for export_strategies.py
    [~, o] = sort(abs(x(1:F)), 'descend');
    top = strjoin(arrayfun(@(i) sprintf('%s %+.2f', names{i}, x(i)), o(1:5)', 'uni', 0), '; ');
    rows(end + 1, :) = {d.asset, d.lev * S.cfg.Emax, x(F + 1), x(F + 2), x(F + 3), x(F + 4), d.yrs(1), d.yrs(2), d.yrs(3), top}; %#ok<AGROW>
end
W = cell2table(rows, 'VariableNames', {'asset', 'max_leverage', 'bias', 'dead_band', 'gain', 'smoothing', 'yrs_train', 'yrs_validation', 'yrs_test', 'top_inputs'});
writetable(W, fullfile(runs, [prefix '_winners.csv']));
disp(W(:, 1:9));
end
