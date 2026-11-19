function run_evo_warm(donor, target, halves, restarts, seed0)
% RUN_EVO_WARM  Evolve the target asset's strategy STARTING FROM the donor asset's app strategy (2026-11-19, user: "ETH evolutionary
% strategy starts with the one found for BTC and then optimizes from there"). Fitness, data and fair bar are the target's own
% (run_evo_until mode 3, base 230 inputs = the donor's live inputs); only the start genome and the box change:
%   x0  = the donor's genome from models/evo/<DONOR>.json (weights mapped by input name onto the target's inputs)
%   box = x0 +- half x (full range / 2) for every gene, clipped to the full box (REvo seeds uniformly inside the box, so this is
%         what keeps the start). One run per half width in halves; half = 1 is the full box (the start is then lost at once).
% Fixed restarts, no stop on a pass: every restart's final leader is the best on the target's train + validation years only.
% CAVEAT: the donor strategy was fitted on the donor's own years, which can include the target's validation / test years.
% Writes runs/warm_<DONOR>_<TARGET>_h<half>_leaders.* and runs/warm_<DONOR>_<TARGET>_scores.csv (donor as is, every restart's
% final leader, and the average position of the leaders that pass train and validation, all scored with evo_fair_scores_pos).
if nargin < 1 || isempty(donor), donor = 'BTC'; end
if nargin < 2 || isempty(target), target = 'ETH'; end
if nargin < 3 || isempty(halves), halves = [0.1 0.25 0.5]; end
if nargin < 4 || isempty(restarts), restarts = 12; end
if nargin < 5 || isempty(seed0), seed0 = 26111; end          % the seed of the 2026-11-13 groups test (same seeds as g_base_<TARGET>)
root = fileparts(mfilename('fullpath')); addpath(root);
work = fullfile(root, '..', '_work', 'evo');
drop = {'knn_', 'ast_', 'cal_', 'xm_'};                        % base set: the inputs of the donor's live strategy
[D, names] = evo_load(fullfile(work, 'data'), drop);
ia = find(strcmp({D.asset}, target), 1);
if isempty(ia), error('run_evo_warm: no dataset for %s', target); end
J = jsondecode(fileread(fullfile(root, '..', '..', '..', 'models', 'evo', [donor '.json'])));
if isfield(J, 'members'), error('run_evo_warm: %s strategy is an average of members, not one genome', donor); end
F = numel(names);
[found, at] = ismember(names(:), J.feature_names(:));
fprintf('[warm] %s -> %s: %d of %d target inputs found in the donor strategy\n', donor, target, nnz(found), F);
w = zeros(F, 1); w(found) = J.w(at(found));
x0 = [w; J.bias; J.dead_band; J.gain; J.smoothing];
lb0 = [-ones(F, 1); -1; 0; 0; 0];
ub0 = [ones(F, 1); 1; 2; 4; 0.97];
x0 = min(max(x0, lb0), ub0);
pre = sprintf('warm_%s_%s', donor, target);
runs = {};
for h = halves
    tag = sprintf('%s_h%03d', pre, round(100 * h));
    half = h * (ub0 - lb0) / 2;
    opt = struct('data_dir', 'data', 'restarts', restarts, 'x0', x0, 'lb', max(lb0, x0 - half), 'ub', min(ub0, x0 + half));
    run_evo_until(tag, drop, seed0 + 1000 * ia, 40000, 99, 3, ia, opt);
    runs{end + 1} = tag; %#ok<AGROW>
end
% ---- scores ----
S0 = load(fullfile(work, 'runs', [runs{1} '_leaders.mat']));
cfg = S0.cfg;
Dp = evo_prepare(D, cfg); d = Dp(ia);
p = @(v) 100 * (exp(v) - 1);
rows = {};
add = @(rows, name, run, k, P) [rows; score_row(d, cfg, P, name, run, k, p)];
[~, P0] = evo_returns(d, x0, cfg);
rows = add(rows, 'donor as is', '-', 0, P0);
for r = 1:numel(runs)
    S = load(fullfile(work, 'runs', [runs{r} '_leaders.mat']));
    Pm = [];
    for k = unique(S.T.restart)'
        j = find(S.T.restart == k, 1, 'last');
        [~, P] = evo_returns(d, S.X(:, j), cfg);
        rows = add(rows, 'restart leader', runs{r}, k, P);
        sc = evo_fair_scores_pos(d, P, cfg);
        if sc(1) > 0 && sc(2) > 0, Pm = [Pm, P]; end %#ok<AGROW>
    end
    if size(Pm, 2) >= 1, rows = add(rows, sprintf('avg of %d passing train+val', size(Pm, 2)), runs{r}, 0, mean(Pm, 2)); end
end
T = cell2table(rows, 'VariableNames', {'candidate', 'run', 'restart', 'score_train', 'score_validation', 'score_test', ...
    'growth_train', 'growth_validation', 'growth_test', 'drawdown_train', 'drawdown_validation', 'drawdown_test', ...
    'deeper_fall_test', 'passes_fair_bar', 'moved_from_donor'});
writetable(T, fullfile(work, 'runs', [pre '_scores.csv']));
fprintf('[warm] DONE: runs/%s_scores.csv\n', pre);
    function row = score_row(d, cfg, P, name, run, k, p)
        [sc, g, pen, dd] = evo_fair_scores_pos(d, P, cfg);
        ok = all(sc > 0) && all(pen <= cfg.dd_tol);
        mv = NaN;
        if ~strcmp(run, '-') && k > 0
            Sx = load(fullfile(work, 'runs', [run '_leaders.mat']), 'T', 'X');
            jj = find(Sx.T.restart == k, 1, 'last');
            mv = mean(abs(Sx.X(1:F, jj) - x0(1:F)));
        end
        row = {name, run, k, sc(1), sc(2), sc(3), p(g(1)), p(g(2)), p(g(3)), p(-abs(dd(1))), p(-abs(dd(2))), p(-abs(dd(3))), pen(3), ok, mv};
    end
end
