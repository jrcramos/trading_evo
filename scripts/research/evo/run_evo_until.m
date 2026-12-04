function run_evo_until(tag, drop_prefixes, seed0, per_restart, max_hours, fit_val, assets, opt)
% RUN_EVO_UNTIL  Open-ended evolution (2026-11-09, user: "training never stops, not until it beats buy and hold"): restart after
% restart of REvo, each from the measured contributions of every input (evo_start.m) with a new seed, until one train leader
% beats 1x spot buy-and-hold on train, validation and test years (evo_objective_watch.m), or max_hours have passed.
% The fitness only ever sees train years. Leverage follows the asset's risk (evo_prepare.m: 2x for crypto up to 10x for the
% calmest), bad price prints are pulled back.
% Every train leader of every restart is written to runs/<tag>_leaders.csv (restart, evals, train, validation, test as average
% annualised log growth over the assets, worst gap to hold over the three) for picking by hand; genomes in runs/<tag>_leaders.mat.
if nargin < 4 || isempty(per_restart), per_restart = 40000; end
if nargin < 5 || isempty(max_hours), max_hours = 10; end
if nargin < 6 || isempty(fit_val), fit_val = false; end      % true: validation years enter the fitness (evo_objective_watch.m)
% opt (2026-11-11, comparisons of input sets): .data_dir = folder under _work/evo with the datasets (default 'data');
% .restarts = run exactly this many restarts and never stop on a pass, so the test years play no part in what is kept.
if nargin < 8 || isempty(opt), opt = struct(); end
if ~isfield(opt, 'data_dir'), opt.data_dir = 'data'; end
if ~isfield(opt, 'restarts'), opt.restarts = 0; end
% .x0 / .lb / .ub (2026-11-19, warm start from another asset's strategy, run_evo_warm.m): start genome and a narrowed box. REvo
% seeds its population uniformly over the box, so a start point only survives generation 1 when the box is narrow around it.
global EVO_WATCH
root = fileparts(mfilename('fullpath'));
addpath(root); addpath(fullfile(root, 'revo'));
work = fullfile(root, '..', '_work', 'evo');
[D, names] = evo_load(fullfile(work, opt.data_dir), drop_prefixes);
F = numel(names);
cfg = struct('Emax', 4, 'cost', 0.0008, 'liq', 0.95, 'lambda', 0, 'long_only', false, 'start', 'measured', ...
    'risk_lev', true, 'lev_min', 2, 'lev_max', 10, 'clean_prints', true);
D = evo_prepare(D, cfg);
if nargin >= 7 && ~isempty(assets), D = D(assets); end           % per-asset runs (2026-11-10): leverage is set before the cut
x0 = evo_start(D, cfg, 21);
cfg.fit_val = fit_val > 0;
cfg.hard = fit_val == 2; cfg.fair = fit_val == 3; cfg.dd_cost = 0.25; cfg.dd_tol = 0.05;   % 3 = fair bar (evo_fair_scores.m)
 cfg.no_stop = opt.restarts > 0;
 cfg.margin = 0.03; cfg.min_assets = ceil(9 / 14 * numel(D));   % fit_val 2 = the harder bar (evo_objective_watch.m)
data_dir = opt.data_dir;                                        % 'data_fam' = one weight per input family
save(fullfile(work, 'runs', [tag '_cfg.mat']), 'cfg', 'drop_prefixes', 'x0', 'data_dir');
lb = [-ones(F, 1); -1; 0; 0; 0];
ub = [ones(F, 1); 1; 2; 4; 0.97];
if isfield(opt, 'x0') && ~isempty(opt.x0), x0 = opt.x0(:); end
if isfield(opt, 'lb') && ~isempty(opt.lb), lb = opt.lb(:); end
if isfield(opt, 'ub') && ~isempty(opt.ub), ub = opt.ub(:); end
hold = [evo_hold(D, 1), evo_hold(D, 2), evo_hold(D, 3)];
hold_a = zeros(3, numel(D));
for a = 1:numel(D), for r = 1:3, hold_a(r, a) = evo_hold(D(a), r); end, end
EVO_WATCH = struct('hold_a', hold_a, 'best_f', inf, 'evals', 0, 'restart', 0, 'hold', hold, 'L', zeros(0, 9), 'X', zeros(F + 4, 0), 'winner', []);
p = @(v) 100 * (exp(v) - 1);
fprintf('[%s] %d inputs | spot hold: train %+.1f val %+.1f test %+.1f | leverage: %s\n', tag, F, p(hold), ...
    strjoin(arrayfun(@(d) sprintf('%s %.1fx', d.asset, d.lev * cfg.Emax), D(:)', 'uni', 0), ', '));
t0 = tic; k = 0;
while (opt.restarts > 0 && k < opt.restarts) || (opt.restarts == 0 && isempty(EVO_WATCH.winner) && toc(t0) < max_hours * 3600)
    k = k + 1;
    EVO_WATCH.restart = k; EVO_WATCH.best_f = inf; EVO_WATCH.evals = 0;
    opts = struct('maxevals', per_restart, 'seed', seed0 + k, 'display', 0, 'phase_np', 4, 'target_f', -1e5);
    REvo(@evo_objective_watch, [], x0, lb, ub, opts, D, cfg);
    L = EVO_WATCH.L; r = L(L(:, 1) == k, :);
    [~, i] = max(r(:, 6));
    [~, ia] = max(L(:, 6));
    fprintf('[%s] assets beating hold at the restart end: train %d val %d test %d\n', tag, r(end, 7:9));
    fprintf('[%s] restart %d (%.1f h) | %d leaders | end: train %+.1f val %+.1f test %+.1f | closest to hold: train %+.1f val %+.1f test %+.1f | best of all restarts: restart %d, train %+.1f val %+.1f test %+.1f\n', ...
        tag, k, toc(t0) / 3600, size(r, 1), p(r(end, 3:5)), p(r(i, 3:5)), L(ia, 1), p(L(ia, 3:5)));
    T = array2table(L, 'VariableNames', {'restart', 'evals', 'train', 'validation', 'test', 'worst_gap_vs_hold', 'assets_beat_train', 'assets_beat_validation', 'assets_beat_test'});
    T.hold_train = repmat(hold(1), height(T), 1);
    T.hold_validation = repmat(hold(2), height(T), 1);
    T.hold_test = repmat(hold(3), height(T), 1);
    writetable(T, fullfile(work, 'runs', [tag '_leaders.csv']));
    X = EVO_WATCH.X; winner = EVO_WATCH.winner; %#ok<NASGU>
    save(fullfile(work, 'runs', [tag '_leaders.mat']), 'T', 'X', 'names', 'cfg', 'winner');
end
if opt.restarts > 0
    fprintf('[%s] %d restarts done (fixed number, no stop on a pass)\n', tag, k);
elseif isempty(EVO_WATCH.winner)
    fprintf('[%s] STOPPED by the %.0f h limit after %d restarts: no leader beat spot hold on all three year sets\n', tag, max_hours, k);
else
    s = EVO_WATCH.L(end, 3:5);
    fprintf('[%s] BEATS SPOT HOLD on train, validation and test: restart %d | train %+.1f val %+.1f test %+.1f\n', tag, k, p(s));
end
end
