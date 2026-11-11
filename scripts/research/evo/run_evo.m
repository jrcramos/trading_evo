function R = run_evo(tag, drop_prefixes, lambda, maxevals, seed, emax, extra)
% RUN_EVO  Evolve the strategy genome with REvo (the copy in revo/) on TRAIN years, then early-stop on VALIDATION:
% every improvement of the best point REvo recorded (info.hist_pos) is scored on the validation years and the best one is kept.
% Test years are only scored for the report. Saves scripts/research/_work/evo/runs/<tag>.mat.
%   tag            run name
%   drop_prefixes  feature-name prefixes left out, e.g. {} (all inputs) or {'knn_'} (no KNN readings)
%   lambda         weight penalty (mean |w|)
%   maxevals       REvo budget
%   seed           rng seed
%   emax           largest position as a multiple of the account (default 4 = the user's 4x)
%   extra          optional struct merged into the config, e.g. struct('gate', 0.25, 'per_input', 0.005, 'norm_active', true):
%                  input selection with a cost per input used (2026-11-09)
% Every generation's best is scored on train / validation / test afterwards (evo_snapshots(tag, drop_prefixes, 1)).
if nargin < 6 || isempty(emax), emax = 4; end
if nargin < 7, extra = struct(); end
root = fileparts(mfilename('fullpath'));
addpath(root);
addpath(fullfile(root, 'revo'));
work = fullfile(root, '..', '_work', 'evo');
[D, names] = evo_load(fullfile(work, 'data'), drop_prefixes);
F = numel(names);
cfg = struct('Emax', emax, 'cost', 0.0008, 'liq', 0.95, 'lambda', lambda, 'long_only', false);
for fn = fieldnames(extra)'
    cfg.(fn{1}) = extra.(fn{1});
end
if ~isfolder(fullfile(work, 'runs')), mkdir(fullfile(work, 'runs')); end
lb = [-ones(F, 1); -1; 0; 0; 0];
ub = [ones(F, 1); 1; 2; 4; 0.97];
x0 = [zeros(F, 1); 0.25; 0; 4; 0];          % start = 1x buy-and-hold (s = 0.25, p = 4 * 0.25 = 1 every day)
if isfield(cfg, 'start') && strcmp(cfg.start, 'measured')
    % 2026-11-09 (user: the contribution of each input, not which inputs): every input starts with its measured train-year
    % contribution (evo_start.m), so generation 1 already uses all of them. cfg.prior > 0 adds prior * mean|w - w0| to the
    % fitness: a contribution moves away from its measured value only when the train years pay for it.
    x0 = evo_start(D, cfg, 21);
    cfg.w0 = x0(1:F);
end
save(fullfile(work, 'runs', [tag '_cfg.mat']), 'cfg', 'drop_prefixes', 'x0');    % so evo_snapshots scores with the same rules
opts = struct('maxevals', maxevals, 'seed', seed, 'display', 20, 'phase_np', 4, ...
    'checkpoint_file', fullfile(work, 'runs', [tag '_checkpoint.mat']));
if ~isfolder(fullfile(work, 'runs')), mkdir(fullfile(work, 'runs')); end
t0 = tic;
[best_x, fmin, info] = REvo(@evo_objective, [], x0, lb, ub, opts, D, cfg);
H = info.hist_pos;
if size(H, 1) ~= numel(x0), H = H'; end
H = [x0, H, best_x(:)];
val = evo_role_mean(D, H, cfg, 2);
trn = evo_role_mean(D, H, cfg, 1);
[~, iv] = max(val);
x_val = H(:, iv);
R = struct();
R.tag = tag; R.drop_prefixes = {drop_prefixes}; R.lambda = lambda; R.maxevals = maxevals; R.seed = seed; R.emax = emax;
R.names = names; R.cfg = cfg; R.fmin = fmin; R.best_x = best_x; R.x_val = x_val; R.pick_index = iv;
R.hist_train = trn; R.hist_val = val; R.hist_evals = info.trace_evals; R.trace_fmin = info.trace_fmin;
R.picked = struct('train', trn(iv), 'validation', val(iv), 'test', evo_role_mean(D, x_val, cfg, 3));
R.final = struct('train', trn(end), 'validation', val(end), 'test', evo_role_mean(D, best_x(:), cfg, 3));
R.hold = struct('train', evo_hold(D, 1), 'validation', evo_hold(D, 2), 'test', evo_hold(D, 3));                  % spot, the benchmark
R.hold_perp = struct('train', trn(1), 'validation', val(1), 'test', evo_role_mean(D, x0, cfg, 3));               % the 1x perp start point
R.table_picked = evo_score(D, x_val, cfg);
R.table_final = evo_score(D, best_x(:), cfg);
R.seconds = toc(t0);
save(fullfile(work, 'runs', [tag '.mat']), 'R');
fprintf('[%s] %.0f s | picked improvement %d of %d | train %+.4f  val %+.4f  test %+.4f (avg annual log growth) | final: train %+.4f val %+.4f test %+.4f | 1x hold: train %+.4f val %+.4f test %+.4f\n', ...
    tag, R.seconds, iv, size(H, 2), R.picked.train, R.picked.validation, R.picked.test, R.final.train, R.final.validation, ...
    R.final.test, R.hold.train, R.hold.validation, R.hold.test);
evo_snapshots(tag, drop_prefixes, 1);                                          % every generation on train / validation / test
end
