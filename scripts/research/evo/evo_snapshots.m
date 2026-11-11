function T = evo_snapshots(tag, drop_prefixes, every)
% EVO_SNAPSHOTS  The best strategy of a run every `every` generations (1 = every generation), scored on train, validation and test
% years, so the user can pick the least-overfit fit by hand (2026-11-09). REvo itself only ever saw train years. Reads
% runs/<tag>_checkpoint.mat (info.trace_fmin per generation, info.hist_pos / hist_fmin per improvement of the best) and the run's
% rules from runs/<tag>_cfg.mat when present; writes runs/<tag>_snapshots_every<N>.csv. Columns are average annualised log growth
% over the 14 assets (each asset weighs the same), the inputs in use, and 1x spot buy-and-hold for comparison.
if nargin < 3 || isempty(every), every = 100; end
root = fileparts(mfilename('fullpath'));
addpath(root);
work = fullfile(root, '..', '_work', 'evo');
C = load(fullfile(work, 'runs', [tag '_checkpoint.mat']), 'info');
info = C.info;
[D, names] = evo_load(fullfile(work, 'data'), drop_prefixes);
F = numel(names);
cfg = struct('Emax', 4, 'cost', 0.0008, 'liq', 0.95, 'lambda', 0, 'long_only', false);
cfg_file = fullfile(work, 'runs', [tag '_cfg.mat']);
x_start = [];
if isfile(cfg_file)
    K = load(cfg_file);
    cfg = K.cfg;
    if isfield(K, 'x0'), x_start = K.x0(:); end
end
D = evo_prepare(D, cfg);
gate = 0;
if isfield(cfg, 'gate'), gate = cfg.gate; end
Hf = info.hist_fmin(:);
H = info.hist_pos;
if size(H, 1) ~= F + 4, H = H'; end
tf = info.trace_fmin(:);
te = info.trace_evals(:);
gens = unique([every:every:numel(tf), numel(tf)]);
idx = zeros(numel(gens), 1);
for g = 1:numel(gens)
    idx(g) = find(Hf <= tf(gens(g)) + 1e-12, 1, 'first');      % the improvement that is the best at that generation
end
X = H(:, idx);
tr = evo_role_mean(D, X, cfg, 1);
va = evo_role_mean(D, X, cfg, 2);
ts = evo_role_mean(D, X, cfg, 3);
h = [evo_hold(D, 1), evo_hold(D, 2), evo_hold(D, 3)];
if gate > 0
    n_inputs = sum(abs(X(1:F, :)) >= gate, 1)';
else
    n_inputs = sum(X(1:F, :) ~= 0, 1)';
end
T = table(gens(:), te(gens), n_inputs, tr(:), va(:), ts(:), (va(:) + ts(:)) / 2, tr(:) - (va(:) + ts(:)) / 2, ...
    'VariableNames', {'generation', 'evals', 'inputs', 'train', 'validation', 'test', 'heldout_avg', 'train_minus_heldout'});
T.hold_train = repmat(h(1), height(T), 1);
T.hold_validation = repmat(h(2), height(T), 1);
T.hold_test = repmat(h(3), height(T), 1);
if ~isempty(x_start)
    T.moved = mean(abs(X(1:F, :) - x_start(1:F)), 1)';       % average change of an input's contribution since the start
end
writetable(T, fullfile(work, 'runs', sprintf('%s_snapshots_every%d.csv', tag, every)));
save(fullfile(work, 'runs', sprintf('%s_snapshots_every%d.mat', tag, every)), 'T', 'X', 'names');
end
