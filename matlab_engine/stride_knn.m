function out = stride_knn(closes, anchor_idx, k, opts)
% STRIDE_KNN  Analog KNN on every k-th daily close (k = 2..6 bars) for the app's 21-bar horizon (information only).
%
%   out = stride_knn(closes, anchor_idx, k, opts)
%
%   closes      daily closes (column)
%   anchor_idx  the last CLOSED daily bar; the forecast starts at its close. Everything after it is discarded before any
%               other step, so the result cannot depend on later data (the walk-forward calls this very function).
%   k           stride in bars: the pattern is the close of every k-th bar counting back from the anchor
%   opts        optional struct: L (13), K (20), sep (21), min_lib (504), h (21), light (skip the analog list and analog_paths),
%               dn (datenums of the bars, only used to date the analog list), cache (from STRIDE_KNN_CACHE: the
%               z-normalised windows and stride volatility of every end bar, built once by the walk-forward; row i uses only
%               closes up to bar i, so it is causal, and the result is identical to the uncached call - tested)
%
% Method:
%   1. Query = the last L+1 closes taken every k bars, ending at the anchor's close (no unfinished bar is ever used).
%   2. Candidates = every past bar i with the same L+1 stride closes before it and its full h-bar outcome finished on or
%      before the anchor. Distance = 1 - Pearson correlation of the z-normalised log closes (the price shape).
%   3. The K nearest whose end bars are at least sep bars apart (greedy by distance), weights 1 / distance.
%   4. Outcome of each = its next h DAILY log returns, scaled by sigma(query) / sigma(analog) of the L stride returns,
%      clipped to [0.2, 5] (the daily engine's rule). Weighted mean, median and 5 / 25 / 75 / 95% price on every bar.

if nargin < 4 || isempty(opts), opts = struct(); end
def = struct('L', 13, 'K', 20, 'sep', 21, 'min_lib', 504, 'h', 21, 'light', false, 'dn', [], 'cache', []);
fn = fieldnames(def);
for i = 1:numel(fn)
    if ~isfield(opts, fn{i}) || isempty(opts.(fn{i})), opts.(fn{i}) = def.(fn{i}); end
end
L = opts.L;
h = opts.h;

% ---- 0. Cut the history at the anchor (causality) ---------------------------------------------------------------------
closes = double(closes(1:anchor_idx));
closes = closes(:);
N = numel(closes);
anchor_price = closes(end);
lc = log(closes);
lc(~isfinite(lc)) = NaN;                             % a non-positive close makes every window that touches it invalid

out = struct('k', k, 'available', false, 'note', '', 'L', L, 'K', 0, 'n_library', 0, 'anchor_price', anchor_price, ...
    'path_mean', [], 'path_median', [], 'path_p5', [], 'path_p25', [], 'path_p75', [], 'path_p95', [], ...
    'ret_mean_pct', NaN, 'ret_median_pct', NaN, 'ret_p5_pct', NaN, 'ret_p25_pct', NaN, 'ret_p75_pct', NaN, 'ret_p95_pct', NaN, ...
    'direction', 'n/a', 'analogs_up_pct', NaN, 'vol_scale_median', NaN, 'top', {{}}, 'analog_paths', [], 'analog_weights', []);

back = (L:-1:0) * k;                                 % offsets of the L+1 stride closes before an end bar
if ~isfinite(lc(end)) || N <= back(1) + h
    out.note = 'not enough history';
    return;
end

% ---- 1-2. Query and candidates ------------------------------------------------------------------------------------------
q = lc(N - back)';
ends = (back(1) + 1) : (N - h);                      % the h outcome bars of every candidate are finished
if isempty(opts.cache)
    W = zwindows(lc, ends, back);
else
    W = opts.cache.Wz(ends, :);
end
q = q - mean(q);
q = q / (norm(q) + 1e-12);
dist = 1 - W * q';
ok = isfinite(dist);
n_lib = sum(ok);
out.n_library = n_lib;
if ~all(isfinite(q)) || n_lib < opts.min_lib
    out.note = sprintf('only %d past %d-bar windows with a finished outcome (need %d)', n_lib, k, opts.min_lib);
    return;
end

% ---- 3. K nearest, at least sep bars apart ---------------------------------------------------------------------------------
cand_all = ends(ok);
dist_ok = dist(ok);
m = min(n_lib, 50 * opts.K);                         % the nearest few hundred are enough unless one episode crowds them
[pick, dk] = greedy_separated(dist_ok, cand_all, m, opts.K, opts.sep);
if numel(pick) < opts.K && m < n_lib
    [pick, dk] = greedy_separated(dist_ok, cand_all, n_lib, opts.K, opts.sep);
end
n_pick = numel(pick);
w = 1 ./ (dk + 1e-8);
w = w / sum(w);
out.K = n_pick;

% ---- 4. Volatility-scaled daily outcomes ----------------------------------------------------------------------------------
sig_q = std(diff(lc(N - back)));
if isempty(opts.cache)
    sig_a = zeros(n_pick, 1);
    for j = 1:n_pick
        sig_a(j) = std(diff(lc(pick(j) - back)));
    end
else
    sig_a = opts.cache.sig(pick);
end
vs = min(max(sig_q ./ (sig_a + 1e-12), 0.2), 5.0);
R = (lc(pick + (1:h)) - lc(pick)) .* vs;             % n_pick x h cumulative log returns
P = anchor_price * exp(reshape(R, n_pick, h));

q_levels = [5 25 50 75 95];
path_q = zeros(numel(q_levels), h);
for t = 1:h
    path_q(:, t) = weighted_prctile(P(:, t), w, q_levels);
end
path_mean = sum(w .* P, 1);

out.available = true;
out.path_mean = path_mean;
out.path_median = path_q(3, :);
names = {'p5', 'p25', '', 'p75', 'p95'};
for qi = [1 2 4 5]
    out.(['path_' names{qi}]) = path_q(qi, :);
    out.(['ret_' names{qi} '_pct']) = (path_q(qi, end) / anchor_price - 1) * 100;
end
out.ret_mean_pct = (path_mean(end) / anchor_price - 1) * 100;
out.ret_median_pct = (path_q(3, end) / anchor_price - 1) * 100;
if out.ret_mean_pct > 0
    out.direction = 'UP';
elseif out.ret_mean_pct < 0
    out.direction = 'DOWN';
else
    out.direction = 'FLAT';
end
out.analogs_up_pct = 100 * sum(w(P(:, end) > anchor_price));
out.vol_scale_median = median(vs);
if ~opts.light
    n_top = min(5, n_pick);
    top = cell(1, n_top);
    for j = 1:n_top
        d = '';
        if numel(opts.dn) >= pick(j), d = datestr(opts.dn(pick(j)), 'yyyy-mm-dd'); end
        top{j} = struct('date', d, 'correlation', 1 - dk(j), 'weight_pct', 100 * w(j), ...
            'next_ret_pct', (exp(lc(pick(j) + h) - lc(pick(j))) - 1) * 100);
    end
    out.top = top;
    out.analog_paths = P;                            % each analog's price path on the 21 forecast bars (the chart draws them)
    out.analog_weights = w(:)';
end
end

function [pick, dk] = greedy_separated(dist, cand, m, K, sep)
% The K nearest of the m nearest candidates whose end bars are at least sep bars apart, nearest first.
[ds, order] = mink(dist, m);
cand = cand(order);
pick = zeros(K, 1);
dk = zeros(K, 1);
n = 0;
for j = 1:numel(cand)
    if n == 0 || all(abs(cand(j) - pick(1:n)) >= sep)
        n = n + 1;
        pick(n) = cand(j);
        dk(n) = ds(j);
        if n == K, break; end
    end
end
pick = pick(1:n);
dk = dk(1:n);
end

function W = zwindows(lc, ends, back)
W = lc(ends(:) - back);
W = W - mean(W, 2);
W = W ./ (sqrt(sum(W .^ 2, 2)) + 1e-12);
end

function val = weighted_prctile(Y, W, p)
% Same interpolated weighted percentile as future_forecast_knn.m.
[Y_sorted, idx] = sort(Y(:));
W_sorted = W(idx);
c = cumsum(W_sorted(:));
c = c / c(end);
val = interp1([0; c], [Y_sorted(1); Y_sorted], p(:) / 100, 'linear');
end
