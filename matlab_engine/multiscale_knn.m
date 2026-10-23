function out = multiscale_knn(dn, closes, anchor_idx, scale, fc_dn, opts)
% MULTISCALE_KNN  Weekly or monthly analog KNN for the app's 21-bar horizon (information only).
%
%   out = multiscale_knn(dn, closes, anchor_idx, scale, fc_dn, opts)
%
%   dn          daily bar dates as datenum (column, ascending)
%   closes      daily closes (column)
%   anchor_idx  the last CLOSED daily bar; the forecast starts at its close. Everything after it is discarded before any
%               other step, so the result cannot depend on later data (the walk-forward test calls this very function).
%   scale       'weekly'  : one bar per week, the close of its last trading day on or before the ANCHOR's weekday (so the
%                           query's last weekly close is the anchor's own close and each predicted week is a full week from it;
%                           until 2026-10-23 the weeks ended on Friday, which restarted the forecast from last Friday's close)
%               'monthly' : one bar per calendar month, the close of its last trading day
%   fc_dn       datenums of the forecast bars (the app passes the 21 bars after the anchor)
%   opts        optional struct: every_day (true when the asset has a bar for every calendar day, i.e. crypto), L, K, min_lib,
%               max_h, n_top, light (true: skip the date strings, the analog list and analog_paths; every number is the same)
%
% Method:
%   1. Resample to weekly / monthly closes. A week ends on the anchor's weekday, so the anchor's week is always finished. The
%      month that contains the anchor counts only if none of its trading days is left after the anchor (a month finishes on its
%      last weekday; crypto on the calendar day).
%   2. Analog search: 1 - Pearson correlation between the z-normalised log closes of the last L+1 coarse closes and every
%      past window of the same length (the price shape). A window is a candidate only if the H coarse bars after it are
%      finished too, so no candidate's outcome reaches past the anchor.
%   3. Outcome of each of the K nearest: its next H coarse log returns, scaled by sigma(query window) / sigma(analog window)
%      clipped to [0.2, 5] (the daily engine's rule). H = number of coarse bars needed to reach the last forecast bar.
%   4. Weighted (1 / distance) MEAN and weighted MEDIAN analog price at each future coarse bar ("knots"), plus the weighted
%      5 / 25 / 75 / 95% points of the analog prices there (the band; kept on the right side of the median).
%   5. A shape-preserving cubic spline (PCHIP, no overshoot) in log price through the last finished coarse closes, the
%      anchor's actual close and the predicted knots gives a price for every forecast bar.

if nargin < 6 || isempty(opts), opts = struct(); end
scale = lower(char(scale));
switch scale
    case 'weekly'
        def = struct('L', 13, 'K', 20, 'min_lib', 52, 'max_h', 6);
    case 'monthly'
        def = struct('L', 12, 'K', 10, 'min_lib', 36, 'max_h', 3);
    otherwise
        error('multiscale_knn:scale', 'scale must be ''weekly'' or ''monthly''.');
end
def.n_top = 5;
def.every_day = false;
def.light = false;
fn = fieldnames(def);
for i = 1:numel(fn)
    if ~isfield(opts, fn{i}) || isempty(opts.(fn{i})), opts.(fn{i}) = def.(fn{i}); end
end
L = opts.L;

% ---- 0. Cut the history at the anchor (causality) ---------------------------------------------------------------------
dn = floor(double(dn(1:anchor_idx)));
dn = dn(:);
closes = double(closes(1:anchor_idx));
closes = closes(:);
fc_dn = floor(double(fc_dn(:)))';
anchor_dn = dn(end);
anchor_price = closes(end);

out = struct('scale', scale, 'available', false, 'note', '', 'L', L, 'K', 0, 'H', 0, 'n_library', 0, ...
    'n_coarse_bars', 0, 'anchor_date', '', 'anchor_price', anchor_price, ...
    'last_bar_date', '', 'last_bar_close', NaN, 'knot_dates', {{}}, 'knot_mean', [], 'knot_median', [], ...
    'dates', {{}}, 'path_mean', [], 'path_median', [], 'ret_mean_pct', NaN, 'ret_median_pct', NaN, ...
    'direction', 'n/a', 'analogs_up_pct', NaN, 'vol_scale_median', NaN, 'top', {{}}, ...
    'knot_p5', [], 'knot_p25', [], 'knot_p75', [], 'knot_p95', [], ...
    'path_p5', [], 'path_p25', [], 'path_p75', [], 'path_p95', [], ...
    'ret_p5_pct', NaN, 'ret_p25_pct', NaN, 'ret_p75_pct', NaN, 'ret_p95_pct', NaN, 'analog_paths', [], 'analog_weights', []);

if ~opts.light, out.anchor_date = datestr(anchor_dn, 'yyyy-mm-dd'); end
if ~isfinite(anchor_price) || anchor_price <= 0 || isempty(fc_dn) || any(fc_dn <= anchor_dn)
    out.note = 'no valid anchor close or forecast dates';
    return;
end
ok = isfinite(closes) & closes > 0;
dn = dn(ok);
closes = closes(ok);
if ~opts.light, out.dates = cellstr(datestr(fc_dn, 'yyyy-mm-dd'))'; end

% ---- 1. Coarse bars ------------------------------------------------------------------------------------------------------
if strcmp(scale, 'weekly')
    pend = dn + mod(weekday(anchor_dn) - weekday(dn), 7);   % the anchor's weekday on or after each bar: the anchor ends its own week
else
    dv = datevec(dn);
    pend = datenum(dv(:, 1), dv(:, 2), eomday(dv(:, 1), dv(:, 2)));
end
last = find([diff(pend) ~= 0; true]);
rest = (anchor_dn + 1) : pend(end);                  % days of the anchor's week / month still to come
if opts.every_day
    finished = isempty(rest);
else
    wd = weekday(rest);
    finished = all(wd == 1 | wd == 7);
end
if ~finished
    last = last(1:end-1);
end
n_c = numel(last);
out.n_coarse_bars = n_c;
if n_c < L + 2
    out.note = sprintf('only %d finished %s bars', n_c, scale);
    return;
end
C = closes(last);
D = dn(last);
lc = log(C);
r = diff(lc);                                        % r(j) = log(C(j+1) / C(j))
if ~opts.light, out.last_bar_date = datestr(D(end), 'yyyy-mm-dd'); end
out.last_bar_close = C(end);

% ---- Future coarse bars up to the last forecast bar -------------------------------------------------------------------
e_last = pend(last(end));
knots = zeros(1, opts.max_h);
for k = 1:opts.max_h
    if strcmp(scale, 'weekly')
        e = e_last + 7 * k;
    else
        v = datevec(e_last);
        mm = v(2) + k;
        yy = v(1) + floor((mm - 1) / 12);
        mm = mod(mm - 1, 12) + 1;
        e = datenum(yy, mm, eomday(yy, mm));
        if ~opts.every_day                           % a month's last trading day is never a weekend
            w_e = weekday(e);
            if w_e == 7, e = e - 1; elseif w_e == 1, e = e - 2; end
        end
    end
    knots(k) = e;
end
H = find(knots >= fc_dn(end), 1);
if isempty(H)
    out.note = sprintf('the horizon needs more than %d %s bars', opts.max_h, scale);
    return;
end
knots = knots(1:H);
out.H = H;

% ---- 2. Analog search ---------------------------------------------------------------------------------------------------
ends = (L + 1) : (n_c - H);                          % analog windows end at coarse bar i; their H outcome bars are finished
n_lib = numel(ends);
out.n_library = n_lib;
if n_lib < opts.min_lib
    out.note = sprintf('only %d past %s windows with a finished outcome (need %d)', n_lib, scale, opts.min_lib);
    return;
end
W = lc(ends(:) + (-L:0));
W = W - mean(W, 2);
W = W ./ (sqrt(sum(W .^ 2, 2)) + 1e-12);
q = lc(n_c - L : n_c)';
q = q - mean(q);
q = q / (norm(q) + 1e-12);
dist = 1 - W * q';
k_use = min(opts.K, n_lib);
[dk, pos] = mink(dist, k_use);
ia = ends(pos);
ia = ia(:);
w = 1 ./ (dk(:) + 1e-8);
w = w / sum(w);
out.K = k_use;

% ---- 3. Volatility-scaled outcomes ---------------------------------------------------------------------------------------
sig_q = std(r(n_c - L : n_c - 1));
sig_a = zeros(k_use, 1);
for j = 1:k_use
    sig_a(j) = std(r(ia(j) - L : ia(j) - 1));
end
vs = min(max(sig_q ./ (sig_a + 1e-12), 0.2), 5.0);
R = cumsum(reshape(r(ia + (0:H-1)), k_use, H), 2) .* vs;   % k_use x H cumulative log returns
P = C(end) * exp(R);

% ---- 4. Mean, median and band knots ---------------------------------------------------------------------------------------
knot_mean = sum(w .* P, 1);
q_levels = [5 25 50 75 95];
knot_q = zeros(numel(q_levels), H);
for k = 1:H
    for qi = 1:numel(q_levels)
        knot_q(qi, k) = weighted_prctile(P(:, k), w, q_levels(qi));
    end
end
knot_med = knot_q(3, :);

% ---- 5. Spline to the daily forecast bars -------------------------------------------------------------------------------
n_past = min(3, n_c);
x = D(n_c - n_past + 1 : n_c)';
y = lc(n_c - n_past + 1 : n_c)';
if anchor_dn > D(n_c)
    x = [x anchor_dn];
    y = [y log(anchor_price)];
end
xk = [x knots];
path_mean = exp(pchip(xk, [y log(knot_mean)], fc_dn));
path_med = exp(pchip(xk, [y log(knot_med)], fc_dn));
path_q = zeros(numel(q_levels), numel(fc_dn));
for qi = 1:numel(q_levels)
    path_q(qi, :) = exp(pchip(xk, [y log(knot_q(qi, :))], fc_dn));
end
% The knots are ordered; keep the splined band ordered around the median on every bar too (the median path is not touched).
path_q(3, :) = path_med;
path_q(2, :) = min(path_q(2, :), path_q(3, :));
path_q(1, :) = min(path_q(1, :), path_q(2, :));
path_q(4, :) = max(path_q(4, :), path_q(3, :));
path_q(5, :) = max(path_q(5, :), path_q(4, :));
end_a = zeros(k_use, 1);
for j = 1:k_use
    end_a(j) = exp(pchip(xk, [y log(P(j, :))], fc_dn(end)));
end
if ~opts.light                                       % each analog's own path on the forecast bars (the chart draws them)
    out.analog_paths = zeros(k_use, numel(fc_dn));
    for j = 1:k_use
        out.analog_paths(j, :) = exp(pchip(xk, [y log(P(j, :))], fc_dn));
    end
    out.analog_weights = w(:)';
end

out.available = true;
if ~opts.light, out.knot_dates = cellstr(datestr(knots, 'yyyy-mm-dd'))'; end
out.knot_mean = knot_mean;
out.knot_median = knot_med;
out.path_mean = path_mean;
out.path_median = path_med;
out.ret_mean_pct = (path_mean(end) / anchor_price - 1) * 100;
out.ret_median_pct = (path_med(end) / anchor_price - 1) * 100;
band_names = {'p5', 'p25', '', 'p75', 'p95'};
for qi = [1 2 4 5]
    out.(['knot_' band_names{qi}]) = knot_q(qi, :);
    out.(['path_' band_names{qi}]) = path_q(qi, :);
    out.(['ret_' band_names{qi} '_pct']) = (path_q(qi, end) / anchor_price - 1) * 100;
end
if out.ret_mean_pct > 0
    out.direction = 'UP';
elseif out.ret_mean_pct < 0
    out.direction = 'DOWN';
else
    out.direction = 'FLAT';
end
out.analogs_up_pct = 100 * sum(w(end_a > anchor_price));
out.vol_scale_median = median(vs);
n_top = min(opts.n_top, k_use) * ~opts.light;
top = cell(1, n_top);
for j = 1:n_top
    top{j} = struct('date', datestr(D(ia(j)), 'yyyy-mm-dd'), 'correlation', 1 - dk(j), 'weight_pct', 100 * w(j), ...
        'next_ret_pct', (exp(sum(r(ia(j) : ia(j) + H - 1))) - 1) * 100);
end
out.top = top;
end

function val = weighted_prctile(Y, W, p)
% Same interpolated weighted percentile as future_forecast_knn.m.
[Y_sorted, idx] = sort(Y(:));
W_sorted = W(idx);
c = cumsum(W_sorted(:));
c = c / c(end);
val = interp1([0; c], [Y_sorted(1); Y_sorted], p / 100, 'linear');
end
