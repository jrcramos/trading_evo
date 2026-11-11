function [x0, info] = evo_start(D, cfg, h)
% EVO_START  A start point where EVERY input already contributes (2026-11-09, user: optimise the contribution of each input,
% not which inputs are used; the earlier runs started with every weight at 0).
% Each input's starting contribution is its own measured edge on the TRAIN years: the correlation between the input at the
% close of day t and the return over the next h days (default 21, the app's holding period), per asset, averaged over the
% assets (each asset weighs the same), scaled so the strongest input is +-1. Only days whose whole h-day window lies in train
% years count, so no validation or test return enters. The four settings (bias, dead-band, gain, smoothing) are the best on
% the train years from a small grid.
%   x0    [F + 4 x 1] genome for REvo (see evo_returns.m)
%   info  .ic (F x 1 measured correlations), .grid (the settings tried), .grid_f (their train objective), .pick, .h
if nargin < 3 || isempty(h), h = 21; end
F = size(D(1).Z, 2);
ic = zeros(F, 1);
for a = 1:numel(D)
    T = size(D(a).Z, 1);
    lg = log1p(D(a).r(:));
    cs = [0; cumsum(lg)];
    fwd = nan(T, 1);
    fwd(1:T - h + 1) = cs(1 + h:T + 1) - cs(1:T - h + 1);           % log return from close t to close t+h
    trn = double(D(a).role(:) == 1);
    ct = [0; cumsum(trn)];
    ok = false(T, 1);
    ok(1:T - h + 1) = (ct(1 + h:T + 1) - ct(1:T - h + 1)) == h;       % days t..t+h-1 all train
    tr = ok & isfinite(fwd);
    Zc = D(a).Z(tr, :) - mean(D(a).Z(tr, :), 1);
    rc = fwd(tr) - mean(fwd(tr));
    den = sqrt(sum(Zc .^ 2, 1))' * sqrt(sum(rc .^ 2));
    c = (Zc' * rc) ./ den;
    c(den == 0) = 0;                                   % an input that never moves on this asset's train years
    ic = ic + c;
end
ic = ic / numel(D);
w = ic / max(abs(ic));
[bb, gg, ss] = ndgrid([-0.25 0 0.25 0.5 1], [0.25 0.5 1 2 4], [0 0.5 0.8 0.9 0.95]);
grid = [bb(:)'; zeros(1, numel(bb)); gg(:)'; ss(:)'];
G = [repmat(w, 1, size(grid, 2)); grid];
cfg.prior = 0;                                         % the settings are picked on train growth alone
f = evo_objective(G, D, cfg);
[~, pick] = min(f);
x0 = G(:, pick);
info = struct('ic', ic, 'grid', grid, 'grid_f', f, 'pick', pick, 'h', h);
end
