function f = evo_objective_watch(X, D, cfg)
% EVO_OBJECTIVE_WATCH  The fitness of the open-ended runs plus their stop rule (2026-11-09, user: the evolution runs until it
% beats buy-and-hold, not for a fixed number of evaluations).
% cfg.fit_val false: f = evo_objective (TRAIN years only).
% cfg.fit_val true (2026-11-10, after 8.4M train-only evaluations never beat hold on validation): f = minus the WORSE of
%   (train growth - hold on train) and (validation growth - hold on validation), so a candidate only improves by doing well on
%   both year sets. Test years never enter f in either mode.
% cfg.hard true (2026-11-10, the harder bar: the first valfit winners beat hold on test by 0.02 points, carried by crypto):
%   per year set, score = the smaller of (average over the assets of growth minus the asset's own hold, minus cfg.margin) and
%   (the cfg.min_assets-th best asset's growth minus its own hold); f = minus the worse score of train and validation. A leader
%   wins when the score is above 0 on train, validation AND test: it beats hold by the margin on average and in at least
%   cfg.min_assets assets, on every year set. Test is computed in the same pass but never enters f.
% Every candidate that becomes the run's new leader is scored on all three year sets and logged in the global EVO_WATCH. When a
% leader beats 1x spot buy-and-hold on train AND validation AND test, its f is returned as -1e6, which trips REvo's target_f.
global EVO_WATCH
fit_val = isfield(cfg, 'fit_val') && cfg.fit_val;
hard = isfield(cfg, 'hard') && cfg.hard;
fair = isfield(cfg, 'fair') && cfg.fair;           % evo_fair_scores.m: timing must beat a constant position, drawdown counts
if fair
    n = size(X, 2); A = numel(D);
    [e, gg, pn] = evo_fair_scores(D, X, cfg);
    es = sort(e, 2, 'ascend');
    sc = min(reshape(mean(e, 2), 3, n), reshape(es(:, A - cfg.min_assets + 1, :), 3, n));
    f = -min(sc(1, :), sc(2, :));
elseif hard
    n = size(X, 2); A = numel(D);
    e = evo_asset_growth(D, X, cfg) - EVO_WATCH.hold_a;            % growth minus the asset's own hold: role x asset x genome
    me = reshape(mean(e, 2), 3, n);
    es = sort(e, 2, 'ascend');
    q = reshape(es(:, A - cfg.min_assets + 1, :), 3, n);
    sc = min(me - cfg.margin, q);
    f = -min(sc(1, :), sc(2, :));
elseif fit_val
    n = size(X, 2); tr = zeros(1, n); va = zeros(1, n); chunk = 128;
    for c0 = 1:chunk:n
        cols = c0:min(n, c0 + chunk - 1);
        for a = 1:numel(D)
            m = D(a).role == 1 | D(a).role == 2;
            G = evo_returns(D(a), X(:, cols), cfg, m);
            ro = D(a).role(m);
            tr(cols) = tr(cols) + sum(G(ro == 1, :), 1) / D(a).yrs(1);
            va(cols) = va(cols) + sum(G(ro == 2, :), 1) / D(a).yrs(2);
        end
    end
    tr = tr / numel(D); va = va / numel(D);
    f = -min(tr - EVO_WATCH.hold(1), va - EVO_WATCH.hold(2));
else
    f = evo_objective(X, D, cfg);
end
EVO_WATCH.evals = EVO_WATCH.evals + size(X, 2);
[fb, j] = min(f);
if fb < EVO_WATCH.best_f - 1e-12
    EVO_WATCH.best_f = fb;
    x = X(:, j);
    nb = nan(1, 3);
    if fair
        s = mean(gg(:, :, j), 2)';
        nb = sum(e(:, :, j) > 0, 2)';
    elseif hard
        s = me(:, j)' + EVO_WATCH.hold;
        nb = sum(e(:, :, j) > 0, 2)';
    elseif fit_val
        s = [tr(j), va(j), evo_role_mean(D, x, cfg, 3)];
    else
        s = [evo_role_mean(D, x, cfg, 1), evo_role_mean(D, x, cfg, 2), evo_role_mean(D, x, cfg, 3)];
    end
    EVO_WATCH.L(end + 1, :) = [EVO_WATCH.restart, EVO_WATCH.evals, s, min(s - EVO_WATCH.hold), nb];
    EVO_WATCH.X(:, end + 1) = x;
    if ~(isfield(cfg, 'no_stop') && cfg.no_stop) && ((fair && all(sc(:, j) > 0) && all(all(pn(:, :, j) <= cfg.dd_tol))) || (hard && all(sc(:, j) > 0)) || (~hard && ~fair && all(s > EVO_WATCH.hold)))
        EVO_WATCH.winner = x;
        f(j) = -1e6;
    end
end
end
