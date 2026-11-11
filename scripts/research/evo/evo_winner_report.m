function evo_winner_report(tag)
% EVO_WINNER_REPORT  Per-asset view of the last leader of an open-ended run (the winner when the run stopped on one): annualised
% growth in percent on train / validation / test years next to 1x spot hold, average position and share of days long / short / flat.
root = fileparts(mfilename('fullpath')); addpath(root);
work = fullfile(root, '..', '_work', 'evo');
S = load(fullfile(work, 'runs', [tag '_leaders.mat']));
K = load(fullfile(work, 'runs', [tag '_cfg.mat']));
D = evo_load(fullfile(work, 'data'), K.drop_prefixes);
D = evo_prepare(D, S.cfg);
x = S.X(:, end); if ~isempty(S.winner), x = S.winner; end
F = numel(S.names); p = @(v) 100 * (exp(v) - 1);
fprintf('[%s] bias %.2f dead-band %.2f gain %.2f smoothing %.2f\n', tag, x(F + 1:F + 4));
tot = zeros(1, 6);
for a = 1:numel(D)
    [G, P] = evo_returns(D(a), x, S.cfg);
    g = zeros(1, 3); h = zeros(1, 3);
    for r = 1:3
        m = D(a).role == r;
        g(r) = sum(G(m)) / D(a).yrs(r);
        h(r) = sum(log(max(1 + D(a).r(m), 0.01))) / D(a).yrs(r);
    end
    tot = tot + [g h];
    fprintf('%-8s strat %+7.1f %+7.1f %+7.1f | hold %+7.1f %+7.1f %+7.1f | avg pos %+.2fx, max %.1fx, long %2.0f%% short %2.0f%% flat %2.0f%%, liq days %d\n', ...
        D(a).asset, p(g), p(h), mean(P), max(abs(P)), 100 * mean(P > 0), 100 * mean(P < 0), 100 * mean(P == 0), sum(G < -4));
end
tot = tot / numel(D);
fprintf('MEAN     strat %+7.2f %+7.2f %+7.2f | hold %+7.2f %+7.2f %+7.2f\n', p(tot));
end
