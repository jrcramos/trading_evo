function T = evo_score(D, x, cfg)
% EVO_SCORE  One genome on every asset and year role: annualised log growth of the strategy, of 1x SPOT buy-and-hold (no funding,
% no costs: the benchmark to beat), and of a perp long held at the strategy's own average gross exposure (rebalanced daily, paying
% funding), plus the average exposure and the share of days long / short. Returns a table, one row per asset and role.
rows = {};
for a = 1:numel(D)
    d = D(a);
    [G, P] = evo_returns(d, x, cfg);
    for role = 1:3
        m = d.role == role;
        yrs = d.yrs(role);
        if ~any(m) || yrs <= 0, continue; end
        L = mean(abs(P(m)));
        hold1 = sum(log(max(1 + d.r(m), 0.01))) / yrs;                                % spot buy-and-hold: no funding, no costs
        holdL = sum(log(max(1 + L .* d.r(m) - d.fund .* d.dd(m) .* L, 0.01))) / yrs;  % perp long at the same exposure (pays funding)
        rows(end + 1, :) = {d.asset, role, yrs, sum(G(m)) / yrs, hold1, holdL, L, mean(P(m) > 0), mean(P(m) < 0)}; %#ok<AGROW>
    end
end
T = cell2table(rows, 'VariableNames', {'asset', 'role', 'years', 'strategy', 'hold_1x', 'hold_same_exposure', 'avg_exposure', ...
    'share_long', 'share_short'});
end
