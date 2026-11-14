function G = evo_returns_pos(d, P, cfg)
% EVO_RETURNS_POS  Daily log growth of given POSITIONS P (T x n, already in units of the account, i.e. after the asset's leverage
% factor, as evo_returns.m returns them): the same costs, funding and liquidation rule as evo_returns.m. Used for strategies that
% trade the average position of several genomes (evo_choose.m).
Pp = [zeros(1, size(P, 2)); P(1:end - 1, :)];
turn = abs(P - Pp);
R = P .* d.r - cfg.cost .* turn - d.fund .* d.dd .* max(P, 0);
liq = (P > 0 & P .* d.lo <= -cfg.liq) | (P < 0 & (-P) .* d.hi >= cfg.liq);
R(liq) = -0.99;
G = log(max(1 + R, 0.01));
end
