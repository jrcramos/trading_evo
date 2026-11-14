function [sc, g, pen, dd] = evo_fair_scores_pos(d, P, cfg)
% EVO_FAIR_SCORES_POS  evo_fair_scores.m for given positions P (T x n) of one asset: score, annualised log growth, drawdown penalty
% per year set (3 x n), and the largest drawdown (log) per year set. Same rule: excess over the better of 1x spot hold and a constant
% position of the strategy's own average size, minus cfg.margin and cfg.dd_cost x (drawdown deeper than hold's).
n = size(P, 2);
sc = zeros(3, n); g = sc; pen = sc; dd = sc;
G = evo_returns_pos(d, P, cfg);
H = log(max(1 + d.r, 0.01));
for r = 1:3
    m = d.role == r;
    Gr = G(m, :); Pm = mean(P(m, :), 1);
    gr = sum(Gr, 1) / d.yrs(r);
    Rb = Pm .* d.r(m) - d.fund .* d.dd(m) .* max(Pm, 0);
    hb = sum(log(max(1 + Rb, 0.01)), 1) / d.yrs(r);
    h1 = sum(H(m)) / d.yrs(r);
    C = [zeros(1, n); cumsum(Gr, 1)];
    dds = max(cummax(C, 1) - C, [], 1);
    Ch = [0; cumsum(H(m))];
    ddh = max(cummax(Ch) - Ch);
    pn = max(0, dds - ddh);
    g(r, :) = gr; pen(r, :) = pn; dd(r, :) = dds;
    sc(r, :) = gr - max(h1, hb) - cfg.margin - cfg.dd_cost * pn;
end
end
