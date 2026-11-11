function [sc, g, pen] = evo_fair_scores(D, X, cfg)
% EVO_FAIR_SCORES  Score of each genome per year set and asset (role x asset x genome) for the "fair" bar (2026-11-10, user: a
% strategy that is long every day at 1.7x is not a strategy, and drawdown has to count):
%   excess = growth - max( 1x spot hold , hold at the strategy's own average position on those days, with funding )
%            so leverage alone cannot win: only timing beats a constant position of the same size;
%   pen    = how much deeper the strategy's largest drawdown is than the 1x hold's on the same days (log units, 0 if not deeper);
%   sc     = excess - cfg.margin - cfg.dd_cost * pen.
% g = annualised log growth. Days of one year set are joined end to end for the drawdown.
n = size(X, 2); A = numel(D);
sc = zeros(3, A, n); g = sc; pen = sc;
chunk = 128;
for c0 = 1:chunk:n
    cols = c0:min(n, c0 + chunk - 1);
    for a = 1:A
        d = D(a);
        [G, P] = evo_returns(d, X(:, cols), cfg);
        H = log(max(1 + d.r, 0.01));
        for r = 1:3
            m = d.role == r;
            Gr = G(m, :); Pm = mean(P(m, :), 1);
            gr = sum(Gr, 1) / d.yrs(r);
            Rb = Pm .* d.r(m) - d.fund .* d.dd(m) .* max(Pm, 0);
            hb = sum(log(max(1 + Rb, 0.01)), 1) / d.yrs(r);
            h1 = sum(H(m)) / d.yrs(r);
            C = [zeros(1, numel(cols)); cumsum(Gr, 1)];
            dds = max(cummax(C, 1) - C, [], 1);
            Ch = [0; cumsum(H(m))];
            ddh = max(cummax(Ch) - Ch);
            pn = max(0, dds - ddh);
            g(r, a, cols) = gr;
            pen(r, a, cols) = pn;
            sc(r, a, cols) = gr - max(h1, hb) - cfg.margin - cfg.dd_cost * pn;
        end
    end
end
end
