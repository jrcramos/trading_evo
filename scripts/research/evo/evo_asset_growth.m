function g = evo_asset_growth(D, X, cfg)
% EVO_ASSET_GROWTH  Annualised log growth of each genome (column of X) per year set and asset: g(role, asset, genome), roles
% 1 train, 2 validation, 3 test. One pass of evo_returns per asset.
n = size(X, 2); A = numel(D);
g = zeros(3, A, n);
chunk = 128;
for c0 = 1:chunk:n
    cols = c0:min(n, c0 + chunk - 1);
    for a = 1:A
        G = evo_returns(D(a), X(:, cols), cfg);
        for r = 1:3
            g(r, a, cols) = sum(G(D(a).role == r, :), 1) / D(a).yrs(r);
        end
    end
end
end
