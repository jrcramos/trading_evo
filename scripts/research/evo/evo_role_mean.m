function v = evo_role_mean(D, X, cfg, role)
% EVO_ROLE_MEAN  For each genome (column of X): the average over the assets of the annualised log growth on the years of one role
% (1 train, 2 validation, 3 test). No weight penalty. Used for early stopping on validation and for the final report.
n = size(X, 2);
v = zeros(1, n);
chunk = 128;
for c0 = 1:chunk:n
    cols = c0:min(n, c0 + chunk - 1);
    for a = 1:numel(D)
        G = evo_returns(D(a), X(:, cols), cfg, D(a).role == role);
        v(cols) = v(cols) + sum(G, 1) / D(a).yrs(role);
    end
end
v = v / numel(D);
end
