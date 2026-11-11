function f = evo_objective(X, D, cfg)
% EVO_OBJECTIVE  REvo objective (lower is better): minus the average over the assets of the annualised log growth on each asset's
% TRAIN years (every asset weighs the same), plus cfg.lambda times the mean absolute feature weight, plus cfg.per_input for every
% input the strategy uses (|w| >= cfg.gate; 2026-11-09: fewer inputs are rewarded). Columns are evaluated in chunks to bound memory.
n = size(X, 2);
F = size(D(1).Z, 2);
acc = zeros(1, n);
chunk = 128;
for c0 = 1:chunk:n
    cols = c0:min(n, c0 + chunk - 1);
    for a = 1:numel(D)
        G = evo_returns(D(a), X(:, cols), cfg, D(a).role == 1);
        acc(cols) = acc(cols) + sum(G, 1) / D(a).yrs(1);
    end
end
f = -acc / numel(D) + cfg.lambda * sum(abs(X(1:F, :)), 1) / F;
if isfield(cfg, 'per_input') && cfg.per_input > 0
    f = f + cfg.per_input * sum(abs(X(1:F, :)) >= cfg.gate, 1);
end
if isfield(cfg, 'prior') && cfg.prior > 0
    f = f + cfg.prior * mean(abs(X(1:F, :) - cfg.w0), 1);       % stay near the measured contributions unless train pays
end
end
