function [tilde_p, p_quantiles] = entropy_pool_analogs(price_paths, view_horizons, view_targets, prior_p)
% ENTROPY_POOL_ANALOGS
%   Twists the empirical probability distribution of historical analog paths
%   to satisfy external multi-period trajectory views (e.g., TimesFM / macro views)
%   using minimum relative entropy (Kullback-Leibler divergence).
%   Reference: Manuel Polley (European Central Bank / Deutsche Bundesbank),
%              MathWorks Finance Conference 2026.
%
% Inputs:
%   price_paths  : [K x T] double - absolute price (or return) paths across T steps for K analogs
%   view_horizons: [M x 1] integer - step indices where views are placed (e.g. [5; 10; 21])
%   view_targets : [M x 1] double  - expected price/return target at each horizon
%   prior_p      : [K x 1] double  - prior analog weights (optional; default: uniform 1/K)
%
% Outputs:
%   tilde_p     : [K x 1] double  - posterior twisted probability distribution
%   p_quantiles : [5 x T] double  - posterior quantiles [P5; P25; P50; P75; P95] at steps 1..T

    [K, T] = size(price_paths);
    if nargin < 4 || isempty(prior_p)
        prior_p = ones(K, 1) / K;
    else
        prior_p = prior_p(:) / sum(prior_p);
    end

    if nargin < 2 || isempty(view_horizons) || isempty(view_targets)
        % No views specified: return prior weighted quantiles
        tilde_p = prior_p;
        p_quantiles = compute_quantiles(price_paths, tilde_p);
        return;
    end

    view_horizons = min(max(round(view_horizons(:)), 1), T);
    view_targets = view_targets(:);
    M = numel(view_horizons);

    % Linear constraint matrix: A_eq * tilde_p = b_eq
    A_eq = zeros(M, K);
    for m = 1:M
        h = view_horizons(m);
        A_eq(m, :) = price_paths(:, h)';
    end
    b_eq = view_targets;

    % Numerically stable log-sum-exp dual objective:
    %   min_gamma ln(sum(p0_k * exp(-A_eq' * gamma))) + b_eq' * gamma
    function [val, grad] = dual_fun(gamma)
        x = -A_eq' * gamma;
        max_x = max(x);
        w = prior_p .* exp(x - max_x);
        sum_w = sum(w);
        val = max_x + log(max(sum_w, 1e-12)) + b_eq' * gamma;
        if nargout > 1
            p_curr = w / max(sum_w, 1e-12);
            grad = -A_eq * p_curr + b_eq;
        end
    end

    % Solve unconstrained convex dual via quasi-newton
    opts = optimoptions('fminunc', 'Algorithm', 'quasi-newton', 'Display', 'off', ...
                        'MaxFunctionEvaluations', 200, 'OptimalityTolerance', 1e-6);
    gamma_0 = zeros(M, 1);
    try
        [gamma_star, ~] = fminunc(@dual_fun, gamma_0, opts);
    catch
        gamma_star = gamma_0;
    end

    % Compute posterior twisted probabilities
    x_star = -A_eq' * gamma_star;
    max_x = max(x_star);
    w_star = prior_p .* exp(x_star - max_x);
    tilde_p = w_star / sum(w_star);

    % Compute quantiles along horizon
    p_quantiles = compute_quantiles(price_paths, tilde_p);
end

function p_quantiles = compute_quantiles(paths, weights)
    [K, T] = size(paths);
    taus = [0.05; 0.25; 0.50; 0.75; 0.95];
    p_quantiles = zeros(5, T);

    for t = 1:T
        col = paths(:, t);
        [sorted_val, sort_idx] = sort(col);
        sorted_w = weights(sort_idx);
        cum_w = cumsum(sorted_w);

        for q_idx = 1:5
            tau = taus(q_idx);
            k_hit = find(cum_w >= tau, 1, 'first');
            if isempty(k_hit)
                p_quantiles(q_idx, t) = sorted_val(end);
            else
                p_quantiles(q_idx, t) = sorted_val(k_hit);
            end
        end
    end
end
