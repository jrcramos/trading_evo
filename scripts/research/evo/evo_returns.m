function [G, P] = evo_returns(d, X, cfg, rows)
% EVO_RETURNS  Daily log growth G (T x n) and positions P of the strategy genomes X ([dim x n], one per column) on one asset.
% Genome: [w (F weights); b (bias); th (dead-band); k (gain); al (smoothing)]. At the close of day t:
%   s = EMA_al( Z(t,:) * w / sqrt(F) + b ),  position p = sign(s) * min(Emax, k * max(0, |s| - th))   (in units of the account:
%   p = 2 is a long worth twice the account), held to the close of t+1.
% Costs: fee + slippage per unit of position changed, funding per calendar day on longs; a day whose worst intraday move against
% the position reaches cfg.liq of the account at that leverage counts as liquidated (-99%).
F = size(d.Z, 2);
W = X(1:F, :); b = X(F + 1, :); th = X(F + 2, :); k = X(F + 3, :); al = X(F + 4, :);
% Input selection (2026-11-09): with cfg.gate > 0 a weight below the gate in size is OFF (exactly 0), so the genome chooses which
% inputs it uses; with cfg.norm_active the score is divided by sqrt(inputs in use) instead of sqrt(F), so a sparse strategy keeps
% the same score scale.
if isfield(cfg, 'gate') && cfg.gate > 0
    W(abs(W) < cfg.gate) = 0;
end
nnzW = sum(W ~= 0, 1);
if mean(nnzW) < 0.2 * F
    ZW = full(d.Z * sparse(W));                     % few inputs in use: cost grows with the inputs used, not with F
else
    ZW = d.Z * W;
end
if isfield(cfg, 'norm_active') && cfg.norm_active
    S = ZW ./ sqrt(max(1, nnzW)) + b;
else
    S = ZW / sqrt(F) + b;
end
for j = 1:size(X, 2)
    if al(j) > 0
        S(:, j) = filter(1 - al(j), [1, -al(j)], S(:, j));
    end
end
P = sign(S) .* min(cfg.Emax, k .* max(0, abs(S) - th));
if isfield(cfg, 'long_only') && cfg.long_only
    P = max(P, 0);
end
if isfield(d, 'lev') && ~isempty(d.lev)
    P = P * d.lev;                                  % leverage by the asset's risk (evo_prepare.m): 2x crypto .. 10x the calmest
end
% rows (optional, logical): return G only for these days. Positions are still computed on every day, so the smoothing and the
% turnover at the first selected day of a block are exact.
if nargin < 4 || isempty(rows), rows = true(size(P, 1), 1); end
idx = find(rows);
Pp = [zeros(1, size(P, 2)); P];
Pm = P(idx, :);
turn = abs(Pm - Pp(idx, :));
R = Pm .* d.r(idx) - cfg.cost .* turn - d.fund .* d.dd(idx) .* max(Pm, 0);
liq = (Pm > 0 & Pm .* d.lo(idx) <= -cfg.liq) | (Pm < 0 & (-Pm) .* d.hi(idx) >= cfg.liq);
R(liq) = -0.99;
G = log(max(1 + R, 0.01));
end
