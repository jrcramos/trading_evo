function D = evo_prepare(D, cfg)
% EVO_PREPARE  Per-asset adjustments asked for by cfg (2026-11-09), applied after evo_load:
%   cfg.clean_prints  true: an intraday low / high further than 12 train-year daily moves beyond the day's close-to-close
%                     return is a bad price print (EUR_USD 2012-01-27 low 0.76 against a 1.31 close) and is pulled back to
%                     that limit, so it cannot fake a liquidation.
%   cfg.risk_lev      true: leverage by how much the asset moves (user: safer assets get the same or more leverage). The
%                     top position is the one with the same daily risk as BTC at cfg.lev_min, kept inside
%                     [cfg.lev_min, cfg.lev_max] (default 2x .. 10x). D(a).lev = that top leverage / cfg.Emax, the factor
%                     evo_returns multiplies the genome's position by. Daily moves are measured on train years only.
sd = zeros(1, numel(D));
for a = 1:numel(D)
    sd(a) = std(D(a).r(D(a).role == 1));
end
[D.lev] = deal([]);
if isfield(cfg, 'clean_prints') && cfg.clean_prints
    for a = 1:numel(D)
        lim_lo = min(0, D(a).r) - 12 * sd(a);
        lim_hi = max(0, D(a).r) + 12 * sd(a);
        n = sum(D(a).lo < lim_lo) + sum(D(a).hi > lim_hi);
        D(a).lo = max(D(a).lo, lim_lo);
        D(a).hi = min(D(a).hi, lim_hi);
        if n > 0, fprintf('evo_prepare: %s, %d bad low/high prints pulled back\n', D(a).asset, n); end
    end
end
if isfield(cfg, 'risk_lev') && cfg.risk_lev
    lmin = 2; lmax = 10;
    if isfield(cfg, 'lev_min'), lmin = cfg.lev_min; end
    if isfield(cfg, 'lev_max'), lmax = cfg.lev_max; end
    ib = find(strcmp({D.asset}, 'BTC'), 1);
    for a = 1:numel(D)
        D(a).lev = min(lmax, max(lmin, lmin * sd(ib) / sd(a))) / cfg.Emax;
    end
end
end
