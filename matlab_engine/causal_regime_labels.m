function reg = causal_regime_labels(vol, win, min_hist)
% CAUSAL_REGIME_LABELS  Volatility regime (1 low, 2 medium, 3 high) of every bar, using only volatility known at that bar.
%
% The regime of bar t is where vol(t) ranks within the trailing `win` volatilities ending at t (its own history, current bar
% included): the lowest third is regime 1, the middle third regime 2, the highest third regime 3. Cut-offs therefore move with
% the asset's own recent behaviour, so every regime keeps about a third of the bars through time. The old rule fixed the
% cut-offs on the first 30% of history, which labelled a calmer later era almost entirely "low volatility".
%
%   vol      volatility per bar/row (see causal_regime_vol.m for feature rows, or movstd of log returns for prices)
%   win      trailing window in bars (default 756, about three years of daily bars)
%   min_hist fewer than this many values so far -> regime 2 (default 63)
%
% Ties count half, so a flat stretch is not pushed into either tail. core/regime_labels.py implements the same rule.
    if nargin < 2 || isempty(win), win = 756; end
    if nargin < 3 || isempty(min_hist), min_hist = 63; end
    vol = vol(:);
    n = numel(vol);
    reg = 2 * ones(n, 1);
    for t = min_hist:n
        w = vol(max(1, t - win + 1):t);
        r = (sum(w < vol(t)) + 0.5 * sum(w == vol(t))) / numel(w);
        if r < 1/3
            reg(t) = 1;
        elseif r >= 2/3
            reg(t) = 3;
        end
    end
end
