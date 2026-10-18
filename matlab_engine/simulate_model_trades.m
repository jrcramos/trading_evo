% simulate_model_trades.m
% Evaluates directional trade predictions (+1 Long, -1 Short, 0 Abstain)
% against actual returns across unleveraged and leveraged (2x - 7x) setups.
% Computes: Sharpe Ratio, Sortino Ratio, Total Return, CAGR, Win Rate,
% Profit Factor, Max Drawdown, Liquidation Count, and a Composite Score.

function metrics = simulate_model_trades(pred_dirs, actual_returns, forecast_len, leverage_levels)
    if nargin < 3 || isempty(forecast_len)
        forecast_len = 21;
    end
    if nargin < 4 || isempty(leverage_levels)
        leverage_levels = [2, 3, 4, 5, 6, 7];
    end

    pred_dirs = pred_dirs(:);
    actual_returns = actual_returns(:);
    N = numel(pred_dirs);
    
    metrics = struct();
    
    % Filter traded signals
    traded_idx = find(pred_dirs ~= 0);
    num_trades = numel(traded_idx);
    
    if num_trades == 0
        metrics.dir_acc        = 0;
        metrics.win_rate       = 0;
        metrics.total_return   = 0;
        metrics.cagr           = 0;
        metrics.profit_factor  = 0;
        metrics.sharpe         = 0;
        metrics.sortino        = 0;
        metrics.max_drawdown   = 0;
        metrics.composite_score= 0;
        metrics.lev_metrics    = struct('leverage', num2cell(leverage_levels), ...
            'total_return', 0, 'cagr', 0, 'sharpe', 0, 'sortino', 0, ...
            'max_drawdown', 0, 'profit_factor', 0, 'win_rate', 0, 'liquidation_count', 0);
        return;
    end

    % 1. Unleveraged Trade Returns
    trade_preds  = pred_dirs(traded_idx);
    trade_actual = actual_returns(traded_idx);
    
    % Directional Accuracy
    valid_dirs = sign(trade_actual) ~= 0;
    if sum(valid_dirs) > 0
        metrics.dir_acc = sum(trade_preds(valid_dirs) == sign(trade_actual(valid_dirs))) / sum(valid_dirs) * 100;
    else
        metrics.dir_acc = 0;
    end
    
    trade_returns = trade_preds .* trade_actual;
    
    % Win Rate & Profit Factor
    wins   = trade_returns > 0;
    losses = trade_returns < 0;
    metrics.win_rate = sum(wins) / num_trades * 100;
    
    gross_wins   = sum(trade_returns(wins));
    gross_losses = abs(sum(trade_returns(losses)));
    if gross_losses > 0
        metrics.profit_factor = gross_wins / gross_losses;
    else
        metrics.profit_factor = gross_wins * 2.0; % Cap if no losses
    end
    
    % Sharpe & Sortino Ratios (Annualized based on forecast_len)
    mean_ret = mean(trade_returns);
    std_ret  = std(trade_returns);
    ann_factor = sqrt(365 / forecast_len);
    
    if std_ret > 1e-8
        metrics.sharpe = (mean_ret / std_ret) * ann_factor;
    else
        metrics.sharpe = 0;
    end
    
    downside_returns = trade_returns(trade_returns < 0);
    if ~isempty(downside_returns)
        downside_std = sqrt(mean(downside_returns.^2));
    else
        downside_std = 0;
    end
    if downside_std > 1e-8
        metrics.sortino = (mean_ret / downside_std) * ann_factor;
    else
        metrics.sortino = metrics.sharpe * 1.5; % Fallback when no downside
    end
    
    % Equity Curve & Max Drawdown (Overlapping cohort scaling: 1/forecast_len per daily signal)
    cohort_scale = 1.0 / max(1.0, double(forecast_len));
    scaled_trade_returns = trade_returns * cohort_scale;
    equity = exp(cumsum(scaled_trade_returns));
    metrics.total_return = (equity(end) - 1) * 100;
    
    peaks = cummax(equity);
    drawdowns = (peaks - equity) ./ peaks;
    metrics.max_drawdown = max(drawdowns);
    
    total_days = N;
    if total_days > 0 && equity(end) > 0 && ~isnan(equity(end))
        metrics.cagr = real(((equity(end)) ^ (365 / total_days) - 1) * 100);
    else
        metrics.cagr = -100;
    end
    
    % 2. Leveraged Analysis Across Tiers (2x - 7x)
    lev_struct = [];
    avg_lev_sharpe = 0;
    avg_lev_sortino = 0;
    avg_lev_cagr = 0;
    avg_lev_drawdown = 0;
    
    for idx = 1:numel(leverage_levels)
        L = leverage_levels(idx);
        lev_r = trade_returns * L;
        
        % Check Liquidation (Isolated margin liquidation threshold accounting for 0.5% MMR)
        mmr = 0.005;
        liq_threshold = (1/L - mmr) / (1 - mmr);
        liq_mask = (trade_actual .* (-trade_preds)) >= liq_threshold;
        lev_r(liq_mask) = -1.0; % Total margin loss
        
        lev_equity = exp(cumsum(min(max(lev_r * cohort_scale, -4.0), 4.0)));
        lev_peaks  = cummax(lev_equity);
        lev_dd     = max((lev_peaks - lev_equity) ./ lev_peaks);
        
        lev_mean = mean(lev_r);
        lev_std  = std(lev_r);
        if lev_std > 1e-8
            l_sharpe = (lev_mean / lev_std) * ann_factor;
        else
            l_sharpe = 0;
        end
        
        l_downside = lev_r(lev_r < 0);
        if ~isempty(l_downside)
            l_downside_std = sqrt(mean(l_downside.^2));
        else
            l_downside_std = 0;
        end
        if l_downside_std > 1e-8
            l_sortino = (lev_mean / l_downside_std) * ann_factor;
        else
            l_sortino = l_sharpe * 1.5;
        end
        
        l_tot_ret = (lev_equity(end) - 1) * 100;
        if total_days > 0 && lev_equity(end) > 0 && ~isnan(lev_equity(end))
            l_cagr = real(((lev_equity(end)) ^ (365 / total_days) - 1) * 100);
        else
            l_cagr = -100;
        end
        
        l_wins = sum(lev_r > 0);
        l_losses = abs(sum(lev_r(lev_r < 0)));
        if l_losses > 0
            l_pf = sum(lev_r(lev_r > 0)) / l_losses;
        else
            l_pf = sum(lev_r(lev_r > 0)) * 2.0;
        end
        
        lev_struct(idx).leverage          = L;
        lev_struct(idx).total_return      = l_tot_ret;
        lev_struct(idx).cagr              = l_cagr;
        lev_struct(idx).sharpe            = l_sharpe;
        lev_struct(idx).sortino           = l_sortino;
        lev_struct(idx).max_drawdown      = lev_dd;
        lev_struct(idx).profit_factor     = l_pf;
        lev_struct(idx).win_rate          = l_wins / num_trades * 100;
        lev_struct(idx).liquidation_count = sum(liq_mask);
        
        avg_lev_sharpe   = avg_lev_sharpe + l_sharpe;
        avg_lev_sortino  = avg_lev_sortino + l_sortino;
        avg_lev_cagr     = avg_lev_cagr + l_cagr;
        avg_lev_drawdown = avg_lev_drawdown + lev_dd;
    end
    
    num_lev = numel(leverage_levels);
    avg_lev_sharpe   = avg_lev_sharpe / num_lev;
    avg_lev_sortino  = avg_lev_sortino / num_lev;
    avg_lev_cagr     = avg_lev_cagr / num_lev;
    avg_lev_drawdown = avg_lev_drawdown / num_lev;
    
    metrics.lev_metrics = lev_struct;
    
    % 3. Composite Score Calculation
    % Normalize components into standardized 0 - 1 ranges
    norm_sharpe   = max(0, min(1, avg_lev_sharpe / 3.0));
    norm_sortino  = max(0, min(1, avg_lev_sortino / 4.0));
    norm_winrate  = metrics.win_rate / 100;
    norm_pf       = max(0, min(1, metrics.profit_factor / 3.0));
    norm_dd       = max(0, 1 - avg_lev_drawdown);
    norm_cagr     = max(0, min(1, (avg_lev_cagr + 50) / 150));
    norm_acc      = metrics.dir_acc / 100;
    
    metrics.composite_score = 0.25 * norm_sharpe + ...
                              0.20 * norm_sortino + ...
                              0.15 * norm_winrate + ...
                              0.15 * norm_pf + ...
                              0.15 * norm_dd + ...
                              0.05 * norm_cagr + ...
                              0.05 * norm_acc;
end
