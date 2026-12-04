function [Zf, fam_names, A, c] = evo_families(Z, names, role)
% EVO_FAMILIES  One input per family of inputs (2026-12-04, user: "each asset tests both family and non family weights"). On BTC,
% one weight per family (23) instead of one per input (254) passed the fair bar in 7 and 9 of 12 restarts on two seeds, against 1
% and 0: fewer weights, less overfitting.
% Each input is flipped to point the same way as its family's first principal component on TRAIN rows (role == 1; the returns are
% not used), the family's inputs are averaged, and the average is standardised on the train rows. The whole map is linear:
%   Zf = Z * A + c          (A: inputs x families, c: 1 x families)
% so a strategy on the families is exactly a strategy on the inputs (evo_family_to_inputs.m): the app trades it as usual.
% Families of the extra groups keep their group's prefix (ast_fam_, cal_fam_, xm_fam_), so dropping a group by prefix drops its
% families too. knn_ inputs are not used. Any other input that fits no family is an error: add it to a family below.
base = {
 'fam_trend_distance', {'EMA_Dist_','BB_Dist_','ALMA_Dist_','FRAMA_','SuperSmoother_','True_VWMA_','Donchian_','MeanRev_','T2Max_','T2Min_'}
 'fam_trend_slope',    {'EMA_Slope_','EMA_Accel_','EMA_Cross_','DEMA_','TEMA_','HMA_','KAMA_','Price_Speed_','MACD_','PPO_','Coppock_','TSI_','Momentum_','AC_Mom_'}
 'fam_oscillators',    {'RSI_norm_','Stoch_','Fisher_','MFI_','Vol_Weighted_RSI_'}
 'fam_rsi_dynamics',   {'RSI_ROC_','RSI_Vol_'}
 'fam_trend_quality',  {'Mom_Sharpe_','UpDays_','Efficiency_','ER_','KEA_','Trend_','Regime_'}
 'fam_volatility',     {'NATR_','ATR_','GARCH_','Ulcer_','IQR_','Vol_Compression_'}
 'fam_drawdown',       {'Drawdown_'}
 'fam_volume_flow',    {'OBV_','CMF_','PVT_','Force_','Chaikin_','Vol_Flow_','VWMA_vol_','RVOL_','Vol_Surge_','Vol_EMA_Ratio_','Vol_Surprise_','Vol_Weighted_MACD_','Price_Vol_','Vol_Asymmetry_'}
 'fam_return_shape',   {'Return_'}
 'fam_noise_cycles',   {'Autocorr_','Hurst_','Entropy_','Choppiness_','DFA_','SampEn_','FFT_','Dominant_'}
 'fam_macro_yields',   {'Macro_Yield_'}
 'fam_macro_dollar',   {'Macro_DXY_'}
 'fam_macro_tips',     {'Macro_TIPS_'}
 'fam_macro_oil',      {'Macro_Oil_'}
 'fam_macro_season',   {'Macro_Yearly','Macro_Monthly'}
 'fam_fib_u',          {'fibu_'}
 'fam_fib_p',          {'fibp_'}
 'ast_fam_fast',       {'ast_sun_lon','ast_moon_lon','ast_mercury_lon','ast_venus_lon','ast_mars_lon','ast_sun_speed','ast_moon_speed','ast_mercury_speed','ast_venus_speed','ast_mars_speed'}
 'ast_fam_slow',       {'ast_jupiter_lon','ast_saturn_lon','ast_uranus_lon','ast_neptune_lon','ast_pluto_lon','ast_node_lon','ast_jupiter_speed','ast_saturn_speed','ast_uranus_speed','ast_neptune_speed','ast_pluto_speed','ast_node_speed'}
 'ast_fam_retro',      {'ast_mercury_retro','ast_mercury_station','ast_venus_retro','ast_venus_station','ast_mars_retro','ast_mars_station','ast_jupiter_retro','ast_jupiter_station','ast_saturn_retro','ast_saturn_station','ast_uranus_retro','ast_uranus_station','ast_neptune_retro','ast_neptune_station','ast_pluto_retro','ast_pluto_station'}
 'ast_fam_decl',       {'ast_sun_decl','ast_moon_decl','ast_mercury_decl','ast_venus_decl','ast_mars_decl','ast_moon_oob','ast_mercury_oob','ast_venus_oob','ast_mars_oob'}
 'ast_fam_lunar',      {'ast_moon_phase','ast_moon_dist','ast_eclipse','ast_solar_lunar'}
 'ast_fam_pairs',      {'ast_pair_','ast_cei'}
 'cal_fam_week',       {'cal_dow_'}
 'cal_fam_year',       {'cal_month_sin','cal_month_cos','cal_january','cal_may_oct','cal_quarter_end'}
 'cal_fam_month_turn', {'cal_dom','cal_to_month_end','cal_turn_of_month'}
 'cal_fam_holiday',    {'cal_to_holiday','cal_since_holiday'}
 'cal_fam_presidential', {'cal_pres_'}
 'xm_fam_sp500',       {'xm_sp500_'}
 'xm_fam_us10y',       {'xm_us10y_'}
 'xm_fam_eur_usd',     {'xm_eur_usd_'}
 'xm_fam_gold',        {'xm_gold_'}
 'xm_fam_btc',         {'xm_btc_'}
 'xm_fam_wtoil',       {'xm_wtoil_'}
};
names = cellstr(names(:));
F = numel(names); tr = role(:) == 1;
g = zeros(F, 1);
for f = 1:size(base, 1)
    hit = startsWith(names, base{f, 2});
    if any(g(hit) ~= 0)
        error('evo_families: %s is in two families', strjoin(names(hit & g ~= 0), ', '));
    end
    g(hit) = f;
end
loose = g == 0 & ~startsWith(names, 'knn_');
if any(loose), error('evo_families: no family for %s (add it in evo_families.m)', strjoin(names(loose), ', ')); end
used = unique(g(g > 0))';                                   % families with at least one input in this dataset
fam_names = base(used, 1);
A = zeros(F, numel(used)); c = zeros(1, numel(used));
for j = 1:numel(used)
    m = find(g == used(j));
    X = Z(:, m);
    s = ones(numel(m), 1);
    if numel(m) > 1
        C = corr(X(tr, :)); C(~isfinite(C)) = 0;
        [V, E] = eig((C + C') / 2); [~, k] = max(diag(E)); v = V(:, k);
        if sum(v) < 0, v = -v; end
        s = sign(v); s(s == 0) = 1;
    end
    a = s / numel(m);                                       % signed average
    x = X * a;
    mu = mean(x(tr)); sd = std(x(tr)); if ~(sd > 1e-12), sd = 1; end
    A(m, j) = a / sd; c(j) = -mu / sd;
end
Zf = Z * A + c;
end
