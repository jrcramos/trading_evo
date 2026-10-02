function vol = causal_regime_vol(ret_all)
% CAUSAL_REGIME_VOL  Volatility used to classify the regime of each feature row, using only returns known at that bar.
%
% ret_all(t) is the return from the bar of feature row t to the NEXT bar (see make_inputs.m). A plain
% movstd(ret_all, [20 0]) at row t therefore contains ret_all(t) itself, i.e. the day the forecast is about, which
% leaks one future return into the regime label. The volatility known at the close of row t's bar is the std of the 21
% returns ending at that bar, which is movstd(ret_all, [20 0]) one row earlier.
%
% This equals what future_forecast_knn.m computes live: movstd([0; diff(log(prices))], [20 0]) at the latest bar.
    raw = movstd(ret_all, [20 0]);
    vol = [raw(1); raw(1:end-1)];
end
