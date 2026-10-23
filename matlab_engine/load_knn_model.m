function m = load_knn_model(model_file)
% LOAD_KNN_MODEL  An asset's trained KNN model file as one struct (future_forecast_knn.m, backtest_knn.m).
%
%   m = load_knn_model(model_file)
%
% Fields: seq_len, forecast_len, K, best_dist, weight_mode ('inverse' when the file has none), has_ensemble, ensemble_models ([] when
% none), has_regime_info, regime_ensemble_results ([] when none), opt_feat_indices ([14 12 10] when none). Only these variables are read.
% Both callers were scripts that load()-ed the variables straight into their workspace; as functions (2026-10-23) they read them from
% this struct, because variables a bare load() creates are invisible to the static analysis of a function (parfor bodies included).
vars = who('-file', model_file);
want = {'seq_len', 'forecast_len', 'K', 'best_dist', 'weight_mode', 'ensemble_models', 'regime_ensemble_results', 'opt_feat_indices'};
S = load(model_file, want{ismember(want, vars)});
m = struct();
for name = {'seq_len', 'forecast_len', 'K', 'best_dist'}
    if ~isfield(S, name{1})
        error('load_knn_model:missing', '%s has no %s: train the model first.', model_file, name{1});
    end
    m.(name{1}) = S.(name{1});
end
m.weight_mode = 'inverse';
if isfield(S, 'weight_mode'), m.weight_mode = S.weight_mode; end
m.has_ensemble = isfield(S, 'ensemble_models');
m.ensemble_models = [];
if m.has_ensemble, m.ensemble_models = S.ensemble_models; end
m.regime_ensemble_results = [];
if isfield(S, 'regime_ensemble_results'), m.regime_ensemble_results = S.regime_ensemble_results; end
m.has_regime_info = ~isempty(m.regime_ensemble_results);
m.opt_feat_indices = [14, 12, 10];
if isfield(S, 'opt_feat_indices'), m.opt_feat_indices = S.opt_feat_indices; end
end
