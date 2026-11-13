function export_evo_features(assets, out_dir, cut)
% EXPORT_EVO_FEATURES  The KNN's 218 make_inputs.m features per asset, for the evolutionary strategy research
% (scripts/research/evo). Reads matlab_engine/data/<ASSET>_1d.csv, runs make_inputs (no file writes there) and saves
% X (single), feature_names and dates to out_dir/<ASSET>_features.mat, or <ASSET>_features_cut<N>.mat when the last `cut`
% rows are dropped first (used for the causality check: a causal feature has the same value on every shared date).
if nargin < 3 || isempty(cut), cut = 0; end
if ischar(assets), assets = {assets}; end
here = pwd;
eng = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', 'matlab_engine');
cd(eng);
cleanup = onCleanup(@() cd(here));
if ~isfolder(out_dir), mkdir(out_dir); end
for i = 1:numel(assets)
    a = upper(assets{i});
    csv = fullfile('data', [a '_1d.csv']);
    opts = detectImportOptions(csv, 'Delimiter', ',');
    data = readtable(csv, opts);
    if cut > 0
        data = data(1:end - cut, :);
    end
    pad = data(end, :);
    for cn = {'Open', 'High', 'Low'}
        if ismember(cn{1}, pad.Properties.VariableNames), pad.(cn{1}) = pad.Close; end
    end
    assignin('base', 'asset_name', a);
    t0 = tic;
    [X, ~, ~, ~, ~, ~, feature_names, start_price] = make_inputs([data; pad]);
    vn = data.Properties.VariableNames;
    d_col = find(strcmpi(vn, 'Date'), 1);
    raw = string(data{:, d_col});
    raw = extractBefore(raw + " ", 11);
    n = size(X, 1);
    dates = raw(start_price:start_price + n - 1);
    X = single(X);
    feature_names = cellstr(string(feature_names(:)));   % cell / char: readable by scipy.io.loadmat (string arrays are not)
    dates = char(dates);
    if cut > 0
        f = fullfile(out_dir, sprintf('%s_features_cut%d.mat', a, cut));
    else
        f = fullfile(out_dir, sprintf('%s_features.mat', a));
    end
    save(f, 'X', 'feature_names', 'dates', '-v7');
    fprintf('%s: %d rows x %d features (%s .. %s) in %.1f s\n', a, n, size(X, 2), dates(1), dates(end), toc(t0));
end
end
