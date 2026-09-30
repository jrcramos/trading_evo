% Research script (2026-09-30 study): export make_inputs features per asset for offline Python research.
% Usage in MATLAB:  assets_to_export = {'ETH','BTC'}; run('scripts/research/export_features.m')
% Single process, no parpool; roughly 20-40 s per asset. Output: scripts/research/_work/feat/<ASSET>_feat.mat
set(0, 'DefaultFigureVisible', 'off');
here = fileparts(mfilename('fullpath'));
cd(fullfile(here, '..', '..', 'matlab_engine'));
outdir = fullfile(here, '_work', 'feat');
if ~exist(outdir, 'dir'), mkdir(outdir); end
if ~exist('assets_to_export', 'var'), assets_to_export = {'ETH'}; end
MAXBARS = 6000;
for ai = 1:numel(assets_to_export)
    asset_name = assets_to_export{ai};   % make_inputs reads asset_name from the caller workspace
    t0 = tic;
    f = fullfile('data', [asset_name '_1d.csv']);
    opts = detectImportOptions(f, 'Delimiter', ','); data = readtable(f, opts);
    if height(data) > MAXBARS, data = data(end-MAXBARS+1:end, :); end
    [X_raw, ~, cur_vol, ~, ~, ret_all, feature_names, start_price] = make_inputs(data);
    Nr = size(X_raw, 1);
    close_px = double(data.Close);
    fprintf('%s: X_raw %dx%d, ret_all %d, start_price %d, bars %d (%.1fs)\n', asset_name, Nr, size(X_raw,2), numel(ret_all), start_price, height(data), toc(t0));
    X_raw = single(X_raw);
    save(fullfile(outdir, [asset_name '_feat.mat']), 'X_raw', 'ret_all', 'cur_vol', 'feature_names', 'close_px', 'start_price', '-v7');
end
