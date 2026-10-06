function T = multiscale_walkforward(asset_name, write_file)
% MULTISCALE_WALKFORWARD  Honest walk-forward of the weekly and monthly KNN (multiscale_knn.m) for one asset.
%
%   T = multiscale_walkforward('SP500')        % also writes data/SP500_multiscale_oos.csv
%
% Every daily bar a whose 21-bar outcome is known is a query: multiscale_knn is called on the price history cut at a
% (the shipped function itself; it discards everything after a before doing anything) with the real dates of the next
% 21 bars. One row per query: the predicted 21-bar return of the mean and median paths for each scale (NaN when that
% scale has too little history yet) and the realised return. The newest bar of the file is never used as an outcome
% (it may still be forming). Scoring and the pre-registered tests: scripts/research/multiscale/.
if nargin < 2, write_file = true; end
asset_name = upper(char(asset_name));
[dn, closes] = load_daily_closes(asset_name);
every_day = detect_every_day(dn);
N = numel(closes) - 1;                       % the newest bar is never an outcome
h = 21;
first = 30;                                  % the weekly / monthly functions return "unavailable" until their library is big enough
n_q = max(0, N - h - first + 1);
anchor = zeros(n_q, 1);
wk = nan(n_q, 3);
mo = nan(n_q, 3);
actual = nan(n_q, 1);
t0 = tic;
for qi = 1:n_q
    a = first + qi - 1;
    anchor(qi) = dn(a);
    fc = dn(a + 1 : a + h);
    actual(qi) = (closes(a + h) / closes(a) - 1) * 100;
    ow = multiscale_knn(dn, closes, a, 'weekly', fc, struct('every_day', every_day, 'light', true));
    if ow.available, wk(qi, :) = [ow.ret_mean_pct, ow.ret_median_pct, ow.analogs_up_pct]; end
    om = multiscale_knn(dn, closes, a, 'monthly', fc, struct('every_day', every_day, 'light', true));
    if om.available, mo(qi, :) = [om.ret_mean_pct, om.ret_median_pct, om.analogs_up_pct]; end
end
keep = any(isfinite([wk mo]), 2);
T = table(cellstr(datestr(anchor(keep), 'yyyy-mm-dd')), wk(keep, 1), wk(keep, 2), wk(keep, 3), ...
    mo(keep, 1), mo(keep, 2), mo(keep, 3), actual(keep), ...
    'VariableNames', {'anchor_date', 'wk_mean_pct', 'wk_median_pct', 'wk_up_pct', 'mo_mean_pct', 'mo_median_pct', ...
    'mo_up_pct', 'actual_pct'});
fprintf('%s multiscale walk-forward: %d queries (%d weekly, %d monthly) in %.0f s\n', asset_name, height(T), ...
    sum(isfinite(T.wk_mean_pct)), sum(isfinite(T.mo_mean_pct)), toc(t0));
if write_file
    here = fileparts(mfilename('fullpath'));
    out_file = fullfile(here, 'data', [asset_name '_multiscale_oos.csv']);
    writetable(T, out_file);
    fprintf('  written %s\n', out_file);
end
end

function every_day = detect_every_day(dn)
% Crypto files have a bar for every calendar day; the others skip weekends.
tail_dn = dn(max(1, end - 59):end);
wd = weekday(tail_dn);
every_day = any(wd == 1 | wd == 7);
end

function [dn, closes] = load_daily_closes(asset_name)
here = fileparts(mfilename('fullpath'));
if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    f = fullfile(here, 'data', 'BTCUSDT_1d.csv');
    if ~exist(f, 'file'), f = fullfile(here, 'data', 'BTC_1d.csv'); end
else
    f = fullfile(here, 'data', [asset_name '_1d.csv']);
end
data = readtable(f, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
closes = double(data.Close);
if ismember('Date', data.Properties.VariableNames)
    dcol = data.Date;
elseif ismember('OpenTime', data.Properties.VariableNames)
    dcol = data.OpenTime;
else
    dcol = data{:, 1};
end
if iscell(dcol) || isstring(dcol)
    t = datetime(extractBefore(string(dcol), 11), 'InputFormat', 'yyyy-MM-dd');
elseif isa(dcol, 'datetime')
    t = dcol;
    t.TimeZone = '';
else
    t = datetime(dcol, 'ConvertFrom', 'posixtime');
end
dn = floor(datenum(t));
end
