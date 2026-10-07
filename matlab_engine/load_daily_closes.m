function [dn, closes] = load_daily_closes(asset_name)
% LOAD_DAILY_CLOSES  Dates (datenum, whole days) and closes of an asset's daily price file in matlab_engine/data.
%   [dn, closes] = load_daily_closes('SP500')      % BTC reads BTCUSDT_1d.csv (the Binance-sourced file)
% Shared by multiscale_walkforward.m and stride_walkforward.m.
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
