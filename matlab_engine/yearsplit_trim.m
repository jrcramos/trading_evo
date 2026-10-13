function [data, keep] = yearsplit_trim(data)
% Hold-out-years training uses the whole history from 1999-01-01 (SP500's file starts in 1927; older decades are left out).
if ismember('Date', data.Properties.VariableNames), dc = data.Date; else, dc = data{:, 1}; end
if iscell(dc) || isstring(dc), d = datetime(extractBefore(string(dc), 11), 'InputFormat', 'yyyy-MM-dd'); else, d = dc; d.TimeZone = ''; end
keep = d(:) >= datetime(1999, 1, 1);
data = data(keep, :);
end
