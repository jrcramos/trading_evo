function [train_row, heldout_row, screen_row, select_row] = yearsplit_masks(data, N, fl)
% YEARSPLIT_MASKS  Row masks for the N feature rows of make_inputs(data) under the year split in data/yearsplit.txt.
%
% Permutation mode (file has train= / val= / test= lines; core/year_splits.py, the user's method since 2026-10-13):
%   train_row   bar AND its fl-bar label end in TRAIN years       -> IC screening, threshold calibration, the only allowed neighbours
%   select_row  bar AND label end in VALIDATION years             -> guides the greedy model / feature selection (validation)
%   heldout_row every row touching a validation or test year      -> never a neighbour while tuning; test years are never used at all
%   screen_row  = train_row
% Older two-list mode (test= / val= only): train = every other year, screening / selection on alternate train years.
txt = fileread(fullfile('data', 'yearsplit.txt'));
get = @(k) regexp(txt, [k '=([\d,]+)'], 'tokens', 'once');
tk = get('test'); vk = get('val'); rk = get('train');
T = str2double(strsplit(tk{1}, ','));
V = str2double(strsplit(vk{1}, ','));
if ismember('Date', data.Properties.VariableNames), dc = data.Date; else, dc = data{:, 1}; end
if iscell(dc) || isstring(dc), d = datetime(extractBefore(string(dc), 11), 'InputFormat', 'yyyy-MM-dd'); else, d = dc; end
y = year(d(:));
w = height(data) - N;
r = (1:N)' + w;
y0 = y(r);
y1 = y(min(r + fl, numel(y)));
if ~isempty(rk)
    R = str2double(strsplit(rk{1}, ','));
    train_row = ismember(y0, R) & ismember(y1, R);
    heldout_row = ~train_row;
    screen_row = train_row;
    select_row = ismember(y0, V) & ismember(y1, V);
else
    H = [T, V];
    heldout_row = ismember(y0, H) | ismember(y1, H);
    train_row = ~heldout_row;
    ty = unique(y0(train_row));
    screen_row = train_row & ismember(y0, ty(1:2:end));
    select_row = train_row & ismember(y0, ty(2:2:end));
end
end
