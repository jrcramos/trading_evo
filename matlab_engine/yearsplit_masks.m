function [train_row, heldout_row, screen_row, select_row] = yearsplit_masks(data, N, fl)
% Row masks for the N feature rows of make_inputs(data): a row is TRAIN only if its bar and its fl-bar label end both fall in TRAIN years.
% held-out = any row touching a TEST or VALIDATION year. screen / select = TRAIN rows in alternate TRAIN years (the tuner's two disjoint parts).
txt = fileread(fullfile('data', 'yearsplit.txt'));
tk = regexp(txt, 'test=([\d,]+)', 'tokens', 'once'); vk = regexp(txt, 'val=([\d,]+)', 'tokens', 'once');
H = [str2double(strsplit(tk{1}, ',')), str2double(strsplit(vk{1}, ','))];
if ismember('Date', data.Properties.VariableNames), dc = data.Date; else, dc = data{:, 1}; end
if iscell(dc) || isstring(dc), d = datetime(extractBefore(string(dc), 11), 'InputFormat', 'yyyy-MM-dd'); else, d = dc; end
y = year(d(:));
w = height(data) - N;
r = (1:N)' + w;
y0 = y(r);
y1 = y(min(r + fl, numel(y)));
heldout_row = ismember(y0, H) | ismember(y1, H);
train_row = ~heldout_row;
ty = unique(y0(train_row));
screen_y = ty(1:2:end); select_y = ty(2:2:end);
screen_row = train_row & ismember(y0, screen_y);
select_row = train_row & ismember(y0, select_y);
end
