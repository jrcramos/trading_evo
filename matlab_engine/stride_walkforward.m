function T = stride_walkforward(asset_name, write_file, strides, incremental)
% STRIDE_WALKFORWARD  Honest walk-forward of the 2- to 6-bar stride KNNs (stride_knn.m) for one asset.
%
%   T = stride_walkforward('SP500')                 % full run, writes data/SP500_stride_oos.csv (SP500: ~8 minutes)
%   T = stride_walkforward('SP500', true, [], true) % Scenario 2: only the days added since the file was written
%
% Every daily bar a whose 21-bar outcome is known is a query: stride_knn is called on the price history cut at a (the
% shipped function itself; it discards everything after a first). One row per query: for each stride k the predicted
% 21-bar return of the mean and median paths, the share of analogs ending higher, the 5 / 25 / 75 / 95% band at day 21
% (NaN while the library is too small), and the realised return. The newest bar of the file is never used as an outcome
% (it may still be forming). Incremental mode recomputes the file's last 21 rows first and rebuilds everything if any of
% them changed (e.g. a price history repaired since). Scoring and the tests: scripts/research/multiscale/ (Test 5).
if nargin < 2 || isempty(write_file), write_file = true; end
if nargin < 3 || isempty(strides), strides = 2:6; end
if nargin < 4 || isempty(incremental), incremental = false; end
asset_name = upper(char(asset_name));
here = fileparts(mfilename('fullpath'));
out_file = fullfile(here, 'data', [asset_name '_stride_oos.csv']);
[dn, closes] = load_daily_closes(asset_name);
N = numel(closes) - 1;
h = 21;
first = 504 + 13 * min(strides) + h;                 % no stride has its minimum library before this bar
all_anchors = first:(N - h);
caches = cell(1, numel(strides));
for si = 1:numel(strides)
    caches{si} = stride_knn_cache(closes, strides(si));   % each row uses only closes up to its own bar (causal)
end
cols = {'mean_pct', 'median_pct', 'up_pct', 'p5_pct', 'p25_pct', 'p75_pct', 'p95_pct'};
names = {};
for si = 1:numel(strides)
    names = [names, strcat(sprintf('s%d_', strides(si)), cols)]; %#ok<AGROW>
end
t0 = tic;

old = [];
todo = all_anchors;
if incremental && isfile(out_file)
    old = readtable(out_file, 'Delimiter', ',', 'TextType', 'char', 'DatetimeType', 'text');
    if ~isequal(old.Properties.VariableNames, [{'anchor_date'}, names, {'actual_pct'}]) || height(old) < h
        old = [];
    else
        old_dn = datenum(old.anchor_date, 'yyyy-mm-dd');
        [found, pos] = ismember(old_dn(end-h+1:end), dn);
        if all(found)
            T_chk = rows_for(pos);
            same = abs(T_chk{:, 2:end} - old{end-h+1:end, 2:end}) <= 1e-9 | (isnan(T_chk{:, 2:end}) & isnan(old{end-h+1:end, 2:end}));
            if all(same(:))
                todo = all_anchors(dn(all_anchors) > old_dn(end));
            else
                fprintf('%s: stored stride rows no longer match the price file: full rebuild\n', asset_name);
                old = [];
            end
        else
            old = [];
        end
    end
end
T_new = rows_for(todo);
if isempty(old)
    T = T_new;
else
    T = [old; T_new];
end
fprintf('%s stride walk-forward (k = %s): %d new rows, %d in total, %.0f s\n', asset_name, mat2str(strides), height(T_new), ...
    height(T), toc(t0));
if write_file
    writetable(T, out_file);
    fprintf('  written %s\n', out_file);
end

    function Tq = rows_for(anchors)
        n_q = numel(anchors);
        if n_q == 0
            Tq = cell2table(cell(0, numel(names) + 2), 'VariableNames', [{'anchor_date'}, names, {'actual_pct'}]);
            return;
        end
        vals = nan(n_q, 7 * numel(strides));
        actual = nan(n_q, 1);
        opts = struct('light', true);
        for qi = 1:n_q
            a = anchors(qi);
            actual(qi) = (closes(a + h) / closes(a) - 1) * 100;
            for sj = 1:numel(strides)
                opts.cache = caches{sj};
                o = stride_knn(closes, a, strides(sj), opts);
                if o.available
                    vals(qi, (sj - 1) * 7 + (1:7)) = [o.ret_mean_pct, o.ret_median_pct, o.analogs_up_pct, o.ret_p5_pct, ...
                        o.ret_p25_pct, o.ret_p75_pct, o.ret_p95_pct];
                end
            end
        end
        keep = any(isfinite(vals), 2);
        Tq = [table(cellstr(datestr(dn(anchors(keep)), 'yyyy-mm-dd')), 'VariableNames', {'anchor_date'}), ...
            array2table([vals(keep, :) actual(keep)], 'VariableNames', [names, {'actual_pct'}])];
    end
end
