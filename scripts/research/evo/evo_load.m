function [D, names] = evo_load(data_dir, drop_prefixes)
% EVO_LOAD  The per-asset datasets written by prep_evo_data.py (<ASSET>_evo.mat) as a struct array.
% drop_prefixes: cell of feature-name prefixes to leave out (e.g. {'knn_'} for the run without the KNN readings).
if nargin < 2, drop_prefixes = {}; end
files = dir(fullfile(data_dir, '*_evo.mat'));
D = struct('asset', {}, 'Z', {}, 'r', {}, 'lo', {}, 'hi', {}, 'dd', {}, 'role', {}, 'fund', {}, 'yrs', {}, 'dates', {});
names = {};
for i = 1:numel(files)
    S = load(fullfile(files(i).folder, files(i).name));
    nm = cellstr(strtrim(string(S.feature_names(:))));
    keep = true(numel(nm), 1);
    for p = 1:numel(drop_prefixes)
        keep = keep & ~startsWith(nm, drop_prefixes{p});
    end
    if isempty(names)
        names = nm(keep);
    elseif ~isequal(names, nm(keep))
        error('evo_load: feature columns differ in %s', files(i).name);
    end
    d.asset = strtrim(char(S.asset));
    d.Z = double(S.Z(:, keep));                    % double: MATLAB multiplies sparse weights only with double matrices
    d.r = double(S.r(:)); d.lo = double(S.lo(:)); d.hi = double(S.hi(:)); d.dd = double(S.dd(:));
    d.role = double(S.role(:));
    d.fund = double(S.fund);
    d.yrs = double([S.yrs_train, S.yrs_val, S.yrs_test]);
    d.dates = cellstr(strtrim(string(S.dates(:))));
    D(end + 1) = d; %#ok<AGROW>
end
end
