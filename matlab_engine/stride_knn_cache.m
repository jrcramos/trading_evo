function cache = stride_knn_cache(closes, k, L)
% STRIDE_KNN_CACHE  Pre-computed windows for stride_knn.m, built once per asset and stride by the walk-forward.
%   Row i of cache.Wz is the z-normalised log closes of bars i - L*k, ..., i - k, i (NaN where they do not exist) and
%   cache.sig(i) the std of their L stride returns. Each row uses only closes up to its own bar, so a forecast from any
%   anchor reads only rows whose bars are at or before that anchor: no look-ahead. stride_knn gives identical results
%   with and without it (matlab_engine/tests/test_stride_knn.m).
if nargin < 3 || isempty(L), L = 13; end
lc = log(double(closes(:)));
lc(~isfinite(lc)) = NaN;
N = numel(lc);
back = (L:-1:0) * k;
cache.Wz = nan(N, L + 1);
cache.sig = nan(N, 1);
ends = (back(1) + 1):N;
X = lc(ends(:) - back);
cache.sig(ends) = std(diff(X, 1, 2), 0, 2);
X = X - mean(X, 2);
cache.Wz(ends, :) = X ./ (sqrt(sum(X .^ 2, 2)) + 1e-12);
end
